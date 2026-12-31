#!/usr/bin/env python3
"""Timed two-domain NanoGPT race. Input files are little-endian GPT-2 uint16 tokens."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from optimizers import build_optimizer, options
from race import race, add_race_args, train_for

METRIC = "val_loss"
MUON_LRS = [0.003, 0.01, 0.03]
ADAM_LRS = [1e-4, 3e-4, 1e-3]


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = (t.reshape(batch, length, self.heads, width // self.heads).transpose(1, 2)
                   for t in self.qkv(x).chunk(3, dim=-1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(batch, length, width))


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = Attention(width, heads)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class NanoGPT(nn.Module):
    """A pre-normalized causal transformer with tied token and output weights."""
    def __init__(self, vocab_size=50304, block_size=256, n_layer=4, n_head=6, n_embd=384):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, n_embd)
        self.pos = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*(Block(n_embd, n_head) for _ in range(n_layer)))
        self.norm = nn.LayerNorm(n_embd)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if isinstance(m, nn.Linear):
                    nn.init.zeros_(m.bias)
        for block in self.blocks:
            for proj in (block.attn.proj, block.mlp[-1]):
                nn.init.normal_(proj.weight, std=0.02 / math.sqrt(2 * n_layer))

    def forward(self, tokens):
        # Compute all next-token losses, including the last target of each window.
        x = self.tok(tokens[:, :-1]) + self.pos.weight[:tokens.size(1) - 1]
        h = self.norm(self.blocks(x))
        logits = F.linear(h, self.tok.weight)
        return F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))


def load_tokens(path):
    p = Path(path)
    size = p.stat().st_size
    if sys.byteorder != "little" or size == 0 or size % 2:
        raise ValueError(f"{p} must be a nonempty little-endian uint16 token array")
    # Signed storage supports tensor indexing even on releases lacking UInt16
    # kernels. Widen first, then mask to recover values in [32768,65535].
    return torch.from_file(str(p), shared=False, size=size // 2, dtype=torch.int16)


def windows(tokens, starts, offsets, device):
    values = tokens[starts[:, None] + offsets].long().bitwise_and_(0xFFFF)
    return values.to(device, non_blocking=True)


def val_slice(tokens, pilot):
    # Reserve the first quarter exclusively for tuning, never confirmation.
    k = tokens.numel() // 4
    return tokens[:k] if pilot else tokens[k:]


@torch.no_grad()
def evaluate(model, tokens, count, offsets, args, device):
    """Use the same non-overlapping held-out windows for every run and seed."""
    block = args.block_size
    possible = (tokens.numel() - 1) // block
    starts = torch.linspace(0, possible - 1, count, dtype=torch.float64).round().long() * block
    total = torch.zeros((), device=device)
    for ids in starts.split(args.batch_size):
        data = windows(tokens, ids, offsets, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(args.dtype == "bf16")):
            loss = model(data)
        total.add_(loss.float(), alpha=ids.numel())
    return float(total / count)


def run(method, seed, lr, seconds, args, device, pilot, warmup_steps=0):
    device = torch.device(device)
    train = [load_tokens(args.train_bin), load_tokens(args.train_bin_b)]
    val = [val_slice(load_tokens(p), pilot) for p in (args.val_bin, args.val_bin_b)]
    if min(t.numel() for t in train + val) <= args.block_size:
        raise ValueError("Every training and validation slice must contain at least block_size+1 tokens")
    count = min(args.eval_iters * args.batch_size,
                (min(t.numel() for t in val) - 1) // args.block_size)
    offsets = torch.arange(args.block_size + 1)
    # Independent domain streams preserve paired prefixes even at different step rates.
    streams = [torch.Generator().manual_seed(seed + j) for j in (123, 457)]
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = NanoGPT(args.vocab_size, args.block_size, args.n_layer,
                    args.n_head, args.n_embd).to(device)
    matrices, auxiliary = [], []
    for name, p in model.named_parameters():
        # Only attention/MLP matrices enter the race. Tied embedding, positional
        # embedding, biases and LayerNorm use identical AdamW in all eight arms.
        (matrices if name.startswith("blocks.") and p.ndim == 2 else auxiliary).append(p)
    opt = build_optimizer(method, matrices, lr=lr, weight_decay=args.weight_decay,
                          backend="ns5", soft_d=.001, bf16=args.dtype == "bf16", **options(args))
    aux = torch.optim.AdamW(auxiliary, lr=args.aux_lr, weight_decay=0.0)
    loss_sum = torch.zeros(2, device=device)
    last_loss = torch.full((2,), float("nan"), device=device)

    def step_fn(i, second_half):
        j = int(second_half)
        data = train[j]
        starts = torch.randint(data.numel() - args.block_size, (args.batch_size,),
                               generator=streams[j])
        tokens = windows(data, starts, offsets, device)
        model.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(args.dtype == "bf16")):
            loss = model(tokens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        aux.step()
        loss_sum[j].add_(loss.detach())
        last_loss[j].copy_(loss.detach())
        return loss.detach()

    if warmup_steps > 0:
        if warmup_steps < 2:
            raise ValueError("NanoGPT warmup needs at least two steps for both domains")
        for i in range(warmup_steps):
            step_fn(i, i >= warmup_steps // 2)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return None

    steps, wall_s, first_steps, first_s = train_for(device, seconds, step_fn, split=True)
    second_steps = steps - first_steps
    mean_a = float(loss_sum[0]) / max(1, first_steps)
    mean_b = float(loss_sum[1]) / max(1, second_steps)
    last_a, last_b = last_loss.tolist()
    model.eval()
    val_a, val_b = (evaluate(model, t, count, offsets, args, device) for t in val)
    finite = (min(first_steps, second_steps) > 0 and all(math.isfinite(x) for x in
              (mean_a, mean_b, last_a, last_b, val_a, val_b)))
    return {
        "val_loss": (val_a + val_b) / 2, "val_a": val_a, "val_b": val_b,
        "val_tokens_per_domain": count * args.block_size,
        "steps": steps, "steps_a": first_steps, "steps_b": second_steps,
        "tokens": steps * args.batch_size * args.block_size,
        "train_a_mean": mean_a, "train_b_mean": mean_b,
        "train_a_last": last_a, "train_b_last": last_b,
        "wall_s": wall_s, "wall_a_s": first_s, "wall_b_s": wall_s - first_s,
        "peak_mem_gb": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0,
        "parameters": sum(p.numel() for p in model.parameters()), "finite": int(finite),
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_race_args(p, "nanogpt", 180, 30, "bf16")
    p.add_argument("--train-bin", default="data/train.bin")
    p.add_argument("--train-bin-b", default="data/train_b.bin")
    p.add_argument("--val-bin", default="data/val.bin")
    p.add_argument("--val-bin-b", default="data/val_b.bin")
    p.add_argument("--eval-iters", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--vocab-size", type=int, default=50304)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=6)
    p.add_argument("--n-embd", type=int, default=384)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--aux-lr", type=float, default=3e-4)
    args = p.parse_args(argv)
    if min(args.n_layer, args.n_embd, args.n_head, args.block_size, args.batch_size,
           args.eval_iters) <= 0 or args.n_embd % args.n_head:
        p.error("dimensions must be positive and n_embd divisible by n_head")
    files = [Path(x).resolve() for x in (args.train_bin, args.train_bin_b,
                                         args.val_bin, args.val_bin_b)]
    if len(set(files)) != 4 or not all(f.is_file() for f in files):
        p.error("provide four distinct train/validation files for domains A and B")
    return args


def main():
    args = parse_args()
    race(args, run, METRIC, MUON_LRS, ADAM_LRS)


if __name__ == "__main__":
    main()
