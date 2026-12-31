"""Offline check of the Phase 2 FineWeb-Edu slice using the actual NanoGPT reader."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zipfile

import torch

from bench_nanogpt_gpu import NanoGPT, load_tokens, val_slice, windows

ROOT = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "afce61acc33639a7bb49ab9d0c75a7618d42a7322065141fe087a51d1b14d424"
SOURCE = "HuggingFaceFW/fineweb-edu@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT"
# Reference token files also cover independent rebuilds without a transport ZIP.
FILES = {
    "train.bin": (8_000_000, "4d5e2622e4b1ee8cb4ee60f74cbe5942ca4a8ae5e2b122c222603f8272a0cfc1"),
    "train_b.bin": (8_000_000, "40a473857ba1f71cfbb16e936283e33474ddc6ec6b4edd22a77ad00975cab54c"),
    "val.bin": (262_144, "9a6f1333dd32ac945d984aee53b5065b968855ecf7007b4b9d0c938418a2d28f"),
    "val_b.bin": (262_144, "e3d9ac9da07dfa9d0a9a72b6bf008bb16ae13354d086aa13719e1ff6044b2d3e"),
}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def check_files(root, archive):
    if archive is not None:
        require(hashlib.sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA256,
                f"{archive}: ZIP does not match the distributed file")
        with zipfile.ZipFile(archive) as z:
            for name in [*FILES, "fineweb.json", "SOURCE.txt"]:
                require(z.read("data/" + name) == (root / name).read_bytes(),
                        f"{name}: extracted bytes differ from ZIP")
        print("Archive and 6 extracted files: PASS")
    meta = json.loads((root / "fineweb.json").read_text(encoding="utf-8"))
    expected = dict(source=SOURCE, tokenizer="gpt2", dtype="uint16-le",
                    domains=["int_score=3", "int_score>=4"],
                    tokens={name: n for name, (n, _) in FILES.items()})
    require(meta == expected, "fineweb.json does not describe the reference split")
    for name, (n, digest) in FILES.items():
        p = root / name
        require(p.stat().st_size == 2 * n, f"{name}: wrong length")
        require(hashlib.sha256(p.read_bytes()).hexdigest() == digest, f"{name}: wrong contents")
    print("Reference metadata and 4 token files: PASS")


def read_batches(root, device):
    for name, (n, _) in FILES.items():
        path = root / name
        tokens = load_tokens(path)
        require(tokens.numel() == n, f"{name}: unexpected mapped length")
        # Disk format is unsigned; the benchmark maps int16 and widens on indexing.
        ids = tokens.int().bitwise_and_(0xffff)
        require(int(ids.max()) <= 50256, f"{name}: invalid GPT-2 token")
        if name.startswith("val"):
            pilot, confirm = val_slice(tokens, True), val_slice(tokens, False)
            require(torch.equal(pilot, tokens[:65536]) and torch.equal(confirm, tokens[65536:]),
                    f"{name}: validation split mismatch")
            parts = [("pilot", pilot, 0), ("confirm", confirm, 65536)]
        else:
            parts = [("train", tokens, 0)]
        for label, part, base in parts:
            tag = f"{name}/{label}"
            starts = torch.tensor([0, part.numel() - 257])
            batch = windows(part, starts, torch.arange(257), device)
            # Independently decode the first and last windows, including the final EOT.
            reference = []
            with path.open("rb") as f:
                for i in starts.tolist():
                    f.seek(2 * (base + i))
                    reference.append(struct.unpack("<257H", f.read(514)))
            require(batch.dtype == torch.long and torch.equal(batch.cpu(), torch.tensor(reference))
                    and reference[-1][-1] == 50256, f"{tag}: wrong window or EOT")
            yield tag, part.numel(), batch


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--archive", type=Path, help="also verify the original offline ZIP and its six files")
    parser.add_argument("--device", default="cuda:0", help="CUDA uses BF16, cpu uses FP32 for local checks")
    args = parser.parse_args()
    check_files(args.data_dir, args.archive)
    device = torch.device(args.device)
    require(device.type in ("cpu", "cuda"), "choose cpu or cuda")
    gpu = device.type == "cuda"
    if gpu:
        require(torch.cuda.is_available(), "CUDA unavailable")
        torch.cuda.set_device(device.index if device.index is not None else 0)
        require(torch.cuda.is_bf16_supported(), "BF16 unavailable")
    torch.set_num_threads(1)
    torch.manual_seed(1200)
    model = NanoGPT().to(device).eval()
    print("NanoGPT", device, "BF16" if gpu else "FP32", "parameters", sum(p.numel() for p in model.parameters()))
    for tag, count, batch in read_batches(args.data_dir, device):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=gpu):
            loss = model(batch)
        require(bool(torch.isfinite(loss)), f"{tag}: nonfinite loss")
        print(f"{tag:20} tokens={count:>8}  windows=2x257  forward=PASS")
    print("NANOGPT DATA: PASS")


if __name__ == "__main__":
    main()
