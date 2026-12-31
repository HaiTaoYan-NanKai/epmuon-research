"""Paired wall-clock comparison shared by PINN and NanoGPT."""
import csv
import json
import math
from pathlib import Path
import random
import time

import torch
from optimizers import BASELINES, METHODS, PROPOSALS, add_options


def device_for(args):
    dev = torch.device(args.device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Install CUDA-enabled PyTorch or select --device cpu for smoke tests")
        torch.cuda.set_device(dev.index if dev.index is not None else 0)
        if args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Use --dtype fp32 on this device")
        torch.backends.cuda.matmul.allow_tf32 = False
    return dev


def results_dir(args, device):
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Pass --out with a new path to preserve existing results in {out}")
    out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    config = dict(vars(args), hardware=gpu, torch_version=torch.__version__)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return out


def append(path, row):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def add_race_args(p, task, seconds, pilot_seconds, dtype):
    p.set_defaults(task=task)
    add_options(p)
    p.add_argument("--out", default=f"results/{task}")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--seeds", type=int, nargs="+", default=[1200, 1201, 1202])
    p.add_argument("--pilot-seed", type=int, default=901)
    p.add_argument("--wallclock-s", type=float, default=seconds)
    p.add_argument("--pilot-s", type=float, default=pilot_seconds)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["bf16", "fp32"], default=dtype)


def train_for(device, seconds, step_fn, split=False):
    """Count complete updates. Synchronize each step to limit overshoot to one update."""
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    elapsed = first_s = 0.
    steps = first = 0
    while elapsed < seconds:
        second = split and elapsed >= seconds * .5
        step_fn(steps, second)
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        if not second:
            first_s = elapsed
            first += 1
        steps += 1
    return steps, elapsed, first, first_s


def time_ok(row, seconds, split):
    def close(value, budget):
        return abs(float(value) - budget) <= .01 * budget + 1e-9
    if not close(row["wall_s"], seconds):
        return False
    if split:
        return (int(row["steps_a"]) > 0 and int(row["steps_b"]) > 0
                and close(row["wall_a_s"], seconds / 2)
                and close(row["wall_b_s"], seconds / 2)
                and abs(float(row["wall_s"]) - float(row["wall_a_s"])
                        - float(row["wall_b_s"])) < 1e-6)
    return True


def screen(args, rows, metric, out, *, eligible=True):
    """Require a complete paired grid. A three-seed screen is not a significance test."""
    table = {(r["method"], int(r["seed"])): float(r[metric]) for r in rows}
    required = {(m, s) for m in METHODS for s in args.seeds}
    valid = (eligible and len(set(args.seeds)) == len(args.seeds) == 3
             and set(args.methods) == set(METHODS) and set(table) == required
             and len(rows) == len(required) and torch.device(args.device).type == "cuda"
             and all(int(r["finite"]) == 1 and math.isfinite(float(r[metric]))
                     and time_ok(r, args.wallclock_s, args.task == "nanogpt") for r in rows))
    for name in PROPOSALS:
        if name not in args.methods:
            continue
        gains = []
        if valid:
            for seed in args.seeds:
                best = min(table[b, seed] for b in BASELINES)
                value = table[name, seed]
                gains.append((best - value) / max(best, 1e-30) if args.task == "pinn" else best - value)
        delta = sum(gains) / len(gains) if gains else math.nan
        wins = sum(g > 0 for g in gains)
        status = "HOLD" if not valid else ("GO" if wins == 3 else "NO_GO")
        record = dict(method=name, metric=metric, paired_wins=wins if valid else "",
                      mean_gain=delta if valid else "", status=status)
        append(out / "screen.csv", record)
        print(record, flush=True)


def race(args, run, metric, muon_lrs, adam_lrs):
    if (min(args.wallclock_s, args.pilot_s) <= 0 or args.pilot_seed in args.seeds
            or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.methods)) != len(args.methods)
            or len(muon_lrs) != len(adam_lrs)):
        raise ValueError("use positive budgets, equal grid sizes and distinct methods/seeds")
    args.muon_lrs, args.adam_lrs = muon_lrs, adam_lrs
    device = device_for(args)
    out = results_dir(args, device)
    print(f"{args.task}: {out} on {device}, metric={metric}", flush=True)

    def trial(name, seed, lr, pilot):
        seconds = args.pilot_s if pilot else args.wallclock_s
        result = run(name, seed, lr, seconds, args, device, pilot)
        row = dict(method=name, seed=seed, lr=lr, budget_s=seconds, dtype=args.dtype, **result)
        append(out / ("pilot.csv" if pilot else f"{args.task}_results.csv"), row)
        print(f"{'pilot' if pilot else 'test'} {name} seed={seed} lr={lr:g} "
              f"{metric}={row[metric]:.6g} steps={row['steps']} t={row['wall_s']:.3f}s "
              f"finite={row['finite']}", flush=True)
        return row

    selected = {}
    for name in args.methods:
        grid = adam_lrs if name == "AdamW" else muon_lrs
        pilot = [trial(name, args.pilot_seed, lr, True) for lr in grid]
        scores = [(r[metric], r["lr"]) for r in pilot if r["finite"] and math.isfinite(r[metric])]
        if not scores:
            raise RuntimeError(f"{name}: no valid pilot. Check finite losses and for GPT both steps_a and steps_b > 0 in {out}/pilot.csv. Increase --pilot-s for very slow devices.")
        selected[name] = min(scores)[1]
    (out / "selected_lrs.json").write_text(json.dumps(selected, indent=2) + "\n")
    rows = []
    for seed in args.seeds:
        order = list(args.methods)
        random.Random(seed).shuffle(order)
        rows.extend(trial(m, seed, selected[m], False) for m in order)
    screen(args, rows, metric, out)
