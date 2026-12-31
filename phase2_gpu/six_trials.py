"""Assignment, per-card trials and global reduction for six independent GPUs."""
import csv
import json
import math
import random
import time
from pathlib import Path

import torch

import bench_highdim_gpu as hd
import bench_nanogpt_gpu as gpt
import bench_pinn_gpu as pinn
from optimizers import METHODS
from race import append, device_for, screen, time_ok

NETS = {"pinn": pinn, "nanogpt": gpt}
SEEDS = (1200, 1201, 1202)
PILOT = 901


def tasks(stage):
    return list(NETS) if stage in ("all", "neural") else ([stage] if stage in NETS else [])


def pilot_groups(slot):
    # Keep all three LRs of a method on one physical card.
    if slot < 4:
        return [("nanogpt", METHODS[slot]),
                ("pinn", METHODS[slot]), ("pinn", METHODS[slot + 4])]
    return [("nanogpt", m) for m in METHODS[4 + (slot - 4)*2:6 + (slot - 4)*2]]


def confirmation(slot):
    task = "pinn" if slot < 3 else "nanogpt"
    i = slot % 3
    # Across the three runs, each method's zero-based positions sum to 10 or 11.
    order = list(METHODS)
    random.Random(941 if task == "pinn" else 947).shuffle(order)
    positions = (list(range(8)), [4, 5, 6, 7, 0, 1, 2, 3], [6, 4, 2, 0, 7, 5, 3, 1])[i]
    return task, SEEDS[i], [m for _, m in sorted(zip(positions, order))]


def jobs(phase, slot, stage):
    if phase == "highdim":
        return [hd.TASKS[slot]]
    if phase == "pilot":
        return [(t, m) for t, m in pilot_groups(slot) if t in tasks(stage)]
    t, seed, order = confirmation(slot)
    return [(t, m) for m in order] if t in tasks(stage) else []


def net_args(task, cfg):
    argv = []
    if task == "nanogpt":
        for key in ("train", "train_b", "val", "val_b"):
            flag = "--" + key.split("_")[0] + "-bin" + ("-b" if key.endswith("_b") else "")
            argv.extend([flag, str(Path(cfg["data"]) / (key + ".bin"))])
    if cfg["smoke"]:
        argv += ["--pilot-s", "3", "--wallclock-s", "6"]
        if task == "nanogpt":
            argv += ["--eval-iters", "2"]
    return NETS[task].parse_args(argv)


def grid(task, method):
    mod = NETS[task]
    return mod.ADAM_LRS if method == "AdamW" else mod.MUON_LRS


def identity(card):
    return dict(slot=card["slot"], gpu_index=card["index"], gpu_uuid=card["uuid"])


def run_slot(cfg, root, phase, slot, shard, device):
    card = cfg["cards"][slot]
    planned = jobs(phase, slot, cfg["stage"])
    if phase == "highdim":
        argv = ["--device", str(device), "--out", str(shard), "--tasks", planned[0]]
        if cfg["smoke"]:
            argv += ["--steps", "60", "--seeds", "1200", "--muon-lrs", ".002", "--adam-lrs", ".0002"]
        hd.main(argv)
        return
    pilot = phase == "pilot"
    seed = PILOT if pilot else confirmation(slot)[1]
    for pos, (task, method) in enumerate(planned):
        mod = NETS[task]
        args = net_args(task, cfg)
        args.device = str(device)
        budget = args.pilot_s if pilot else args.wallclock_s
        if pilot:
            rates = list(grid(task, method))
            random.Random(PILOT + METHODS.index(method)).shuffle(rates)
        else:
            rates = [json.loads((root / task / "selected_lrs.json").read_text())[method]]
        for lr in rates:
            label = f'{phase} {task} {method} seed={seed} lr={lr:g} gpu={card["index"]}'
            print("start", label, flush=True)
            # Warm a disposable instance. run() reconstructs model, optimizer, and RNGs.
            mod.run(method, seed, lr, budget, args, device, pilot, warmup_steps=4)
            started = time.time()
            result = mod.run(method, seed, lr, budget, args, device, pilot)
            row = dict(task=task, method=method, seed=seed, lr=lr, dtype=args.dtype,
                       **identity(card), position=pos, started_unix=started, budget_s=budget,
                       timing_ok=int(time_ok(result, budget, task == "nanogpt")), **result)
            append(shard / (task + ".csv"), row)
            print(f"end {label} {mod.METRIC}={row[mod.METRIC]:.6g} "
                  f"t={row['wall_s']:.3f}s steps={row['steps']} finite={row['finite']}", flush=True)


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def require(condition, why):
    if not condition:
        raise RuntimeError(why)


def slot_dir(root, phase, slot):
    return root / "shards" / phase / f"slot{slot}"


def merge_highdim(cfg, root):
    out = root / "highdim"
    out.mkdir(exist_ok=True)
    seeds = SEEDS[:1] if cfg["smoke"] else SEEDS
    for filename, kind in (("pilot.csv", "pilot"), ("selected_lrs.csv", "selected"),
                           ("highdim_results.csv", "test")):
        rows = []
        for card in cfg["cards"]:
            slot = card["slot"]
            shard = slot_dir(root, "highdim", slot)
            part = read_rows(shard / filename)
            conf = json.loads((shard / "config.json").read_text())
            expected = set()
            for m, n in hd.SHAPES:
                for method in METHODS:
                    values = (conf["adam_lrs" if method == "AdamW" else "muon_lrs"]
                              if kind == "pilot" else seeds if kind == "test" else [None])
                    for v in values:
                        expected.add((hd.TASKS[slot], f"{m}x{n}", method, v))
            keys = {(r["task"], r["shape"], r["method"],
                     float(r["lr"]) if kind == "pilot" else int(r["seed"]) if kind == "test" else None)
                    for r in part}
            require(keys == expected and len(keys) == len(part), f"bad grid in {shard}/{filename}")
            rows.extend(dict(**r, **identity(card)) for r in part)
        write_rows(out / filename, rows)
        print(f"merged {filename}: {len(rows)}", flush=True)


def merge_networks(cfg, root, phase):
    pilot = phase == "pilot"
    # A partial or invalid table must not leave an earlier promotion decision visible.
    for task in tasks(cfg["stage"]):
        (root / task / "screen.csv").unlink(missing_ok=True)
    for task in tasks(cfg["stage"]):
        args = net_args(task, cfg)
        out = root / task
        out.mkdir(exist_ok=True)
        metric = NETS[task].METRIC
        selected = {} if pilot else json.loads((out / "selected_lrs.json").read_text())
        rows = []
        for card in cfg["cards"]:
            slot = card["slot"]
            plan = jobs(phase, slot, cfg["stage"])
            expected = [(i, m) for i, (t, m) in enumerate(plan) if t == task]
            if not expected:
                continue
            path = slot_dir(root, phase, slot) / (task + ".csv")
            part = read_rows(path)
            seed = PILOT if pilot else confirmation(slot)[1]
            targets = [(i, m, lr) for i, m in expected
                       for lr in (grid(task, m) if pilot else [selected[m]])]
            actual = [(int(r["position"]), r["method"], float(r["lr"])) for r in part]
            require(sorted(actual) == sorted(targets), f"missing/duplicate trials or wrong LR in {path}")
            budget = args.pilot_s if pilot else args.wallclock_s
            for r in part:
                require(r["task"] == task and int(r["seed"]) == seed and r["dtype"] == args.dtype
                        and float(r["budget_s"]) == budget
                        and all(str(v) == r[k] for k, v in identity(card).items()), f"unpaired row in {path}")
                r["timing_ok"] = int(time_ok(r, budget, task == "nanogpt"))
            rows.extend(part)

        write_rows(out / ("pilot.csv" if pilot else task + "_results.csv"), rows)
        if pilot:
            for m in METHODS:
                scores = [(float(r[metric]), float(r["lr"])) for r in rows if r["method"] == m
                          and int(r["finite"]) and math.isfinite(float(r[metric]))]
                require(scores, f"{task}/{m}: no finite pilot. Check {out}/pilot.csv")
                selected[m] = min(scores)[1]
            (out / "selected_lrs.json").write_text(json.dumps(selected, indent=2) + "\n")
            (out / "config.json").write_text(json.dumps(dict(vars(args), muon_lrs=NETS[task].MUON_LRS,
                    adam_lrs=NETS[task].ADAM_LRS, warmup_steps=4), indent=2) + "\n")
            print(task, "global LRs", selected, flush=True)
        else:
            ok = all(int(r["timing_ok"]) for r in read_rows(out / "pilot.csv"))
            exclusive = not (root / "contention.csv").exists()
            print(task, "pilot timing valid:", ok, "no sampled contention:", exclusive, flush=True)
            screen(args, rows, metric, out, eligible=(ok and not cfg["smoke"] and exclusive))


def worker(root, phase, slot, shard):
    from test_phase2 import check
    from types import SimpleNamespace
    cfg = json.loads((root / "run.json").read_text())
    card = cfg["cards"][slot]
    dev = device_for(SimpleNamespace(device="cuda:0", dtype="bf16"))
    uid = str(torch.cuda.get_device_properties(dev).uuid).lower().removeprefix("gpu-")
    require(torch.cuda.device_count() == 1 and uid == card["uuid"].lower().removeprefix("gpu-"),
            "CUDA worker is not isolated on the scheduled physical GPU")
    print(phase, card, flush=True)
    if phase == cfg["phases"][0]:
        for bf16 in (False, True):
            check(dev, bf16)
        print("FP32 + BF16 checks passed", flush=True)
    run_slot(cfg, root, phase, slot, shard, dev)
