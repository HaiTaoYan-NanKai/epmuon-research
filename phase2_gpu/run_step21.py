"""Paired PINN layer attribution. One fresh seed per physical card, no DDP."""
import argparse
import csv
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
import signal
import sys
import tarfile
import time

from gpu_inventory import inspect_gpus, sample_gpus
from run_six import HERE, git_id, load, save, start, stop
from step21_stats import aggregate

RESULTS = HERE / "results"
VERSION = "pinn-factorial-v1"
ORDERS = ("00 10 11 01", "10 01 00 11", "01 11 10 00",
          "11 00 01 10", "00 01 10 11", "11 10 01 00")


def settings(smoke):
    return dict(steps=60 if smoke else 3000, seconds=3 if smoke else 120,
                lr=.008, aux_lr=.0003, beta=.9, beta_macro=.7, beta_micro=.98,
                rank=8, refresh_period=30, warmup_steps=4, dtype="fp32", layers=8,
                width=128, wave=8, k_pi=6.5, grid=128, bc_weight=2.,
                interior=4096, boundary=512)


def design(smoke):
    plans = []
    for slot, pattern in enumerate(ORDERS):
        order = pattern.split()
        plans.append(dict(slot=slot, seed=(91300 if smoke else 1300) + slot,
                          time=order, steps=order[::-1]))
    return plans


def print_plan(smoke):
    hp = settings(smoke)
    print(VERSION, "SMOKE" if smoke else "FORMAL", f"time={hp['seconds']}s steps={hp['steps']}")
    for d in design(smoke):
        print(f"slot{d['slot']} seed={d['seed']} time={' '.join(d['time'])} steps={' '.join(d['steps'])}")
    print("TOTAL 48 trials | 6 paired seeds x 4 arms x 2 budgets")


def append(path, row):
    header = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, list(row))
        if header:
            writer.writeheader()
        writer.writerow(row)


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def worker(root, slot, dest):
    import torch
    from step21_trial import run_arm
    cfg = load(root / "run.json")
    hp, card, plan = cfg["settings"], cfg["cards"][slot], cfg["plan"][slot]
    device = torch.device("cuda:0")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Worker must see one GPU")
    prop = torch.cuda.get_device_properties(device)
    if str(prop.uuid).lower().removeprefix("gpu-") != card["uuid"].lower().removeprefix("gpu-"):
        raise RuntimeError("Physical GPU mismatch")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    seed = plan["seed"]
    for track in ("time", "steps"):
        for pos, arm in enumerate(plan[track]):
            print(f"start {track} seed={seed} arm={arm}", flush=True)
            run_arm(hp, seed, arm, track, device, warmup=True)
            started = time.time()
            result = run_arm(hp, seed, arm, track, device)
            row = dict(track=track, slot=slot, gpu_index=card["index"], gpu_uuid=card["uuid"],
                       seed=seed, arm=arm, hidden=int(arm[0]), endpoints=int(arm[1]),
                       position=pos, lr=hp["lr"], budget_steps=hp["steps"] if track=="steps" else "",
                       budget_s=hp["seconds"] if track=="time" else "", started_unix=started, **result)
            append(dest, row)
            print(f"end {track} seed={seed} arm={arm} n={row['steps']} "
                  f"t={row['wall_s']:.4f}s rel_L2={row['relative_l2']:.7g}", flush=True)
            if not row["finite"] or not row["relative_l2"] > 0:
                raise RuntimeError(f"Invalid result in {dest}")


def validate(rows, card, plan, hp):
    expected = [(track, i, arm) for track in ("time", "steps") for i, arm in enumerate(plan[track])]
    if len(rows) != 8:
        raise ValueError("Need eight records per card")
    for r, (track, pos, arm) in zip(rows, expected):
        target = dict(arm=arm, position=pos, track=track, hidden=arm[0], endpoints=arm[1],
                      seed=plan["seed"], slot=plan["slot"], gpu_index=card["index"],
                      gpu_uuid=card["uuid"], finite=1, lr=hp["lr"],
                      budget_steps=hp["steps"] if track=="steps" else "",
                      budget_s=hp["seconds"] if track=="time" else "")
        if any(str(r[k]) != str(v) for k, v in target.items()):
            raise ValueError(f"Unexpected row, expected {target}")
        if not all(math.isfinite(float(v)) for k, v in r.items()
                   if k not in ("track", "gpu_uuid") and v != ""):
            raise ValueError("Nonfinite observation")
        seconds, n = float(r["wall_s"]), int(r["steps"])
        if n <= 0 or seconds <= 0 or float(r["relative_l2"]) <= 0:
            raise ValueError("Invalid budget or loss")
        if track == "steps" and n != hp["steps"]:
            raise ValueError("Fixed-step budget missed")
        energy = sum(float(r[k + "_relative_sq"]) for k in ("low", "high", "other"))
        if not math.isclose(energy, float(r["relative_l2"])**2, rel_tol=2e-4, abs_tol=1e-10):
            raise ValueError("Invalid error decomposition")
        r["budget_ok"] = int(track == "steps" or hp["seconds"] <= seconds <= hp["seconds"]*1.01 + 1e-9)
    return rows


def dispatch(root, cfg):
    active = {}
    failed = []
    began = time.monotonic()
    try:
        for card in cfg["cards"]:
            slot = card["slot"]
            final = root / f"slot{slot}.csv"
            if final.exists():
                validate(records(final), card, cfg["plan"][slot], cfg["settings"])
                print("Reuse completed", final)
                continue
            part = root / f"slot{slot}.pending"
            if part.exists():
                part.rename(root / f"slot{slot}.{time.time_ns()}.incomplete")
            log = root / "logs" / f"slot{slot}.log"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=card["uuid"], PYTHONUNBUFFERED="1")
            cmd = [sys.executable, str(Path(__file__).resolve()), "_worker", str(root), str(slot), str(part)]
            active[slot] = (start(cmd, log, env), log, part, final)
            print(f"slot{slot} GPU {card['index']} seed={cfg['plan'][slot]['seed']} | {log}")
        next_sample = 0.
        while active:
            for slot, (proc, log, part, final) in list(active.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                if rc:
                    failed.append(str(log))
                    print("FAILED", log)
                else:
                    validate(records(part), cfg["cards"][slot], cfg["plan"][slot], cfg["settings"])
                    part.replace(final)
                    print(f"finished slot{slot}")
                del active[slot]
            now = time.monotonic()
            if active and now >= next_sample:
                try:
                    samples = sample_gpus(cfg["cards"])
                    for r in samples:
                        idx = int(r["index"])
                        busy = any(cfg["cards"][s]["index"] == idx for s in active)
                        append(root / "gpu.csv", dict(unix=time.time(), assigned=int(busy), **r))
                        if busy and r["compute_clients"] > 1:
                            print("WARNING shared GPU", idx)
                except (RuntimeError, ValueError, OSError) as exc:
                    append(root / "monitor_errors.csv", dict(unix=time.time(), message=str(exc)))
                    print("WARNING GPU monitoring failed", exc)
                print(f"{now-began:.0f}s elapsed, active slots {list(active)}")
                next_sample = now + (5 if cfg["smoke"] else 20)
            if active:
                time.sleep(1)
        if failed:
            raise RuntimeError("See failed worker logs: " + ", ".join(failed))
    finally:
        for proc, *_ in active.values():
            stop(proc)


def collect(root, cfg):
    hp, cards = cfg["settings"], cfg["cards"]
    if len(cards) != 6 or len({c["uuid"] for c in cards}) != 6 or len({c["index"] for c in cards}) != 6:
        raise ValueError("Expected six distinct physical GPUs")
    all_rows = []
    for slot, card in enumerate(cards):
        all_rows.extend(validate(records(root / f"slot{slot}.csv"), card, cfg["plan"][slot], hp))
    with (root / "trials.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    reasons = []
    misses = sum(1 for r in all_rows if not r["budget_ok"])
    if misses and not cfg["smoke"]:
        reasons.append(f"{misses} time budgets outside tolerance")
    gpu = records(root / "gpu.csv") if (root / "gpu.csv").exists() else []
    seen = {r["uuid"] for r in gpu if int(r["assigned"]) and int(r["compute_clients"]) >= 1}
    if seen != {c["uuid"] for c in cards} or (root / "monitor_errors.csv").exists():
        reasons.append("incomplete GPU monitoring")
    if any(int(r["assigned"]) and int(r["compute_clients"]) > 1 for r in gpu):
        reasons.append("sampled GPU contention")
    status = "HOLD" if reasons else ("SMOKE_OK" if cfg["smoke"] else "COMPLETE")
    aggregate(all_rows, root, eligible=(status == "COMPLETE"))
    info = dict(status=status, reasons=reasons, smoke=cfg["smoke"], rows=len(all_rows),
                time_misses=misses, finished=time.time())
    save(root / "complete.json", info)
    print(status, info)
    for row in records(root / "summary.csv"):
        if row["contrast"] in ("hidden", "endpoints", "interaction", "11_vs_00"):
            print(row["track"], row["contrast"], "ratio", round(float(row["geometric_ratio"]), 5),
                  "negative", row["negative_count"] + "/6")
    return info


def archive(root):
    out = root.with_suffix(".tar.gz")
    with tarfile.open(out, "w:gz") as t:
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix in (".csv", ".log", ".json", ".py", ".sh"):
                t.add(path, arcname=str(path.relative_to(root.parent)))
    print("RESULT", out)
    return out


# ZIP deployments may lack .git. Keep the exact training files beside the results.
SOURCES = ("run_step21.sh", "run_step21.py", "step21_trial.py", "step21_stats.py",
           "bench_pinn_gpu.py", "optimizers.py", "race.py", "run_six.py", "gpu_inventory.py")


def launch(smoke, resume):
    if resume:
        root = resume.resolve()
        if root.parent != RESULTS or not root.name.startswith("step21-"):
            raise ValueError("Use a Step 21 directory under results/")
        cfg = load(root / "run.json")
        smoke = cfg["smoke"]
        if (root / "complete.json").exists():
            archive(root)
            return
        for name in SOURCES:
            if (root / "src" / name).read_bytes() != (HERE / name).read_bytes():
                raise ValueError("Code changed since the run: " + name)
        if (cfg["version"] != VERSION or cfg["settings"] != settings(smoke)
                or cfg["plan"] != design(smoke) or cfg["cards"] != inspect_gpus()):
            raise ValueError("Original design, GPU order and software required for resume")
    else:
        cards = inspect_gpus()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        root = RESULTS / ("step21-" + stamp + ("-smoke" if smoke else "-formal"))
        root.mkdir()
        (root / "logs").mkdir()
        (root / "src").mkdir()
        for name in SOURCES:
            (root / "src" / name).write_bytes((HERE / name).read_bytes())
        cfg = dict(version=VERSION, commit=git_id(), smoke=smoke, settings=settings(smoke),
                   plan=design(smoke), cards=cards, started=time.time())
        save(root / "run.json", cfg)
    print("RUN", root)
    print_plan(smoke)
    try:
        dispatch(root, cfg)
        info = collect(root, cfg)
        archive(root)
    except BaseException:
        print(f"After correcting the problem: bash run_step21.sh --resume {root}", file=sys.stderr)
        raise
    if info["status"] == "HOLD":
        print("Do not treat this batch as eligible. Inspect complete.json.")


def main():
    os.chdir(HERE)
    if sys.argv[1:2] == ["_worker"]:
        worker(Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="check six free RTX 3090s without training")
    action.add_argument("--plan", action="store_true", help="print assignment without touching GPUs")
    action.add_argument("--smoke", action="store_true", help="different seeds, 60 steps and 3s, diagnostic only")
    action.add_argument("--resume", type=Path, help="resume unfinished cards in a Step 21 run directory")
    args = parser.parse_args()
    if args.plan:
        print_plan(False)
        return
    if args.check:
        for card in inspect_gpus():
            print(card)
        return
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / ".six.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("a six-card run is already active in this checkout")

        def interrupted(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted)
        launch(args.smoke, args.resume)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"ERROR: {exc}")
