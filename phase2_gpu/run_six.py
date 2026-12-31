"""Launch independent per-GPU workers. Run via run_6x3090.sh from Bash."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
import time

from gpu_inventory import inspect_gpus, sample_gpus

HERE = Path(__file__).resolve().parent
SCRIPT = str(Path(__file__).resolve())
PY = sys.executable
RESULTS = Path("results")


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def prepare(folder):
    """One data process. Install missing corpus readers privately, never replace torch."""
    if (folder / "fineweb.json").is_file():
        meta = load(folder / "fineweb.json")
        for stem in ("train", "train_b", "val", "val_b"):
            path = folder / (stem + ".bin")
            if not path.is_file() or path.stat().st_size != 2 * meta["tokens"][path.name]:
                raise RuntimeError(f"Bad file {path}. Use a new --data-dir.")
        print("Reusing", folder)
        return
    target = RESULTS / f".data-tools-{sys.version_info.major}.{sys.version_info.minor}"
    env = dict(os.environ, PYTHONPATH=str(target.resolve()) + os.pathsep + os.getenv("PYTHONPATH", ""))
    probe = [PY, "-c", "import pyarrow.parquet, huggingface_hub, tiktoken, requests"]
    if subprocess.run(probe, env=env, stderr=subprocess.DEVNULL).returncode:
        subprocess.run([PY, "-m", "pip", "install", "--target", str(target), "--upgrade",
                        "-r", "requirements-data.txt"], check=True)
    subprocess.run([PY, "prepare_data.py", "--out", str(folder)], env=env, check=True)


def git_id():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unversioned"


def start(cmd, log, env):
    with log.open("a") as stream:
        return subprocess.Popen(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True)


def stop(proc):
    if proc is None or proc.poll() is not None:
        return
    # Only signal the process group created by this controller.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def monitor(root, cards, phase):
    from race import append
    try:
        for row in sample_gpus(cards):
            append(root / "gpu.csv", dict(unix=time.time(), phase=phase, **row))
            if row["compute_clients"] > 1:
                print("WARNING shared GPU", row["index"], "during", phase)
                if phase in ("pilot", "confirm"):
                    append(root / "contention.csv", dict(unix=time.time(), phase=phase, **row))
    except RuntimeError as exc:
        print("Could not sample GPU counters:", exc)


def run_phase(root, cfg, phase):
    from six_trials import jobs, slot_dir
    active = {}
    started = time.monotonic()
    try:
        for card in cfg["cards"]:
            slot = card["slot"]
            if not jobs(phase, slot, cfg["stage"]):
                continue
            final = slot_dir(root, phase, slot)
            if final.is_dir():
                print(f"{phase} slot{slot} already complete")
                continue
            final.parent.mkdir(parents=True, exist_ok=True)
            partial = Path(tempfile.mkdtemp(prefix=f".partial{slot}-", dir=final.parent))
            log = root / "logs" / f"{phase}-{slot}.log"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=card["uuid"])
            cmd = [PY, SCRIPT, "_worker", str(root), phase, str(slot), str(partial)]
            active[slot] = (start(cmd, log, env), log, partial, final)
            print(f"{phase} slot{slot} -> GPU {card['index']} | {log}")
        next_report = 0.
        errors = []
        while active:
            for slot, (proc, log, partial, final) in list(active.items()):
                code = proc.poll()
                if code is None:
                    continue
                if code == 0:
                    partial.rename(final)
                    print(f"finished {phase} slot{slot}")
                else:
                    errors.append(str(log))
                    print(f"FAILED {phase} slot{slot}, see {log}. Other slots will finish.")
                del active[slot]
            now = time.monotonic()
            if active and now >= next_report:
                monitor(root, cfg["cards"], phase)
                print(f"{phase} {now - started:.0f}s elapsed, active slots {list(active)}")
                next_report = now + 30
            if active:
                time.sleep(1)
        if errors:
            raise RuntimeError("Failed workers: " + ", ".join(errors))
    finally:
        for proc, *_ in active.values():
            stop(proc)


def archive(root):
    path = root.with_suffix(".tar.gz")
    # Only statistics, configuration and logs. Never include training data or partial rows.
    with tarfile.open(path, "w:gz") as stream:
        for name in ("run.json", "complete.json", "fineweb.json", "contention.csv",
                     "gpu.csv", "logs", "highdim", "pinn", "nanogpt"):
            p = root / name
            if p.exists():
                stream.add(p, arcname=root.name + "/" + p.name)
        for p in root.glob("shards/highdim/slot*/config.json"):
            stream.add(p, arcname=str(p.relative_to(root.parent)))
    print("RESULT", path.resolve())


def plan(stage):
    from six_trials import confirmation, hd, jobs
    for slot in range(6):
        t, seed, order = confirmation(slot)
        print(f"slot{slot}", hd.TASKS[slot] if stage in ("highdim", "all") else "",
              "pilot", jobs("pilot", slot, stage),
              f"confirm {t}/{seed} {order}" if jobs("confirm", slot, stage) else "")


def launch(args):
    from six_trials import merge_highdim, merge_networks, tasks
    if args.resume:
        root = args.resume.resolve()
        if not (root / "run.json").is_file():
            raise RuntimeError(f"Expected a run directory with run.json: {root}")
        cfg = load(root / "run.json")
        if (root / "complete.json").exists():
            archive(root)
            return
        if cfg["commit"] != git_id():
            raise RuntimeError("Resume from the same git commit, or start a fresh run.")
    else:
        label = "smoke" if args.smoke else args.stage
        root = RESULTS / (datetime.datetime.now().strftime("six-%Y%m%d-%H%M%S-") + label)
        phases = (["highdim"] if args.stage in ("all", "highdim") else [])
        phases += ["pilot", "confirm"] if tasks(args.stage) else []
        cfg = dict(stage=args.stage, smoke=args.smoke, data=str(args.data_dir.resolve()),
                   phases=phases, commit=git_id())
    cards = inspect_gpus()
    if args.resume and cfg["cards"] != cards:
        raise RuntimeError("GPU assignment or software changed. Restore original visibility or start a new run.")
    if not args.resume:
        (root / "logs").mkdir(parents=True, exist_ok=False)
        cfg["cards"] = cards
        save(root / "run.json", cfg)
    print("RUN", root.resolve())
    for card in cards:
        print(f"slot{card['slot']} GPU {card['index']} {card['name']} {card['uuid']}")
    plan(cfg["stage"])
    data_proc = None
    try:
        if "nanogpt" in tasks(cfg["stage"]):
            log = root / "logs" / "data.log"
            print("Checking FineWeb-Edu |", log)
            data_proc = start([PY, SCRIPT, "_data", cfg["data"]], log,
                              dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        for phase in cfg["phases"]:
            if phase == "pilot" and data_proc:
                if data_proc.wait():
                    raise RuntimeError(f"Data preparation failed. See {log}.")
                folder = Path(cfg["data"])
                stamp = {f: (folder / f).stat().st_mtime_ns for f in
                         ("fineweb.json", "train.bin", "train_b.bin", "val.bin", "val_b.bin")}
                if "corpus" in cfg and cfg["corpus"] != stamp:
                    raise RuntimeError("Token files changed during this run. Start a fresh run.")
                cfg["corpus"] = stamp
                save(root / "run.json", cfg)
                save(root / "fineweb.json", load(folder / "fineweb.json"))
            if phase == "confirm" and "corpus" in cfg:
                if any((Path(cfg["data"]) / f).stat().st_mtime_ns != stamp
                       for f, stamp in cfg["corpus"].items()):
                    raise RuntimeError("Token files changed during tuning. Start a fresh run.")
            run_phase(root, cfg, phase)
            if phase == "highdim":
                merge_highdim(cfg, root)
            else:
                merge_networks(cfg, root, phase)
        save(root / "complete.json", dict(finished=time.time(), smoke=cfg["smoke"]))
        archive(root)
    except BaseException:
        print(f"After correcting the problem: bash run_6x3090.sh --resume {root}", file=sys.stderr)
        raise
    finally:
        stop(data_proc)


def main():
    os.chdir(HERE)
    if sys.argv[1:2] == ["_worker"]:
        from six_trials import worker
        worker(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), Path(sys.argv[5]))
        return
    if sys.argv[1:2] == ["_data"]:
        prepare(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "highdim", "neural", "pinn", "nanogpt"), default="all")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--plan", action="store_true", help="print assignment without using any GPUs")
    parser.add_argument("--check", action="store_true", help="verify visible GPUs without running trials")
    parser.add_argument("--smoke", action="store_true", help="short pipeline check, never eligible for GO")
    parser.add_argument("--resume", type=Path, help="reuse complete shards of an interrupted directory")
    args = parser.parse_args()
    if args.plan:
        plan(args.stage)
        return
    if args.check:
        for card in inspect_gpus():
            print(card)
        return
    if args.resume and (args.smoke or args.stage != "all" or args.data_dir != Path("data")):
        parser.error("--resume uses the original run settings. Pass only its directory.")
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / ".six.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("a six-card run is already active in this checkout")
        def interrupted(sig, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted)
        launch(args)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        sys.exit(f"ERROR: {exc}")
