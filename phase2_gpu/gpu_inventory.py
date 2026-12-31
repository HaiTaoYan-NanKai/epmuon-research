"""Read-only GPU preflight and monitoring. Keep CUDA out of the controller."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys


def _command(cmd, timeout=15, **kwargs):
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, **kwargs)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Cannot run {cmd[0]}: {exc}") from exc
    if proc.returncode:
        raise RuntimeError(f"{cmd[0]} failed: {(proc.stderr or proc.stdout).strip()}")
    return proc.stdout


def _query(fields, kind="gpu"):
    text = _command(["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"])
    rows = [[v.strip() for v in row] for row in csv.reader(text.splitlines()) if row]
    if any(len(row) != fields.count(",") + 1 for row in rows):
        raise RuntimeError(f"Unexpected nvidia-smi {kind} output: {text[:200]}")
    return rows


def _key(uuid):
    return str(uuid).strip().lower().removeprefix("gpu-")


def inspect_gpus():
    """Map CUDA-visible devices to full physical GPU UUIDs. Never claim a busy GPU."""
    inventory = _query("index,uuid,name,driver_version")
    cards = {_key(uid): dict(index=int(i), uuid=uid, name=name, driver=driver)
             for i, uid, name, driver in inventory}
    if len(cards) != len(inventory) or "" in cards:
        raise RuntimeError("Missing or duplicate UUIDs in nvidia-smi inventory")
    env = os.environ.copy()
    if "CUDA_VISIBLE_DEVICES" not in env:
        # Keep the probe off other GPU models on mixed 3090/4090 machines.
        ids = [c["uuid"] for c in cards.values() if c["name"].endswith("RTX 3090")]
        if len(ids) != 6:
            raise RuntimeError(f"Found {len(ids)} RTX 3090s. Set CUDA_VISIBLE_DEVICES to six allocated RTX 3090s.")
        env["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
    mask = env["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(mask)) != len(mask) or not all(mask):
        raise RuntimeError("CUDA_VISIBLE_DEVICES has an empty or duplicate entry")
    # Running the probe in another process releases any CUDA context before
    # checking for other compute clients. CUDA ordinals can differ from SMI indices.
    output = _command([sys.executable, str(Path(__file__).resolve())], timeout=90, env=env)
    probe = json.loads(output.strip().splitlines()[-1])
    keys = [_key(uid) for uid in probe["visible"]]
    if len(keys) != len(set(keys)) or len(keys) != len(mask):
        raise RuntimeError(f"CUDA visibility conflict: requested {mask}, PyTorch sees {probe['visible']}")
    if not set(keys) <= cards.keys():
        raise RuntimeError("CUDA UUIDs do not match nvidia-smi. Check container visibility or driver.")
    selected = [cards[key] for key in keys if cards[key]["name"].endswith("RTX 3090")]
    if len(selected) != 6:
        raise RuntimeError(f"Expected six visible RTX 3090s, got {[cards[k]['name'] for k in keys]}")
    used = {_key(c["uuid"]): c["index"] for c in selected}
    busy = [(used[_key(uid)], pid) for uid, pid in _query("gpu_uuid,pid", "compute-apps")
            if _key(uid) in used]
    if busy:
        raise RuntimeError(f"GPU(s) already in use (SMI index, PID): {busy}. Retry when free.")
    return [dict(card, slot=i, torch_version=probe["torch_version"], cuda_version=probe["cuda_version"])
            for i, card in enumerate(selected)]


def sample_gpus(cards):
    """Return only the assigned GPUs, in slot order. Unsupported counters stay blank."""
    fields = "index,uuid,temperature.gpu,power.draw,clocks.current.sm,utilization.gpu,memory.used"
    rows = {_key(row[1]): row for row in _query(fields)}
    clients = _query("gpu_uuid,pid", "compute-apps")
    result = []
    for card in cards:
        row = rows.get(_key(card["uuid"]))
        if row is None or int(row[0]) != card["index"]:
            raise RuntimeError(f"GPU mapping changed for {card['uuid']}")
        values = [v if v.replace(".", "", 1).isdigit() else "" for v in row[2:]]
        result.append(dict(uuid=card["uuid"], index=card["index"], temperature_c=values[0],
                           power_w=values[1], sm_mhz=values[2], util_pct=values[3],
                           memory_mib=values[4],
                           compute_clients=len({pid for uid, pid in clients if _key(uid) == _key(card["uuid"])})))
    return result


if __name__ == "__main__":
    import torch

    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("CUDA is unavailable. Check the driver, CUDA build of PyTorch and CUDA_VISIBLE_DEVICES.")
    props = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    if any(not getattr(p, "uuid", None) for p in props):
        raise RuntimeError("This PyTorch build does not report GPU UUIDs. Use a newer CUDA build.")
    print(json.dumps(dict(visible=[str(p.uuid) for p in props],
                          torch_version=str(torch.__version__), cuda_version=str(torch.version.cuda))))
