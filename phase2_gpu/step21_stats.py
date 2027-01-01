"""Paired, descriptive 2x2 effects for Step 21. Never pool the two budgets."""
import csv
import math
from pathlib import Path
from statistics import mean, stdev

TRACKS = ("steps", "time")
ARMS = ("00", "10", "01", "11")  # hidden, endpoints
SECONDARY = ("steps", "wall_s", "relative_pde", "boundary_rms", "high_mode_abs_error", "linf")


def _effects(by_arm):
    a, b, c, d = (math.log(by_arm[arm]["relative_l2"]) for arm in ARMS)
    return {
        "hidden": ((b - a) + (d - c)) / 2,
        "endpoints": ((c - a) + (d - b)) / 2,
        "interaction": (d - c) - (b - a),
        "10_vs_00": b - a, "01_vs_00": c - a,
        "11_vs_01": d - c, "11_vs_10": d - b, "11_vs_00": d - a,
    }


def _write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows, out: Path, eligible: bool):
    """Use six paired seeds per track. Negative log changes mean less error.

    Interaction compares two error ratios, so its sign is not a win count.
    The caller supplies eligibility after device, budget and timing checks.
    """
    indexed = {}
    for row in rows:
        key = row["track"], int(row["seed"]), row["arm"]
        if key in indexed:
            raise ValueError(f"Duplicate observation {key}")
        values = {field: float(row[field]) for field in ("relative_l2", *SECONDARY)}
        if values["relative_l2"] <= 0 or not all(map(math.isfinite, values.values())):
            raise ValueError(f"Undefined metric or logarithm for {key}")
        indexed[key] = values
    seeds = sorted({seed for _, seed, _ in indexed})
    expected = {(track, seed, arm) for track in TRACKS for seed in seeds for arm in ARMS}
    if len(seeds) != 6 or set(indexed) != expected:
        raise ValueError("Need four arms for the same six seeds under both budgets")

    effects, summary, arms = [], [], []
    for track in TRACKS:
        label = dict(track=track, eligible=int(eligible))
        paired = [_effects({a: indexed[track, seed, a] for a in ARMS}) for seed in seeds]
        for seed, record in zip(seeds, paired):
            effects.append(dict(**label, seed=seed, **record))
        for contrast in paired[0]:
            x = [record[contrast] for record in paired]
            mu = mean(x)
            summary.append(dict(**label, contrast=contrast, n=len(x), mean_log=mu,
                                sd_log=stdev(x), min_log=min(x), max_log=max(x),
                                geometric_ratio=math.exp(mu), percent_change=100 * math.expm1(mu),
                                negative_count=sum(v < 0 for v in x)))
        for arm in ARMS:
            block = [indexed[track, seed, arm] for seed in seeds]
            errors = [v["relative_l2"] for v in block]
            arms.append(dict(**label, arm=arm, n=len(block), mean_relative_l2=mean(errors),
                             sd_relative_l2=stdev(errors),
                             **{"mean_" + k: mean(v[k] for v in block) for k in SECONDARY}))
    out.mkdir(exist_ok=True, parents=True)
    _write(out / "effects.csv", effects)
    _write(out / "summary.csv", summary)
    _write(out / "arms.csv", arms)
