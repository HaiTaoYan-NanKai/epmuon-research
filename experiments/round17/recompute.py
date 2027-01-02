"""Independent Round 17 reconstruction, Python 3.10+. No training or archive code is executed."""
import argparse
import csv
import io
import json
import math
import tarfile
from pathlib import Path
from statistics import mean, median, stdev

HERE = Path(__file__).resolve().parent
RUN = "step21-20270102-222634-formal"
SEEDS = tuple(range(1300, 1306))
TRACKS = ("steps", "time")
ARMS = ("00", "10", "01", "11")
ORDERS = ("00 10 11 01", "10 01 00 11", "01 11 10 00", "11 00 01 10", "00 01 10 11", "11 10 01 00")
COMPS = ("low_relative_sq", "high_relative_sq", "other_relative_sq")
METRICS = ("relative_l2", "linf", "crest", "relative_pde", "boundary_rms", "high_mode_abs_error",
           "steps", "wall_s", "steps_per_s", "train_peak_gib", *COMPS)
SIMPLE = (("10", "00"), ("11", "01"), ("01", "00"), ("11", "10"), ("11", "00"))


def require(test, msg):
    if not test:
        raise ValueError(msg)


def unpack(path):
    data = {}
    with tarfile.open(path, 'r:gz') as f:
        for member in f:
            name = member.name.removeprefix(RUN + "/")
            require(member.isfile() and name not in data and member.size < 2_000_000, name)
            data[name] = f.extractfile(member).read()
    return data


def rows(data, name):
    return list(csv.DictReader(io.StringIO(data[name].decode())))


def write(folder, name, table):
    with (folder / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def verify_slots(data):
    cfg = json.loads(data["run.json"])
    done = json.loads(data["complete.json"])
    require(not cfg["smoke"] and not done["smoke"] and done["status"] == "COMPLETE"
            and done["rows"] == 48 and not done["reasons"] and done["time_misses"] == 0, "completion")
    hp = cfg["settings"]
    require(hp == dict(steps=3000, seconds=120, lr=.008, aux_lr=.0003, beta=.9,
                       beta_macro=.7, beta_micro=.98, rank=8, refresh_period=30, warmup_steps=4,
                       dtype="fp32", layers=8, width=128, wave=8, k_pi=6.5, grid=128,
                       bc_weight=2., interior=4096, boundary=512), "design")
    cards = cfg["cards"]
    require(len(cfg["plan"]) == len(cards) == len({c['uuid'] for c in cards}) == 6, "cards")
    gpu = rows(data, "gpu.csv")
    require(not any("monitor_errors" in key for key in data), "monitoring errors")
    for r in gpu:
        require(cards[int(r["index"])]["uuid"] == r["uuid"] and int(r["compute_clients"]) <= 1, "GPU")
    clients = [g for g in gpu if g["assigned"] == g["compute_clients"] == "1"]
    raw, trials = [], {}
    for i, seed in enumerate(SEEDS):
        card, plan = cards[i], cfg["plan"][i]
        order = ORDERS[i].split()
        require(card["slot"] == card["index"] == i and card["name"].endswith("RTX 3090"), "mapping")
        require(plan == dict(seed=seed, slot=i, time=order, steps=order[::-1]), "plan")
        source = rows(data, f"slot{i}.csv")
        lines = data[f"logs/slot{i}.log"].decode().splitlines()
        require(len(source) == 8 and len(lines) == 16, "slot length")
        last = cfg["started"]
        for j, r in enumerate(source):
            track, pos = ("time" if j < 4 else "steps"), j % 4
            a = plan[track][pos]
            key = (track, seed, a)
            expected = dict(track=track, seed=seed, arm=a, slot=i, gpu_index=i, gpu_uuid=card["uuid"],
                            hidden=a[0], endpoints=a[1], position=pos, lr=.008, finite=1,
                            budget_steps=3000 if track == "steps" else "",
                            budget_s=120 if track == "time" else "")
            require(key not in trials and all(r[k] == str(v) for k, v in expected.items()), str(key))
            numeric = {k: float(v) for k, v in r.items() if k not in ("track", "arm", "gpu_uuid") and v}
            require(all(map(math.isfinite, numeric.values())), "non-finite field")
            t, n, w, R = numeric["started_unix"], int(r["steps"]), numeric["wall_s"], numeric["relative_l2"]
            require(last <= t and t+w < done["finished"] and n > 0 and w > 0 and R > 0, "clock")
            last = t + w
            require((120 <= w <= 121.2) if track == "time" else (n == 3000), "budget")
            tag = f"{track} seed={seed} arm={a}"
            require(lines[j*2:j*2+2] == ["start " + tag, f"end {tag} n={n} t={w:.4f}s rel_L2={R:.7g}"],
                    f"log {key}")
            hits = sum(g["uuid"] == card["uuid"] and t <= float(g["unix"]) <= t+w for g in clients)
            require(hits > 0, "no sample near trial")
            low, high, other = (numeric[k] for k in COMPS)
            l, h = (numeric[k + "_mode_signed_error"] for k in ("low", "high"))
            recon = math.sqrt(.8*(l*l+h*h) + other)
            closure = (low + high + other) / R**2 - 1
            require(min(low, high, other) >= 0 and numeric["high_mode_abs_error"] == abs(h)
                    and abs(closure) < 2e-6 and abs(recon/R-1) < 2e-6
                    and max(abs(.8*l*l-low),abs(.8*h*h-high)) < 1e-8, "modal check")
            raw.append({**r, "budget_ok": "1"})
            d = {k: v for k,v in r.items() if k != "gpu_uuid"}
            d.update(steps_per_s=n/w, crest=4*numeric["linf"]/(math.sqrt(5)*R),
                     phase_30=(n-1)%30+1 if a != "00" else "", observed_samples=hits,
                     reconstructed_l2=recon, energy_relative_gap=closure, budget_ok=1)
            trials[key] = d
    require(raw == rows(data,"trials.csv"), "original merge disagrees")
    print("48 rows matched, logs and budgets OK. Elapsed", done["finished"]-cfg["started"])
    print("GPU samples, active single-client samples, peak deg C, median utilization, SM MHz",
          len(gpu), len(clients), max(float(r["temperature_c"]) for r in clients),
          median(float(r["util_pct"]) for r in clients), sorted(set(r["sm_mhz"] for r in clients)))
    print("Max relative energy gap, max absolute L2 reconstruction gap, samples inside windows",
          max(abs(r["energy_relative_gap"]) for r in trials.values()),
          max(abs(r["reconstructed_l2"]-float(r["relative_l2"])) for r in trials.values()),
          sum(r["observed_samples"] for r in trials.values()))
    return trials


def contrasts(c):
    # c holds five oriented log ratios. The same linear map is applied to modal contributions.
    h0,h1,e0,e1,both = c
    return dict(hidden=(h0+h1)/2, endpoints=(e0+e1)/2, interaction=h1-h0,
                **{f"{a}_vs_{b}": v for (a,b),v in zip(SIMPLE,c)})


def effects(block, metric):
    return contrasts([math.log(float(block[a][metric])/float(block[b][metric])) for a,b in SIMPLE])


def partition(block, component):
    # Reconcile FP32 roundoff in the orthogonal remainder. No pooling across seeds.
    def piece(a):
        x = block[a]
        z = float(x["relative_l2"])**2
        q = float(x[component]) if component != COMPS[2] else z-sum(float(x[j]) for j in COMPS[:2])
        return z, q
    def part(a,b):
        u,i = piece(a)
        v,j = piece(b)
        weight = .5*math.log1p((u-v)/v)/(u-v) if u != v else .5/u
        return (i-j)*weight
    return contrasts([part(a,b) for a,b in SIMPLE])


def summary(x):
    n, mu, sd = len(x), mean(x), stdev(x)
    # t(.975,5) reference only, unadjusted. Leave each seed out once.
    interval = 2.570581835636305*sd/math.sqrt(n)
    loo = [math.exp(mean(x[:i]+x[i+1:])) for i in range(n)]
    return dict(n=n, mean_log=mu, sd_log=sd, min_log=min(x), max_log=max(x),
                geometric_ratio=math.exp(mu), percent_change=100*math.expm1(mu),
                negative_count=sum(z < 0 for z in x), median_ratio=median(list(map(math.exp,x))),
                t95_low=math.exp(mu-interval), t95_high=math.exp(mu+interval),
                loo_min=min(loo), loo_max=max(loo), first_balanced_four=math.exp(mean(x[:4])))


def compare(data, name, records, keys):
    def index(d):
        return tuple(str(d[k]) for k in keys)
    old = rows(data,name)
    rebuilt = {index(d): d for d in records}
    require(len(old)==len(rebuilt)==len(set(map(index,old))), name + " rows")
    gaps = []
    for d in old:
        require(d["eligible"]=="1",name)
        for k,v in d.items():
            if k not in keys and k != "eligible":
                gaps.append(abs(float(rebuilt[index(d)][k])-float(v)))
    require(max(gaps)<1e-10, name + " mismatch")
    print(name, len(old), "rows,", len(gaps), "values, max abs diff", max(gaps))


def analyse(data, out):
    z = verify_slots(data)
    tables, paired, comparisons, diagnostics = [], [], [], []
    ordered = [z[t,s,a] for t in TRACKS for s in SEEDS for a in ARMS]
    cross = {}
    for t in TRACKS:
        blocks = [{a: z[t,s,a] for a in ARMS} for s in SEEDS]
        for a in ARMS:
            m = {f"mean_{k}": mean(float(b[a][k]) for b in blocks) for k in METRICS}
            tables.append(dict(track=t,arm=a,n=6,sd_relative_l2=stdev(float(b[a]["relative_l2"]) for b in blocks),**m))
        parts = [{k: partition(b,k) for k in COMPS} for b in blocks]
        for metric in METRICS:
            vals = [effects(b,metric) for b in blocks]
            if metric=="relative_l2":
                cross[t]=vals
                paired.extend(dict(track=t,seed=s,**v) for s,v in zip(SEEDS,vals))
            for name in vals[0]:
                xs = [v[name] for v in vals]
                r = summary(xs)
                diagnostics.append(dict(track=t,metric=metric,contrast=name,ratio=r["geometric_ratio"],
                                        negative_count=r["negative_count"]))
                if metric=="relative_l2":
                    contrib = {k.split("_")[0]+"_log":mean(p[k][name] for p in parts) for k in COMPS}
                    require(max(abs(sum(p[k][name] for k in COMPS)-x) for p,x in zip(parts,xs))<1e-12,
                            "decomposition")
                    comparisons.append(dict(track=t,contrast=name,**r,**contrib))
        for s,b in zip(SEEDS,blocks):
            gap = max(float(b[a]["linf"]) for a in ("11","10"))/min(float(b[a]["linf"]) for a in ("00","01"))
            for a in ARMS:
                z[t,s,a]["block_peak_separation_ratio"] = gap
        print(t, "max block peak separation ratio", max(z[t,s,"00"]["block_peak_separation_ratio"] for s in SEEDS))
    compare(data, "arms.csv", tables, ("track","arm"))
    compare(data, "summary.csv", comparisons, ("track","contrast"))
    compare(data, "effects.csv", paired, ("track","seed"))
    changes = [dict(contrast=k,**summary([v[k]-w[k] for v,w in zip(cross["time"],cross["steps"])]))
               for k in cross["time"][0]]
    out.mkdir(exist_ok=True, parents=True)
    for table, name in ((ordered,"trials_48"), (paired,"effects_12"), (tables,"arms_8"),
                        (comparisons,"contrasts_16"), (changes,"time_vs_steps"), (diagnostics,"diagnostics")):
        write(out,name+".csv",table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=HERE/(RUN+".tar.gz"))
    p.add_argument("--out", type=Path, default=HERE/"tables")
    args = p.parse_args()
    analyse(unpack(args.archive),args.out)
