"""Moving full-rank quadratics. Pair data paths across all methods and LRs."""
import argparse
import math
import time
import torch
from optimizers import METHODS, build_optimizer, add_options, options
from race import append, device_for, results_dir

SHAPES = ((64, 64), (256, 128))
TASKS = ("rotate_1", "rotate_4", "rotate_16", "spike", "data_switch", "noise")


def rotating(basis, t, cycles):
    """Left Givens rotations in every coordinate pair, with separate rates."""
    m, n = basis.shape
    a = basis.reshape(1, m // 2, 2, n)
    b = torch.stack((-a[:, :, 1], a[:, :, 0]), dim=2)
    rates = torch.linspace(.75, 1.25, m // 2, device=t.device)
    angle = (2 * math.pi * cycles * t[:, None] * rates)[..., None, None]
    return (angle.cos() * a + angle.sin() * b).reshape(len(t), m, n)


def trajectory(task, shape, steps, seed, device):
    m, n = shape
    gen = torch.Generator(device=device).manual_seed(seed)
    def normal(*dims):
        return torch.randn(*dims, device=device, generator=gen)
    def basis(rows):
        return torch.linalg.qr(normal(rows, n), mode="reduced").Q
    w0 = normal(m, n) * (.2 / math.sqrt(m * n))
    lam = torch.arange(1, n+1, device=device, dtype=torch.float32).pow(-1.2)
    t = torch.arange(steps, device=device).float() / steps
    freq = int(task.split("_")[-1]) if task.startswith("rotate_") else 4
    left = rotating(basis(m), t, freq)
    right = rotating(basis(n), t, -1.17 * freq)
    if task == "data_switch":
        j = steps // 2
        left[j:] = rotating(basis(m), t[j:], freq)
        right[j:] = rotating(basis(n), t[j:], -1.17 * freq)
    target = torch.bmm(left * lam, right.transpose(1, 2))
    perturb = None
    if task == "spike":
        perturb = torch.zeros_like(target)
        shocks = perturb[50::100]
        shocks.copy_(2 * normal(len(shocks), m, 1) * normal(len(shocks), 1, n)
                     / math.sqrt(m * n))
    if task == "noise":
        # Independent white and stationary AR(1) processes, equal marginal variance.
        ar = normal(steps, m, n)
        for i in range(1, steps):
            ar[i].mul_(.6).add_(ar[i-1], alpha=.8)
        perturb = (ar + normal(steps, m, n)) * (.05 / math.sqrt(2 * m * n))
    return w0, lam, left, target, perturb


@torch.no_grad()
def run(path, name, lr, args):
    w0, lam, left, target, perturb = path
    w = torch.nn.Parameter(w0.clone())
    opt = build_optimizer(name, [w], lr, bf16=args.dtype == "bf16", **options(args))
    logs = w.new_empty(args.steps, 7)
    tail = lam[-1]
    weights = (lam - tail)[:, None]
    cuda = w.is_cuda
    if cuda:
        torch.cuda.synchronize(w.device)
        torch.cuda.reset_peak_memory_stats(w.device)
    start = time.perf_counter()
    for i in range(args.steps):
        d, l = w - target[i], left[i]
        # H = lambda_min I + L diag(lambda-lambda_min) L^T. Exact gradient.
        clean = tail * d + l @ (weights * (l.T @ d))
        grad = clean if perturb is None else clean + perturb[i]
        w.grad = grad
        old = w.detach().clone()
        opt.step()
        direction = old - w
        st = opt.state[w]
        moment = st["exp_avg"] if name == "AdamW" else st["M"]
        logs[i, 0] = .5 * (d * clean).sum()
        logs[i, 1] = direction.square().mean()
        logs[i, 2] = (direction * grad).sum()
        logs[i, 3] = (direction * moment).sum()
        logs[i, 4] = st.get("rho", 0.)
        logs[i, 5] = (direction * clean).sum()
        logs[i, 6] = st.get("turn", 0.)
    if cuda:
        torch.cuda.synchronize(w.device)
    wall = time.perf_counter() - start
    logs = logs.cpu()
    cut = args.steps // 4
    region = logs[cut:]
    return dict(lr=lr, steps=args.steps, transient_loss=logs[:cut, 0].mean().item(),
                steady_loss=region[:, 0].mean().item(), final_pre_loss=logs[-1, 0].item(),
                post_midpoint_loss=logs[args.steps//2:, 0].mean().item(),
                update_rms=region[:, 1].mean().sqrt().item(),
                grad_dot=region[:, 2].mean().item(), momentum_dot=region[:, 3].mean().item(),
                grad_nonpositive=(region[:, 2] <= 0).float().mean().item(),
                momentum_nonpositive=(region[:, 3] <= 0).float().mean().item(),
                clean_nonpositive=(region[:, 5] <= 0).float().mean().item(),
                rho_mean=region[:, 4].mean().item() if name == "CosseratMuon" else "",
                turn_bound_mean=region[:, 6].mean().item() if name == "CosseratMuon" else "",
                wall_s=wall, peak_mem_gb=torch.cuda.max_memory_allocated(w.device) / 2**30 if cuda else 0.,
                finite=int(torch.isfinite(logs).all() and torch.isfinite(w).all()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_options(p)
    p.add_argument("--out", default="results/highdim")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--pilot-seed", type=int, default=901)
    p.add_argument("--seeds", type=int, nargs="+", default=[1200, 1201, 1202])
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    p.add_argument("--muon-lrs", type=float, nargs="+", default=[.0005, .002, .008, .032])
    p.add_argument("--adam-lrs", type=float, nargs="+", default=[.00005, .0002, .0008, .0032])
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    if (args.steps < 4 or args.pilot_seed in args.seeds or len(set(args.seeds)) != len(args.seeds)
            or len(args.muon_lrs) != len(args.adam_lrs) or min(args.muon_lrs + args.adam_lrs) <= 0):
        p.error("use distinct seeds, at least four steps and equal positive LR grid sizes")
    device = device_for(args)
    out = results_dir(args, device)
    start = time.perf_counter()
    for m, n in SHAPES:
        for task in args.tasks:
            base = dict(task=task, shape=f"{m}x{n}", dtype=args.dtype)
            pilot = trajectory(task, (m, n), args.steps, args.pilot_seed, device)
            chosen = {}
            for name in args.methods:
                scores = []
                grid = args.adam_lrs if name == "AdamW" else args.muon_lrs
                for lr in grid:
                    row = run(pilot, name, lr, args)
                    append(out / "pilot.csv", dict(**base, method=name, seed=args.pilot_seed, **row))
                    if row["finite"] and math.isfinite(row["steady_loss"]):
                        scores.append((row["steady_loss"], lr))
                if not scores:
                    raise RuntimeError(f"no finite pilot for {base}, {name}")
                chosen[name] = min(scores)[1]
                append(out / "selected_lrs.csv", dict(**base, method=name, lr=chosen[name]))
                print(f"{task} {m}x{n} {name} pilot lr={chosen[name]:g}", flush=True)
            del pilot
            for seed in args.seeds:
                path = trajectory(task, (m, n), args.steps, seed, device)
                for name in args.methods:
                    row = run(path, name, chosen[name], args)
                    append(out / "highdim_results.csv", dict(**base, method=name, seed=seed, **row))
                del path
                print(f"{task} {m}x{n} seed={seed} elapsed={time.perf_counter()-start:.1f}s", flush=True)
    print("Done", out, flush=True)


if __name__ == "__main__":
    main()
