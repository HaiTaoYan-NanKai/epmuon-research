"""Step 21. Same PINN and optimizers as Round 16, changing only the weight routing."""
import math
import time

import torch

from bench_pinn_gpu import SineMLP, boundary, exact, field, mode
from optimizers import MatrixNS5
from race import train_for

MUON = "Muon_NS5"
MORI = "MoriZwanzigMuon"


def methods(arm):
    """First bit: six inner weights. Second bit: both endpoint weights."""
    if arm not in ("00", "10", "01", "11"):
        raise ValueError(arm)
    inner, edge = [MORI if bit == "1" else MUON for bit in arm]
    return [edge] + [inner] * 6 + [edge]


def make_optimizers(model, arm, hp):
    if len(model.layers) != 8:
        raise ValueError("Expected eight linear layers")
    # Every arm has eight ordered groups and the same number of step() calls.
    groups = [dict(params=[layer.weight], method=method)
              for layer, method in zip(model.layers, methods(arm))]
    opt = MatrixNS5(groups, method=MUON, lr=hp["lr"], beta=hp["beta"],
                    beta_macro=hp["beta_macro"], beta_micro=hp["beta_micro"],
                    rank=hp["rank"], refresh_period=hp["refresh_period"], bf16=False)
    aux = torch.optim.AdamW([layer.bias for layer in model.layers],
                            lr=hp["aux_lr"], weight_decay=0.)
    return opt, aux


def measure(model, hp, device):
    """Same midpoint grid as confirmation. Extra modal diagnostics are out of budget."""
    size = hp["grid"]
    axis = (torch.arange(size, device=device) + .5) / size
    grid = torch.cartesian_prod(axis, axis)
    k2 = (hp["k_pi"] * math.pi) ** 2
    truth, f = exact(grid, hp["wave"], k2)
    outputs, res = [], []
    for x, rhs in zip(grid.split(2048), f.split(2048)):
        u, r = field(model, x, k2, rhs)
        outputs.append(u.detach())
        res.append(r.detach())
    err = torch.cat(outputs) - truth
    lo, hi = mode(grid, 1), mode(grid, hp["wave"])
    with torch.no_grad():
        edge = torch.cat([torch.stack((axis, torch.full_like(axis, v)), 1)[:, order]
                          for order in ([0, 1], [1, 0]) for v in (0., 1.)])
        dl = (err * lo).sum() / lo.square().sum()
        dh = (err * hi).sum() / hi.square().sum()
        denom = truth.square().sum()
        return dict(relative_l2=float(err.norm() / truth.norm()),
                    relative_pde=float(torch.cat(res).norm() / f.norm()),
                    linf=float(err.abs().max()), boundary_rms=float(model(edge).square().mean().sqrt()),
                    low_mode_signed_error=float(dl), high_mode_signed_error=float(dh),
                    high_mode_abs_error=float(dh.abs()),
                    low_relative_sq=float((dl * lo).square().sum() / denom),
                    high_relative_sq=float((dh * hi).square().sum() / denom),
                    other_relative_sq=float((err - dl * lo - dh * hi).square().sum() / denom))


def run_arm(hp, seed, arm, track, device, *, warmup=False):
    """Rebuild all state, even between the two budgets of the same arm."""
    if track not in ("steps", "time"):
        raise ValueError(track)
    device = torch.device(device)
    torch.manual_seed(seed)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    model = SineMLP(hp["layers"], hp["width"], hp["wave"]).to(device)
    opt, aux = make_optimizers(model, arm, hp)
    rng = torch.Generator(device=device).manual_seed(seed + 17)
    k2 = (hp["k_pi"] * math.pi) ** 2
    total, last = torch.zeros((), device=device), torch.zeros((), device=device)

    def update(i, second=False):
        pts = torch.rand(hp["interior"], 2, device=device, generator=rng)
        side = boundary(hp["boundary"], rng, device)
        _, f = exact(pts, hp["wave"], k2)
        model.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=False):
            _, r = field(model, pts, k2, f)
            loss = (r / k2).square().mean() + hp["bc_weight"] * model(side).square().mean()
        loss.backward()
        opt.step()
        aux.step()
        last.copy_(loss.detach())
        total.add_(last)

    if warmup:
        for i in range(hp["warmup_steps"]):
            update(i)
        if cuda:
            torch.cuda.synchronize(device)
        return
    if track == "time":
        steps, wall_s, _, _ = train_for(device, hp["seconds"], update)
    else:
        steps = hp["steps"]
        if cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for i in range(steps):
            update(i)
            if cuda:
                torch.cuda.synchronize(device)
        wall_s = time.perf_counter() - start
    memory = torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0.
    metrics = measure(model, hp, device)
    metrics.update(train_mean=float(total / steps), train_last=float(last))
    return dict(steps=steps, wall_s=wall_s, train_peak_gib=memory,
                finite=int(all(math.isfinite(v) for v in metrics.values())), **metrics)
