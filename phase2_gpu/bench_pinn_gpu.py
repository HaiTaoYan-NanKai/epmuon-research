"""Time-harmonic antiplane shear on a unit square, with manufactured forcing."""
import argparse
import math

import torch
from torch import nn
from optimizers import build_optimizer, options
from race import add_race_args, race, train_for

METRIC = "relative_l2"
MUON_LRS = [.0005, .002, .008]
ADAM_LRS = [.0001, .0004, .0016]


class SineMLP(nn.Module):
    def __init__(self, layers, width, wave):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(layers):
            layer = nn.Linear(2 if i == 0 else width, 1 if i == layers - 1 else width)
            # Same broadband initialization in every arm. No analytic features.
            radius = math.pi * wave if i == 0 else math.sqrt(6. / width)
            nn.init.uniform_(layer.weight, -radius, radius)
            nn.init.zeros_(layer.bias)
            self.layers.append(layer)

    def forward(self, x):
        z = x - .5
        for layer in self.layers:
            z = layer(z).sin() if layer is not self.layers[-1] else layer(z)
        return z.float()


def mode(x, j):
    return (math.pi * j * x).sin().prod(1, keepdim=True)


def exact(x, wave, k2):
    lo, hi = mode(x, 1), .5 * mode(x, wave)
    f = (2 * math.pi**2 - k2) * lo + (2 * (math.pi * wave)**2 - k2) * hi
    return lo + hi, f


def field(model, x, k2, f):
    x = x.detach().requires_grad_(True)
    u = model(x)
    du = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    lap = sum(torch.autograd.grad(du[:, j].sum(), x, create_graph=True)[0][:, j:j+1]
              for j in (0, 1))
    return u, -lap - k2 * u - f


def boundary(n, generator, device):
    edge = torch.rand(n, 2, generator=generator, device=device)
    i = torch.arange(n, device=device)
    edge[i, (i // 2) % 2] = (i % 2).float()
    return edge


def run(method, seed, lr, seconds, args, device, pilot, warmup_steps=0):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = SineMLP(args.layers, args.width, args.wave).to(device)
    matrices = [p for p in model.parameters() if p.ndim == 2]
    biases = [p for p in model.parameters() if p.ndim == 1]
    opt = build_optimizer(method, matrices, lr, bf16=args.dtype == "bf16", soft_d=.01, **options(args))
    aux = torch.optim.AdamW(biases, lr=args.aux_lr, weight_decay=0.)
    rng = torch.Generator(device=device).manual_seed(seed + 17)
    k2 = (args.k_pi * math.pi)**2
    total = torch.zeros((), device=device)
    last = torch.zeros_like(total)

    def update(step, second):
        pts = torch.rand(args.interior, 2, device=device, generator=rng)
        side = boundary(args.boundary, rng, device)
        _, f = exact(pts, args.wave, k2)
        model.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.dtype == "bf16"):
            _, r = field(model, pts, k2, f)
            loss = (r / k2).square().mean() + args.bc_weight * model(side).square().mean()
        loss.backward()
        opt.step()
        aux.step()
        last.copy_(loss.detach())
        total.add_(last)
        return last

    if warmup_steps > 0:
        for i in range(warmup_steps):
            update(i, False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return None

    steps, wall_s, _, _ = train_for(device, seconds, update)
    # Independent 2D midpoint grids. All field and residual checks use FP32.
    size = 65 if pilot else 128
    axis = (torch.arange(size, device=device) + .5) / size
    grid = torch.cartesian_prod(axis, axis)
    truth, f = exact(grid, args.wave, k2)
    outputs, res = [], []
    for x, rhs in zip(grid.split(2048), f.split(2048)):
        u, r = field(model, x, k2, rhs)
        outputs.append(u.detach())
        res.append(r.detach())
    err = torch.cat(outputs) - truth
    hi = mode(grid, args.wave)
    with torch.no_grad():
        edge = torch.cat([torch.stack((axis, torch.full_like(axis, v)), 1)[:, order]
                          for order in ([0, 1], [1, 0]) for v in (0., 1.)])
        metrics = dict(relative_l2=float(err.norm() / truth.norm()),
                       relative_pde=float(torch.cat(res).norm() / f.norm()),
                       high_mode_abs_error=float((err * hi).sum().abs() / hi.square().sum()),
                       boundary_rms=float(model(edge).square().mean().sqrt()),
                       linf=float(err.abs().max()), train_mean=float(total / steps),
                       train_last=float(last))
    return dict(**metrics, steps=steps, wall_s=wall_s,
                peak_mem_gb=torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.,
                finite=int(all(math.isfinite(v) for v in metrics.values())))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_race_args(p, "pinn", 120, 20, "fp32")
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--wave", type=int, default=8)
    p.add_argument("--k-pi", type=float, default=6.5)
    p.add_argument("--bc-weight", type=float, default=2.)
    p.add_argument("--interior", type=int, default=4096)
    p.add_argument("--boundary", type=int, default=512)
    p.add_argument("--aux-lr", type=float, default=3e-4)
    args = p.parse_args(argv)
    if min(args.layers, args.wave) < 2 or min(args.width, args.k_pi, args.interior, args.boundary) <= 0:
        p.error("invalid MLP or PDE dimensions")
    return args


def main():
    args = parse_args()
    race(args, run, METRIC, MUON_LRS, ADAM_LRS)


if __name__ == "__main__":
    main()
