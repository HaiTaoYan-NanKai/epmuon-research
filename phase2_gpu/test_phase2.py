"""Quick local preflight. Run the same checks on the target GPU before training."""
import argparse
import math
from types import SimpleNamespace

import torch
from bench_pinn_gpu import field, exact
from optimizers import (METHODS, CosseratMuon, MoriZwanzigMuon, build_optimizer,
                        cayley2, decompose, frame, polar_ns5, skew, soft_clip)
from race import device_for


@torch.no_grad()
def check(device, bf16):
    torch.manual_seed(83)
    def rand(*shape):
        return torch.randn(*shape, device=device)
    for name in METHODS:
        ps = [torch.nn.Parameter(rand(*shape)) for shape in [(64, 64), (256, 128), (128, 256)]]
        opt = build_optimizer(name, ps, lr=.01, bf16=bf16, rank=4, refresh_period=2)
        for _ in range(3):
            for p in ps:
                p.grad = rand(*p.shape)
            old = [p.clone() for p in ps]
            opt.step()
            for p, last in zip(ps, old):
                assert torch.isfinite(p).all() and not torch.equal(p, last), name
                if name == "CosseratMuon":
                    st = opt.state[p]
                    assert 0 <= st["rho"] <= 1 and 0 <= st["turn"] <= .3
                    assert ((last - p) * st["M"]).sum() > 0
                    assert (st["Omega"] + st["Omega"].T).abs().max() < 1e-6

    x = rand(256, 128)
    q = frame(polar_ns5(x, bf16))
    z = rand(*x.shape)
    s, v, h = decompose(q, z)
    assert (q @ s + q @ v + h - z).norm() / z.norm() < 2e-5
    assert (q.T @ h).norm() / z.norm() < 2e-5
    assert (s * v).sum().abs() < 2e-5 * s.norm() * v.norm()
    w = skew(rand(128, 128))
    w = .294 * w / w.norm()
    approx = cayley2(q, w)
    assert (approx - q - .5 * (approx + q) @ w).norm() <= .294**3 * q.norm() / 4
    assert polar_ns5(torch.zeros_like(x), bf16).count_nonzero() == 0
    # Distinct singular values must not be rescaled by a single scalar.
    d = torch.diag(torch.linspace(.01, 2., 64, device=device))
    assert (soft_clip(d, .125, bf16).diagonal() / d.diagonal()).std() > .02
    p = torch.nn.Parameter(torch.zeros_like(x))
    opt = CosseratMuon([p], bf16=bf16)
    for _ in range(6):
        p.grad = x
        opt.step()
        assert opt.state[p]["turn"] < 2e-5, "spurious extrapolation at rest"
    # A rotating right frame should activate the predictor.
    p = torch.nn.Parameter(torch.zeros(64, 64, device=device))
    opt = CosseratMuon([p], beta=0., bf16=bf16)
    for i in range(5):
        c, r = math.cos(.1*i), math.sin(.1*i)
        p.grad = torch.block_diag(*([x.new_tensor([[c, -r], [r, c]])] * 32))
        opt.step()
    assert opt.state[p]["rho"] > .9 and opt.state[p]["turn"] > .05
    # Explicit two-branch relaxation must match the compact low-rank expression.
    p = torch.nn.Parameter(torch.zeros_like(x.T))
    opt = MoriZwanzigMuon([p], rank=4, refresh_period=2, bf16=bf16)
    m = torch.zeros_like(p)
    for _ in range(3):
        p.grad = rand(*p.shape)
        opt.step()
        u = opt.state[p]["U"]
        assert u.shape == (128, 4)
        macro_m, macro_g = u @ (u.T @ m), u @ (u.T @ p.grad)
        m = .7 * macro_m + .3 * macro_g + .98 * (m - macro_m) + .02 * (p.grad - macro_g)
        torch.testing.assert_close(opt.state[p]["M"], m, atol=3e-6, rtol=2e-5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = device_for(SimpleNamespace(device=args.device, dtype="bf16"))
    for bf16 in [False, True]:
        check(device, bf16)
    k2 = (6.5 * math.pi)**2
    x = torch.rand(256, 2, device=device)
    _, rhs = exact(x, 8, k2)
    _, residual = field(lambda t: exact(t, 8, k2)[0], x, k2, rhs)
    assert residual.norm() / rhs.norm() < 2e-5
    print("PASS | FP32 + BF16 | 8 methods | geometry, motion, modal EMA, PDE |", device)


if __name__ == "__main__":
    main()
