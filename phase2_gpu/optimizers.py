"""Phase 2 matrix optimizers. FP32 momentum, one shared quintic NS backend."""
from __future__ import annotations
import torch
from torch.optim import Optimizer

PROPOSALS = ("CosseratMuon", "MoriZwanzigMuon")
BASELINES = ("Muon_NS5", "Nesterov_Muon_NS5", "dual+_NS5",
             "SoftMusec_NS5", "CautiousMuon_NS5", "AdamW")
METHODS = PROPOSALS + BASELINES


def _ns(x, steps, bf16):
    """Preserve orientation. All Gram products use the shorter side."""
    wide = x if x.size(0) <= x.size(1) else x.T
    z = wide.float()
    z = z / (torch.linalg.vector_norm(z) + 1e-7)
    if bf16:
        z = z.bfloat16()
    for _ in range(steps):
        a = z @ z.T
        b = torch.addmm(a, a, a, beta=-4.7750, alpha=2.0315)
        z = torch.addmm(z, b, z, beta=3.4445)
    return (z if x.size(0) <= x.size(1) else z.T).float()


def polar_ns5(x, bf16=False):
    return _ns(x, 5, bf16)


def skew(a):
    return (a - a.T) * 0.5


def frame(q):
    """Frame for observation only. NS5 itself is not an isometry.

    Two cubic polishing steps reduce QR gauge bias, then thin QR with
    nonnegative diagonal supplies orthonormal columns, also at deficient rank.
    """
    z = q
    for _ in range(2):
        z = torch.addmm(z, z, z.T @ z, beta=1.5, alpha=-0.5)
    u, r = torch.linalg.qr(z, mode="reduced")
    return u * torch.where(r.diagonal() < 0, -1., 1.)


def decompose(q, m):
    """Implicit normal Q S and vertical Q V, explicit horizontal H."""
    a = q.T @ m
    return (a + a.T) * 0.5, skew(a), m - q @ a


def cayley2(q, w):
    """Two fixed-point iterates Y <- Q + (Q+Y) W/2 starting from Q."""
    d = q @ w
    return q + d + 0.5 * (d @ w)


def _spin(m, st, group, chord):
    tall = m.size(0) >= m.size(1)
    x = m if tall else m.T
    q = polar_ns5(x, group["bf16"])
    current = frame(q)
    if "Q_prev" not in st:
        st["Q_prev"] = current
        st["Omega"] = x.new_zeros((x.size(1), x.size(1)))
        st["rho"] = x.new_zeros(())
        st["turn"] = x.new_zeros(())
        return q if tall else q.T
    prev, omega = st["Q_prev"], st["Omega"]
    _, v, h = decompose(prev, x)
    # The spin uses three iterations of the same polynomial, in FP32.
    vh = skew(_ns(v, 3, False))
    rho = ((vh * omega).sum() / (vh.norm() * omega.norm() + 1e-8)).clamp(0., 1.)
    omega.lerp_(vh, 1 - group["beta_omega"])
    st["Q_prev"], st["rho"] = current, rho
    # For ||W||_2 <= .98 gamma <= .294 the quadratic Cayley approximation
    # has eigenangles atan(z / (1-z^2/2)) <= gamma. Start at CURRENT NS5.
    # A QR-retracted NS5 frame has a small static skew bias. Bound the
    # extrapolated angle by the observed unit-momentum chord (<= arc).
    # This also makes any pure change of magnitude produce zero advance.
    scale = .98 * chord.clamp_max(group["gamma_max"]) * rho
    st["turn"] = scale
    w = omega * (scale / (omega.norm() + 1e-7))
    out = cayley2(q, w)
    k = min(group["tilt_rank"], x.size(1))
    if k:
        # Project the horizontal tilt onto k fixed right directions. The
        # left action (Y Z^T - Z Y^T) Q never materializes a long-side Gram.
        if "sketch" not in st:
            v0 = _sketch(x, x.size(1), k, 1729)
            st["sketch"] = torch.linalg.qr(v0, mode="reduced").Q
        z, y = prev @ st["sketch"], h @ st["sketch"]
        y = y * (0.1 / (y.norm() + 1e-7))
        out = out + y @ (z.T @ q) - z @ (y.T @ q)
    return out if tall else out.T


def _sketch(x, rows, k, seed):
    rng = torch.Generator(device=x.device).manual_seed(seed)
    return torch.randn(rows, k, generator=rng, device=x.device, dtype=x.dtype)


def _modes(x, rank, step):
    """Fresh randomized start avoids trapping the modes after a subspace switch."""
    m, n = x.shape
    k = min(rank, m, n)
    v = _sketch(x, n, k, 31337 + step)
    u = torch.linalg.qr(x @ v, mode="reduced").Q
    for _ in range(2):
        v = torch.linalg.qr(x.T @ u, mode="reduced").Q
        u = torch.linalg.qr(x @ v, mode="reduced").Q
    return u


def _modal(g, m, st, group):
    # P acts on the original LEFT dimension, including for wide matrices.
    a, b = group["beta_macro"], group["beta_micro"]
    diff = g - m
    if (st["step"] - 1) % group["refresh_period"] == 0:
        # Predict the signal for the refresh only. Do not update m twice.
        st["U"] = _modes(m + (1 - b) * diff, group["rank"], st["step"])
    u = st["U"]
    m.add_(diff, alpha=1 - b).addmm_(u, u.T @ diff, alpha=b - a)
    return polar_ns5(m, group["bf16"])


def soft_clip(m, d, bf16=False):
    """D times the left block of NS5([M, D I]) approximates soft clipping.

    Exact target D (MM^T + D^2 I)^(-1/2) M, applied on the smaller side.
    """
    x = m if m.size(0) <= m.size(1) else m.T
    eye = torch.eye(x.size(0), device=x.device, dtype=x.dtype)
    z = polar_ns5(torch.cat((x, d * eye), dim=1), bf16)[:, :x.size(1)]
    return d * (z if m.size(0) <= m.size(1) else z.T)


class MatrixNS5(Optimizer):
    """Use matrix parameters only. The benchmarks assign other tensors to AdamW."""
    def __init__(self, params, method, lr=0.02, weight_decay=0., bf16=False,
                 beta=0.9, beta_omega=0.9, gamma_max=0.3, tilt_rank=0,
                 beta_macro=0.7, beta_micro=0.98, rank=8, refresh_period=30,
                 beta_slow=0.999, mix=5., soft_d=0.125):
        if method not in METHODS[:-1]:
            raise ValueError(method)
        if not all(0 <= b < 1 for b in (beta, beta_omega, beta_macro, beta_micro, beta_slow)):
            raise ValueError("betas must lie in [0, 1)")
        if not 0 <= gamma_max <= 0.3 or tilt_rank < 0 or rank < 1 or refresh_period < 1:
            raise ValueError("invalid angle, rank or refresh period")
        if not (lr > 0 and weight_decay >= 0 and soft_d > 0):
            raise ValueError("invalid lr, weight_decay or clipping threshold")
        super().__init__(params, dict(method=method, lr=lr, weight_decay=weight_decay,
            bf16=bf16, beta=beta, beta_omega=beta_omega, gamma_max=gamma_max,
            tilt_rank=tilt_rank, beta_macro=beta_macro, beta_micro=beta_micro,
            rank=rank, refresh_period=refresh_period, beta_slow=beta_slow,
            mix=mix, soft_d=soft_d))
        if any(p.ndim != 2 for group in self.param_groups for p in group["params"]):
            raise ValueError("pass only matrices, use an auxiliary AdamW for vectors")

    @staticmethod
    def _direction(g, st, group):
        name, beta, bf16 = group["method"], group["beta"], group["bf16"]
        if "M" not in st:
            st.update(M=torch.zeros_like(g), step=0)
        st["step"] += 1
        m = st["M"]
        if name == "MoriZwanzigMuon":
            return _modal(g, m, st, group)
        if name == "SoftMusec_NS5":
            d = group["soft_d"]
            raw = g if st["step"] == 1 else torch.lerp(m, g, 1 - beta)
            m.copy_(soft_clip(raw, d, bf16))
            # Constant LR parameterization eta = lr / D. No stepwise rescaling.
            return m / d
        if name == "CosseratMuon":
            before = m / m.norm().clamp_min(1e-20)
            m.lerp_(g, 1 - beta)
            chord = (m / m.norm().clamp_min(1e-20) - before).norm()
            return _spin(m, st, group, chord)
        m.lerp_(g, 1 - beta)
        if name == "Nesterov_Muon_NS5":
            return polar_ns5(torch.lerp(m, g, 1 - beta), bf16)
        if name == "dual+_NS5":
            if "slow" not in st:
                st["slow"] = torch.zeros_like(g)
            slow = st["slow"].lerp_(g, 1 - group["beta_slow"])
            return polar_ns5(m + group["mix"] * slow, bf16)
        q = polar_ns5(m, bf16)
        if name == "CautiousMuon_NS5":
            mask = (q * g > 0).float()
            return q * mask / mask.mean().clamp_min(1e-3)
        return q

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                direction = self._direction(p.grad.detach().float(), self.state[p], group)
                if group["weight_decay"]:
                    p.mul_(1. - group["lr"] * group["weight_decay"])
                p.add_(direction.to(p.dtype), alpha=-group["lr"])
        return loss


class CosseratMuon(MatrixNS5):
    def __init__(self, params, lr=0.02, **kwargs):
        super().__init__(params, "CosseratMuon", lr=lr, **kwargs)


class MoriZwanzigMuon(MatrixNS5):
    def __init__(self, params, lr=0.02, **kwargs):
        super().__init__(params, "MoriZwanzigMuon", lr=lr, **kwargs)


def build_optimizer(name, params, lr, weight_decay=0., backend="ns5", bf16=False, **kwargs):
    if backend.lower() != "ns5":
        raise ValueError("only the common NS5 backend is available")
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name in PROPOSALS:
        cls = CosseratMuon if name == PROPOSALS[0] else MoriZwanzigMuon
        return cls(params, lr=lr, weight_decay=weight_decay, bf16=bf16, **kwargs)
    return MatrixNS5(params, name, lr, weight_decay, bf16, **kwargs)


def add_options(parser):
    parser.add_argument("--rank", choices=(4, 8), type=int, default=8)
    parser.add_argument("--refresh-period", type=int, default=30)
    parser.add_argument("--beta-macro", type=float, default=.7)
    parser.add_argument("--beta-micro", type=float, default=.98)
    parser.add_argument("--tilt-rank", type=int, default=0)
    parser.add_argument("--gamma-max", type=float, default=.3)
    parser.add_argument("--beta-omega", type=float, default=.9)


def options(args):
    return {k: getattr(args, k) for k in ("rank", "refresh_period", "beta_macro",
            "beta_micro", "tilt_rank", "gamma_max", "beta_omega")}
