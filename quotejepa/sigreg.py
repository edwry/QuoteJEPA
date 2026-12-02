"""SIGReg: Sketched Isotropic Gaussian Regularization (LeJEPA, arXiv:2511.08544).

LeJEPA shows that an isotropic Gaussian is the embedding distribution that
minimizes downstream prediction risk, and enforces it directly instead of
relying on EMA teachers, stop-gradients or other anti-collapse heuristics.
Embeddings are projected onto random unit directions (re-drawn every step)
and each 1D projection is pushed towards N(0, 1) with the Epps-Pulley test
statistic, which compares its empirical characteristic function to the
Gaussian one:

    EP = n * integral |phi_emp(t) - exp(-t^2 / 2)|^2 * exp(-t^2 / 2) dt

evaluated with the trapezoid rule on 17 knots over [-5, 5]. The complex
exponential is written out as cos / sin because MPS has no complex dtype.
"""
import torch


def sigreg(z: torch.Tensor, step: int, slices: int = 256, knots: int = 17,
           tmax: float = 5.0, max_samples: int = 4096) -> torch.Tensor:
    """Epps-Pulley statistic of embeddings ``z`` (N, D), averaged over ``slices`` directions.

    Directions are seeded by ``step``, so they are reproducible. Rows are
    subsampled to ``max_samples`` to bound the cost.
    """
    n = z.size(0)
    if n > max_samples:
        z = z[torch.randperm(n, device=z.device)[:max_samples]]
        n = max_samples
    g = torch.Generator().manual_seed(int(step))
    dirs = torch.randn(z.size(1), slices, generator=g)
    dirs = (dirs / dirs.norm(dim=0, keepdim=True)).to(z.device)
    proj = z @ dirs                                     # (N, M)

    t = torch.linspace(-tmax, tmax, knots, device=z.device)
    gauss = torch.exp(-0.5 * t * t)                     # N(0, 1) char. function, also the weight
    ang = proj.unsqueeze(2) * t                         # (N, M, K)
    err = (ang.cos().mean(0) - gauss).square() + ang.sin().mean(0).square()
    err = err * gauss                                   # (M, K)
    dt = 2.0 * tmax / (knots - 1)
    stat = (err.sum(1) - 0.5 * (err[:, 0] + err[:, -1])) * dt * n  # trapezoid rule, per slice
    return stat.mean()
