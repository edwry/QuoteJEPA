import pytest
import torch

from quotejepa.sigreg import sigreg

N, D = 4096, 64


def gaussian(seed=0):
    return torch.randn(N, D, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize('name, transform', [
    ('scaled', lambda z: 2 * z),
    ('shifted', lambda z: z + 1),
    ('low rank', lambda z: torch.cat([z[:, :D // 2], torch.zeros(N, D // 2)], 1) * 2 ** 0.5),
    ('collapsed', lambda z: z[:, :1].expand(N, D) / D ** 0.5),
])
def test_isotropic_gaussian_scores_lowest(name, transform):
    z = gaussian()
    assert sigreg(transform(z), step=0) > 5 * sigreg(z, step=0), name


def test_deterministic_and_differentiable():
    z = gaussian()[:512].requires_grad_()
    a = sigreg(z, step=3)
    assert a.item() == sigreg(z, step=3).item()
    a.backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
