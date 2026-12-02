import numpy as np
import pytest
import torch

from quotejepa.masking import HIDDEN_FRAC, permute_patches, sample_mask
from quotejepa.model import QuoteJEPA

PATCH, CTX, HOR = 5, 120, 60
N_CTX, N_TOT = CTX // PATCH, (CTX + HOR) // PATCH


@pytest.fixture
def model():
    torch.manual_seed(0)
    return QuoteJEPA(patch=PATCH, span=CTX + HOR, d=32, depth=3, heads=4,
                     pd=16, pdepth=2, pheads=2).eval()


def batch():
    torch.manual_seed(1)
    return torch.randn(2, CTX + HOR, 12), torch.tensor([0, 9000])


def test_masks_have_fixed_shapes():
    rng = np.random.default_rng(0)
    modes = set()
    for _ in range(200):
        m = sample_mask(N_CTX, N_TOT, PATCH, rng)
        modes.add(m.mode)
        if m.mode == 'suffix':  # 15, 30 or 60 s: longer suffixes don't fit a 60 s horizon
            assert m.perm is None and m.n_vis == N_CTX and m.n_hid in (3, 6, 12)
        else:
            assert sorted(m.perm) == list(range(N_TOT))
            assert m.n_hid == int(HIDDEN_FRAC * N_TOT) and m.n_vis + m.n_hid == N_TOT
    assert modes == {'suffix', 'interior'}


def test_masking_by_permutation_is_exact(model):
    """Reordering patches and passing true positions must not change the encoder output."""
    x, sec0 = batch()
    perm = np.random.default_rng(0).permutation(N_TOT)
    pos = torch.from_numpy(perm)
    with torch.no_grad():
        ref, _ = model.encode(model.tokens(x, sec0))
        out, _ = model.encode(model.tokens(permute_patches(x, perm, PATCH), sec0, pos), pos)
    torch.testing.assert_close(out, ref[:, perm], rtol=1e-4, atol=1e-5)


def test_forward_shapes(model):
    x, sec0 = batch()
    pred, target, mids = model(x, sec0, n_vis=N_CTX, n_hid=6, taps=(0, 2))
    assert pred.shape == (2, 6, 32) and target.shape == (2, N_TOT, 32)
    assert [m.shape for m in mids] == [(2, N_TOT, 32)] * 2
    assert model.embed_context(x[:, :CTX], sec0).shape == (2, N_CTX, 32)
