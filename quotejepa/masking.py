"""Mask sampling for JEPA pretraining.

Each step draws one of two masks, shared by the whole batch:

* ``suffix`` (forecasting): the context is visible and the first 15 s .. 5 min
  of the horizon is hidden.
* ``interior``: 40% of all tokens are hidden in 30-120 s blocks, to be inferred
  from both sides.

Masks are applied by *permuting* tokens so that the visible ones come first.
Gathering scattered indices is very slow on MPS, while slicing a contiguous
prefix is cheap; the model receives the permutation as token positions, so
RoPE and the time-of-day features still see true times. Each mode has a fixed
shape, because MPS compiles one graph per input shape.
"""
from typing import NamedTuple

import numpy as np
import torch

SUFFIX_SECONDS = (15, 30, 60, 120, 300)  # forecast lengths
BLOCK_SECONDS = (30, 120)                # interior block length range
HIDDEN_FRAC = 0.4                        # fraction of tokens hidden in interior mode


class Mask(NamedTuple):
    perm: np.ndarray | None  # token order with visible tokens first; None = identity
    n_vis: int
    n_hid: int
    mode: str


def sample_mask(n_ctx: int, n_tot: int, patch: int, rng: np.random.Generator) -> Mask:
    """Draw a mask for a window of ``n_tot`` tokens whose first ``n_ctx`` are context."""
    if rng.random() < 0.5:
        lengths = [s // patch for s in SUFFIX_SECONDS if s // patch <= n_tot - n_ctx]
        return Mask(None, n_ctx, int(rng.choice(lengths)), 'suffix')
    n_hid = int(HIDDEN_FRAC * n_tot)
    lo, hi = (s // patch for s in BLOCK_SECONDS)
    hid = np.zeros(n_tot, bool)
    while hid.sum() < n_hid:
        length = int(rng.integers(lo, hi + 1))
        start = int(rng.integers(0, n_tot - length + 1))
        hid[start:start + length] = True
    # Blocks overshoot: unhide random extras so the shape is always the same.
    hid[rng.choice(np.flatnonzero(hid), hid.sum() - n_hid, replace=False)] = False
    perm = np.concatenate([np.flatnonzero(~hid), np.flatnonzero(hid)])
    return Mask(perm, n_tot - n_hid, n_hid, 'interior')


def permute_patches(x: torch.Tensor, perm: np.ndarray, patch: int) -> torch.Tensor:
    """Reorder bars ``x`` (B, T, C) patch-wise: token ``i`` of the result is token ``perm[i]``."""
    idx = (perm[:, None] * patch + np.arange(patch)).ravel()
    return x[:, torch.from_numpy(idx)]
