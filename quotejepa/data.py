"""Window sampling from the bar cache."""
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset

TRAIN_END = '2025-09-30'  # last pretraining day; later days are held out for evaluation
CLIP = 10.0               # normalized inputs are clipped to +-10 sd


def load_symbol(cache: str, symbol: str):
    """Load a symbol's cached bars as ``(arrays, meta, mu, sd)``.

    ``arrays`` maps day -> float32 ``(23400, C)`` bars, ``meta`` maps day ->
    active seconds, and ``mu, sd`` are the training-period channel statistics.
    """
    root = os.path.join(cache, 'bars', symbol)
    with open(os.path.join(root, 'meta.json')) as f:
        meta = json.load(f)
    stats = np.load(os.path.join(root, 'stats.npz'))
    arrays = {d: np.load(os.path.join(root, f'{d}.npy')) for d in sorted(meta)}
    return arrays, meta, stats['mu'], stats['sd']


def normalize(x: np.ndarray, mu: np.ndarray, sd: np.ndarray, clip: float = CLIP) -> np.ndarray:
    """Standardize bars with fixed statistics and clip outliers."""
    x = (x - mu) / sd
    np.clip(x, -clip, clip, out=x)
    return x


class Windows(Dataset):
    """Random ``ctx + horizon``-second windows of normalized bars from one symbol.

    Items are ``(x, sec0)``: float32 bars ``(ctx + horizon, C)`` and the window's
    start in seconds since the open. Each day yields ``per_day`` windows per
    epoch, at uniformly random offsets.
    """

    def __init__(self, cache, symbol, day_from=None, day_to=None,
                 ctx=1800, horizon=300, per_day=64, clip=CLIP):
        arrays, meta, self.mu, self.sd = load_symbol(cache, symbol)
        self.span = ctx + horizon
        self.per_day = per_day
        self.clip = clip
        self.items = [(arrays[d], meta[d]) for d in sorted(meta)
                      if (day_from is None or d >= day_from)
                      and (day_to is None or d <= day_to)
                      and meta[d] >= self.span + 60]  # skip days with too little data
        if not self.items:
            raise ValueError(f'no usable days for {symbol} in [{day_from}, {day_to}]')

    def __len__(self):
        return len(self.items) * self.per_day

    def __getitem__(self, i):
        bars, active = self.items[i % len(self.items)]
        t0 = np.random.randint(0, active - self.span + 1)  # global RNG, seeded by train.py
        x = normalize(bars[t0:t0 + self.span], self.mu, self.sd, self.clip)
        return torch.from_numpy(x), t0
