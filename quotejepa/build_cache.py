"""Build the 1-second bar cache from raw quotes.

    quotes/{day}/{SYMBOL}.parquet  ->  cache/bars/{SYMBOL}/{day}.npy   (23400, 12) float32 bars
                                       cache/bars/{SYMBOL}/meta.json   {day: active seconds}
                                       cache/bars/{SYMBOL}/stats.npz   channel mean / std

Normalization statistics use training-period days only, so nothing from the
held-out period leaks into the model's inputs. Days already cached are reused.

    python -m quotejepa.build_cache --symbols AAPL NVDA
"""
import argparse
import json
import os
import time

import numpy as np

from .bars import CHANNELS, ZERO_MEAN, day_bars
from .data import TRAIN_END

N_UPD = CHANNELS.index('n_upd')


def build_symbol(sym: str, days: list[str], quotes: str, out: str) -> dict[str, int]:
    """Convert each day's quotes to bars, reusing cached days. Returns {day: active seconds}."""
    os.makedirs(out, exist_ok=True)
    meta, t0 = {}, time.time()
    for i, day in enumerate(days, 1):
        src = os.path.join(quotes, day, f'{sym}.parquet')
        if not os.path.exists(src):
            continue
        dst = os.path.join(out, f'{day}.npy')
        if os.path.exists(dst):  # cached: recover active seconds from the update counts
            bars = np.load(dst, mmap_mode='r')
            active = int(np.flatnonzero(bars[:, N_UPD] > 0)[-1]) + 1
        else:
            try:
                bars, active = day_bars(src, day)
            except Exception as e:  # one corrupt file shouldn't stop a long build
                print(f'{sym} {day}: FAILED {e}', flush=True)
                continue
            if bars is None:
                print(f'{sym} {day}: too few quotes, skipped', flush=True)
                continue
            np.save(dst, bars)
        meta[day] = active
        if i % 25 == 0:
            print(f'{sym}: {i}/{len(days)} days, {time.time() - t0:.0f}s', flush=True)
    return meta


def norm_stats(out: str, meta: dict[str, int], stats_end: str) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std over the active seconds of days up to ``stats_end``."""
    s1 = np.zeros(len(CHANNELS))
    s2 = np.zeros(len(CHANNELS))
    n = 0
    for day, active in meta.items():
        if day > stats_end:
            continue
        x = np.load(os.path.join(out, f'{day}.npy'))[:active].astype(np.float64)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        n += len(x)
    mu = s1 / max(n, 1)
    sd = np.sqrt(np.maximum(s2 / max(n, 1) - mu * mu, 1e-16))
    mu[[i for i, c in enumerate(CHANNELS) if c in ZERO_MEAN]] = 0.0
    return mu.astype(np.float32), np.maximum(sd, 1e-8).astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--symbols', nargs='+', required=True)
    ap.add_argument('--start', default='2025-01-01', help='first day, YYYY-MM-DD')
    ap.add_argument('--end', default='2026-04-30', help='last day, YYYY-MM-DD')
    ap.add_argument('--quotes', default='quotes', help='raw quote directory')
    ap.add_argument('--cache', default='cache')
    ap.add_argument('--stats-end', default=TRAIN_END,
                    help='normalization statistics use days up to this one (the training period)')
    args = ap.parse_args(argv)

    days = sorted(d for d in os.listdir(args.quotes) if args.start <= d <= args.end)
    for sym in args.symbols:
        out = os.path.join(args.cache, 'bars', sym)
        t0 = time.time()
        meta = build_symbol(sym, days, args.quotes, out)
        with open(os.path.join(out, 'meta.json'), 'w') as f:
            json.dump(meta, f, indent=0, sort_keys=True)
        mu, sd = norm_stats(out, meta, args.stats_end)
        np.savez(os.path.join(out, 'stats.npz'), mu=mu, sd=sd)
        print(f'{sym}: done, {len(meta)} days, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
