"""Tick quotes -> 1-second bar features on the regular-session grid.

One day of top-of-book quotes for one symbol (Parquet columns ``t_ns, bp, bs,
ap, as``: epoch-ns timestamp, bid/ask price and size) becomes a dense
``(23400, 12)`` float32 array, one row per second from 09:30 to 16:00 ET.
Fully vectorized: there is no Python loop over ticks.
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SESSION_SECONDS = 23_400  # 09:30 -> 16:00 ET
MAX_SPREAD_BPS = 500.0    # clip pathological spreads
MIN_QUOTES = 100          # days with fewer valid quotes are skipped

CHANNELS = [
    'ret',          # log mid, second-close to second-close
    'ret_high',     # log intra-second high vs prev second close
    'ret_low',      # log intra-second low vs prev second close
    'rv',           # sqrt(sum sq tick log-returns) within second
    'spread',       # last spread in bps of mid
    'spread_mean',  # mean spread over updates in second, bps
    'log_bs',       # log1p(last bid size)
    'log_as',       # log1p(last ask size)
    'imb',          # (bs-as)/(bs+as), last
    'n_upd',        # log1p(#quote updates)
    'n_mid',        # log1p(#mid changes)
    'tickp',        # (upticks-downticks)/max(1,#mid changes)
]
ZERO_MEAN = {'ret', 'ret_high', 'ret_low', 'imb', 'tickp'}  # signed: scaled by sd, not centered


def day_bars(path: str, day: str) -> tuple[np.ndarray | None, int]:
    """Build one day's 1-second bars from a quote file.

    Returns ``(bars, active)``: ``bars`` is float32 ``(SESSION_SECONDS, len(CHANNELS))``
    and ``active`` is the number of seconds up to the last quote (fewer on
    half-days); ``(None, 0)`` if fewer than ``MIN_QUOTES`` quotes are valid.
    Quotes outside the session, with a non-positive bid, or crossed (ask < bid)
    are dropped. A second without quotes carries the previous state forward,
    with zero return and zero activity.
    """
    tb = pq.read_table(path, columns=['t_ns', 'bp', 'bs', 'ap', 'as'])
    t_ns = tb['t_ns'].to_numpy(zero_copy_only=False)
    if np.any(np.diff(t_ns) < 0):
        tb = tb.take(np.argsort(t_ns, kind='stable'))
        t_ns = tb['t_ns'].to_numpy(zero_copy_only=False)
    bp, bsz, ap, asz = (tb[c].to_numpy(zero_copy_only=False).astype(np.float64)
                        for c in ('bp', 'bs', 'ap', 'as'))

    open_ns = pd.Timestamp(f'{day} 09:30', tz='America/New_York').value  # DST-aware
    sec = (t_ns - open_ns) // 1_000_000_000
    ok = (sec >= 0) & (sec < SESSION_SECONDS) & (bp > 0) & (ap >= bp)
    sec, bp, ap, bsz, asz = sec[ok].astype(np.int64), bp[ok], ap[ok], bsz[ok], asz[ok]
    if sec.size < MIN_QUOTES:
        return None, 0

    n = SESSION_SECONDS
    mid = (bp + ap) * 0.5
    lmid = np.log(mid)
    spr = np.clip((ap - bp) / mid * 1e4, 0.0, MAX_SPREAD_BPS)
    n_upd = np.bincount(sec, minlength=n).astype(np.float64)

    # State at each second's close: its last quote, forward-filled through empty
    # seconds (seconds before the first quote take the first quote).
    last_idx = np.append(np.flatnonzero(np.diff(sec) > 0), sec.size - 1)
    secs_present = sec[last_idx]
    pos = np.searchsorted(secs_present, np.arange(n), side='right') - 1
    gi = np.where(pos >= 0, last_idx[np.maximum(pos, 0)], 0)
    lmid_c, spr_c, bs_c, as_c = lmid[gi], spr[gi], bsz[gi], asz[gi]
    prev = np.concatenate(([lmid_c[0]], lmid_c[:-1]))  # previous second's close
    ret = lmid_c - prev

    # Intra-second high / low of the mid, relative to the previous close.
    hi = np.full(n, -np.inf)
    lo = np.full(n, np.inf)
    np.maximum.at(hi, sec, lmid)
    np.minimum.at(lo, sec, lmid)
    ret_high = np.where(np.isfinite(hi), hi - prev, 0.0)
    ret_low = np.where(np.isfinite(lo), lo - prev, 0.0)

    # Tick-to-tick mid moves, attributed to the second of the later tick.
    dl = np.diff(lmid)
    sec1 = sec[1:]
    rv = np.sqrt(np.bincount(sec1, weights=dl * dl, minlength=n))
    up = np.bincount(sec1[dl > 0], minlength=n).astype(np.float64)
    dn = np.bincount(sec1[dl < 0], minlength=n).astype(np.float64)
    n_mid = up + dn
    tickp = (up - dn) / np.maximum(n_mid, 1.0)

    spr_sum = np.bincount(sec, weights=spr, minlength=n)
    spr_mean = np.where(n_upd > 0, spr_sum / np.maximum(n_upd, 1.0), spr_c)
    imb = (bs_c - as_c) / np.maximum(bs_c + as_c, 1.0)

    bars = np.stack([ret, ret_high, ret_low, rv, spr_c, spr_mean, np.log1p(bs_c), np.log1p(as_c),
                     imb, np.log1p(n_upd), np.log1p(n_mid), tickp], axis=1).astype(np.float32)
    return bars, int(secs_present[-1]) + 1
