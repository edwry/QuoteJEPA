"""Frozen-encoder probes: what do the pretrained embeddings know?

The encoder is frozen and evaluated on days after its training period. For
evenly spaced windows on each day, probes predict forward log-returns over
1 s .. 5 min and realized volatility over the next 5 min, using

* ridge regression on pooled features, run identically on two baselines so
  that any gain is attributable to the encoder rather than to the reader:
  ``raw`` (mean / std / last value of every bar channel) and ``hand``
  (engineered microstructure features: returns, realized volatility, spread,
  imbalance, tick pressure, activity, time of day);
* kNN, which has no parameters to overfit, as a cross-check on the ranking;
* an attentive probe (one learned query pools the token sequence, then a
  linear head), which can use temporal structure that mean-pooling discards.

Probes are fit to rank-transformed targets and scored by rank IC (Spearman
correlation) under purged K-fold cross-validation over days: each test fold
is a contiguous block of days, and ``--embargo`` days on either side of it are
dropped from training. Results are mean +- std across folds; at this
signal-to-noise ratio the spread is as informative as the mean. This is a
model-selection tool, not a backtest.

    python -m quotejepa.probe --ckpt runs/aapl/ckpt.pt
"""
import argparse
import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn

from .bars import CHANNELS, SESSION_SECONDS
from .data import load_symbol, normalize
from .model import build_model, default_device

RET, RV, SPR, IMB, NUPD, TICKP = (CHANNELS.index(c) for c in
                                  ('ret', 'rv', 'spread', 'imb', 'n_upd', 'tickp'))
HORIZONS = [1, 5, 30, 60, 300]                        # forward-return horizons, seconds
TARGETS = [f'ret{h}s' for h in HORIZONS] + ['rv300']  # + realized volatility, next 5 min
ECON = ['ret1s', 'ret300s']                           # also priced as decile spreads
RIDGE = [('raw', 'raw'), ('hand', 'hand'), ('jepa_ctx', 'ctx'), ('jepa_pred', 'pred'),
         ('hand+jepa', 'hand+jepa')]                  # (row label, feature set)
KNN = [('kNN hand', 'hand'), ('kNN jepa_ctx', 'ctx')]


# --- statistics ----------------------------------------------------------------------------

def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind='stable')] = np.arange(len(x))
    return r


def rank_transform(y):
    """Ranks scaled to [-0.5, 0.5]: a fit target that is robust to fat-tailed returns."""
    return rank(y) / max(len(y) - 1, 1) - 0.5


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    d = math.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


def decile_spread(pred, y, q=10):
    """Mean realized ``y`` in the top minus the bottom prediction decile (before costs)."""
    order = np.argsort(pred)
    n = len(pred) // q
    return float(y[order[-n:]].mean() - y[order[:n]].mean()) if n else 0.0


def purged_folds(day_ids, k, embargo):
    """Yield ``(train days, test days)``: k contiguous test blocks, embargoed from training."""
    uniq = np.array(sorted(set(day_ids)))
    for block in np.array_split(np.arange(len(uniq)), k):
        lo, hi = block[0], block[-1]
        keep = [i for i in range(len(uniq)) if i < lo - embargo or i > hi + embargo]
        yield set(uniq[keep].tolist()), set(uniq[block].tolist())


# --- readers -------------------------------------------------------------------------------

def zscore(tr, te):
    mu, sd = tr.mean(0), tr.std(0) + 1e-9
    return (tr - mu) / sd, (te - mu) / sd


def ridge(xtr, ytr, xte, alpha=1e-2):
    xtr, xte = zscore(xtr, xte)
    n, d = xtr.shape
    w = np.linalg.solve(xtr.T @ xtr / n + alpha * np.eye(d), xtr.T @ ytr / n)
    return xte @ w


def knn(xtr, ytr, xte, k=50):
    """Similarity-weighted mean target of the ``k`` nearest (cosine) training windows."""
    xtr, xte = zscore(xtr, xte)
    xtr = xtr / (np.linalg.norm(xtr, axis=1, keepdims=True) + 1e-9)
    xte = xte / (np.linalg.norm(xte, axis=1, keepdims=True) + 1e-9)
    k = min(k, xtr.shape[0] - 1)
    sim = xte @ xtr.T
    idx = np.argpartition(-sim, k, axis=1)[:, :k]
    w = np.clip(np.take_along_axis(sim, idx, 1), 0, None) + 1e-9
    return (w * ytr[idx]).sum(1) / w.sum(1)


class AttentivePool(nn.Module):
    """One learned query attends over the token sequence; a linear head reads the result."""

    def __init__(self, d):
        super().__init__()
        self.q = nn.Parameter(torch.randn(d) * d ** -0.5)
        self.beta = nn.Parameter(torch.randn(d) * d ** -0.5)
        self.b = nn.Parameter(torch.zeros(1))
        self.scale = d ** -0.5

    def forward(self, h):  # (B, N, d) -> (B,)
        a = torch.softmax((h @ self.q) * self.scale, dim=1)
        return (a.unsqueeze(-1) * h).sum(1) @ self.beta + self.b


def attentive_probe(seq_tr, ytr, seq_te, steps=300, lr=1e-2, wd=1e-3, bs=512, val=0.2, seed=0):
    """Fixed hyperparameters; keeps the weights that do best on the last ``val`` of train."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    ymu, ysd = ytr.mean(), ytr.std() + 1e-9
    y = torch.from_numpy(((ytr - ymu) / ysd).astype(np.float32))
    h = torch.from_numpy(seq_tr)  # float16
    nv = max(1, int(len(seq_tr) * val))
    tr_i, va_i = np.arange(len(seq_tr) - nv), np.arange(len(seq_tr) - nv, len(seq_tr))
    m = AttentivePool(seq_tr.shape[-1])
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    best, best_state = math.inf, {k: v.clone() for k, v in m.state_dict().items()}
    for s in range(steps):
        b = rng.choice(tr_i, min(bs, len(tr_i)), replace=False)
        loss = ((m(h[b].float()) - y[b]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if s % 20 == 0:
            with torch.no_grad():
                vl = ((m(h[va_i].float()) - y[va_i]) ** 2).mean().item()
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    with torch.no_grad():
        return m(torch.from_numpy(seq_te).float()).numpy() * ysd + ymu


# --- features ------------------------------------------------------------------------------

@torch.no_grad()
def encoder_features(model, xs, t0s, n_ctx, n_tot, dev, bs=128):
    """Frozen-encoder features of normalized context windows ``xs`` (W, ctx, C).

    Returns the token sequences (W, N, d) as float16; the pooled context, i.e.
    the mean over the window and over its last 60 tokens (W, 2d); and the mean
    predicted embedding of the horizon (W, d).
    """
    vis = torch.arange(n_ctx, device=dev)
    hid = torch.arange(n_ctx, n_tot, device=dev)
    seq, ctx, pred = [], [], []
    for i in range(0, len(xs), bs):
        xb = torch.from_numpy(xs[i:i + bs].astype(np.float32)).to(dev)
        s0 = torch.from_numpy(t0s[i:i + bs]).to(dev)
        h = model.embed_context(xb, s0)
        seq.append(h.cpu().numpy().astype(np.float16))
        ctx.append(torch.cat((h.mean(1), h[:, -60:].mean(1)), -1).cpu().numpy())
        pred.append(model.predict(h, vis, hid, s0).mean(1).cpu().numpy())
    return np.concatenate(seq), np.concatenate(ctx), np.concatenate(pred)


def hand_features(full, t_end):
    """Engineered features of a raw context window ``full`` (ctx, C) ending at ``t_end``."""
    last = full[-300:]  # last 5 minutes
    tod = 2 * math.pi * t_end / SESSION_SECONDS
    return [last[:, RET].sum(), np.sqrt((last[:, RV] ** 2).sum()), last[:, SPR].mean(),
            last[:, IMB].mean(), last[:, TICKP].mean(), last[:, NUPD].mean(),
            full[:, RET].sum(), np.sqrt((full[:, RV] ** 2).sum()), full[:, SPR].mean(),
            math.sin(tod), math.cos(tod)]


def extract(model, arrays, meta, mu, sd, days, ctx, hor, patch, per_day, dev):
    """Features, targets and costs for ``per_day`` evenly spaced windows on each day."""
    span = ctx + hor
    cols = defaultdict(list)
    for di, day in enumerate(days):
        bars, active = arrays[day], meta[day]
        if active - span < 1:
            continue
        t0s = np.unique(np.linspace(0, active - span, per_day).astype(int))
        xs = np.stack([normalize(bars[t:t + ctx], mu, sd) for t in t0s])
        seq, pooled, pred = encoder_features(model, xs, t0s, ctx // patch, span // patch, dev)
        cols['seq'].append(seq)
        cols['ctx'].append(pooled)
        cols['pred'].append(pred)
        for t0 in t0s:
            full, fut = bars[t0:t0 + ctx], bars[t0 + ctx:t0 + span]
            cum = np.cumsum(fut[:, RET])  # forward log-return, second by second
            cols['raw'].append(np.concatenate([full.mean(0), full.std(0), full[-1]]))
            cols['hand'].append(hand_features(full, t0 + ctx))
            cols['y'].append([cum[h - 1] for h in HORIZONS] + [np.sqrt((fut[:, RV] ** 2).sum())])
            cols['cost'].append(full[-1, SPR])  # spread at entry, bps: round-trip cost proxy
            cols['day'].append(di)
    feats = {k: np.concatenate(cols[k]) for k in ('seq', 'ctx', 'pred')}
    feats.update({k: np.asarray(cols[k]) for k in ('raw', 'hand', 'y', 'cost', 'day')})
    feats['ctx'] = feats['ctx'].astype(np.float64)
    feats['pred'] = feats['pred'].astype(np.float64)
    feats['hand+jepa'] = np.hstack([feats['hand'], feats['ctx'], feats['pred']])
    return feats


# --- evaluation ----------------------------------------------------------------------------

def evaluate(feats, n_folds, embargo, knn_k):
    """Per-fold rank IC for every (reader, target), and decile spreads for ECON targets."""
    ic, dec = defaultdict(list), defaultdict(list)
    y = feats['y']
    for train_days, test_days in purged_folds(feats['day'], n_folds, embargo):
        tr = np.isin(feats['day'], list(train_days))
        te = np.isin(feats['day'], list(test_days))
        seq_tr, seq_te = feats['seq'][tr], feats['seq'][te]
        for j, target in enumerate(TARGETS):
            fit_y = rank_transform(y[tr, j])
            preds = {row: ridge(feats[key][tr], fit_y, feats[key][te]) for row, key in RIDGE}
            for row, key in KNN:
                preds[row] = knn(feats[key][tr], fit_y, feats[key][te], knn_k)
            preds['attn jepa_seq'] = attentive_probe(seq_tr, fit_y, seq_te)
            for row, p in preds.items():
                ic[row, target].append(spearman(p, y[te, j]))
            if target in ECON:
                for row, _ in RIDGE:
                    dec[row, target].append(1e4 * decile_spread(preds[row], y[te, j]))
    return ic, dec


def print_table(title, rows, cols, values):
    print(title)
    print(f'  {"":<14}' + ''.join(f'{c:>13}' for c in cols))
    for r in rows:
        cells = (np.asarray(values[r, c]) for c in cols)
        print(f'  {r:<14}' + ''.join(f'{f"{v.mean():+.3f}±{v.std():.2f}":>13}' for v in cells))
    print()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--cache', default='cache')
    ap.add_argument('--symbol', default=None, help='default: the checkpoint\'s training symbol')
    ap.add_argument('--day-from', default=None,
                    help='probe days after this one (default: the checkpoint\'s --train-to)')
    ap.add_argument('--day-to', default=None)
    ap.add_argument('--per-day', type=int, default=10, help='evenly spaced windows per day')
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--embargo', type=int, default=1, help='days dropped either side of a fold')
    ap.add_argument('--knn-k', type=int, default=50)
    ap.add_argument('--device', default=default_device())
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    ck = torch.load(args.ckpt, map_location='cpu')
    cfg = ck['args']
    if cfg['horizon'] < max(HORIZONS):
        raise SystemExit(f"targets need a horizon of at least {max(HORIZONS)} s; "
                         f"this checkpoint was trained with {cfg['horizon']} s")
    sym = args.symbol or cfg['symbol']
    day_from = args.day_from or cfg['train_to']
    dev = torch.device(args.device)
    model = build_model(cfg)
    model.load_state_dict(ck['model'])
    model.eval().to(dev)

    arrays, meta, mu, sd = load_symbol(args.cache, sym)
    days = [d for d in sorted(meta) if d > day_from and (args.day_to is None or d <= args.day_to)]
    if not days:
        raise SystemExit(f'no {sym} days after {day_from} in {args.cache}')
    feats = extract(model, arrays, meta, mu, sd, days, cfg['ctx'], cfg['horizon'], cfg['patch'],
                    args.per_day, dev)
    print(f"\n{sym}  ckpt step {ck['step']}  probe days {days[0]}..{days[-1]}  "
          f"{len(set(feats['day']))} days, {len(feats['y'])} windows, "
          f"{args.folds} folds (embargo {args.embargo}d)\n")

    ic, dec = evaluate(feats, args.folds, args.embargo, args.knn_k)
    print_table('FORWARD-RETURN RANK IC by horizon (ridge on rank-transformed targets; '
                'mean±std over folds)', [r for r, _ in RIDGE], TARGETS, ic)
    print_table('CROSS-CHECKS  (kNN = parameter-free; attn = single-query pool over the '
                'token sequence)', [r for r, _ in KNN] + ['attn jepa_seq'], TARGETS, ic)
    print_table('ECONOMICS  top-minus-bottom decile forward return (bps); avg round-trip '
                f"spread ~{np.mean(feats['cost']):.1f} bps", ['hand', 'jepa_ctx'], ECON, dec)


if __name__ == '__main__':
    main()
