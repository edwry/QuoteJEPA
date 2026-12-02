"""LeJEPA pretraining on cached 1-second bars (one symbol; CUDA, MPS or CPU).

    python -m quotejepa.train --symbol AAPL --steps 20000

Ctrl-C (or SIGTERM) saves a checkpoint; to continue, rerun with the same
arguments plus ``--resume runs/aapl/ckpt.pt``.
"""
import argparse
import json
import math
import os
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import TRAIN_END, Windows
from .masking import permute_patches, sample_mask
from .model import build_model, default_device
from .sigreg import sigreg

LOG_EVERY = 20      # steps between log records
RANK_EVERY = 200    # steps between effective-rank measurements (a multiple of LOG_EVERY)
CKPT_EVERY = 1000   # steps between checkpoints


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--symbol', required=True)
    ap.add_argument('--cache', default='cache')
    ap.add_argument('--out', default=None, help='run directory (default: runs/<symbol>)')
    ap.add_argument('--train-to', default=TRAIN_END, help='last training day; later days held out')
    ap.add_argument('--resume', default=None, help='checkpoint to resume from')
    ap.add_argument('--device', default=default_device())
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--wandb', action='store_true', help='log to Weights & Biases')

    g = ap.add_argument_group('windows')
    g.add_argument('--ctx', type=int, default=1800, help='context length, seconds')
    g.add_argument('--horizon', type=int, default=300, help='forecast horizon, seconds')
    g.add_argument('--patch', type=int, default=5, help='seconds per token')
    g.add_argument('--per-day', type=int, default=64, help='windows per day per epoch')

    g = ap.add_argument_group('model')
    g.add_argument('--dim', type=int, default=384)
    g.add_argument('--depth', type=int, default=8)
    g.add_argument('--heads', type=int, default=6)
    g.add_argument('--pdim', type=int, default=192, help='predictor width')
    g.add_argument('--pdepth', type=int, default=4, help='predictor depth')

    g = ap.add_argument_group('optimization')
    g.add_argument('--steps', type=int, default=20000)
    g.add_argument('--bs', type=int, default=48)
    g.add_argument('--lr', type=float, default=3e-4)
    g.add_argument('--wd', type=float, default=0.05)
    g.add_argument('--warmup', type=int, default=1000)
    g.add_argument('--lam', type=float, default=0.05, help='SIGReg weight (LeJEPA lambda)')
    g.add_argument('--slices', type=int, default=256, help='SIGReg random directions')
    g.add_argument('--deep-sigreg', action='store_true',
                   help='V-JEPA-2.1-style deep self-supervision: SIGReg at mid-depth layers too')
    return ap.parse_args(argv)


def cosine_lr(step: int, base_lr: float, warmup: int, total: int, min_lr: float = 1e-5) -> float:
    """Linear warmup, then cosine decay to ``min_lr``."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    r = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * r))


def lejepa_loss(pred, target, mids, n_vis, n_hid, step, lam, slices):
    """LeJEPA objective: ``(1 - lam) * prediction MSE + lam * SIGReg``.

    The prediction error is measured against the encoder's own embeddings of
    the hidden tokens, with gradients flowing into both branches. SIGReg is
    applied to all target tokens and averaged with the same statistic on the
    (layer-normed) intermediate features ``mids``, if any.
    Returns ``(loss, prediction loss, SIGReg)``.
    """
    pred_loss = F.mse_loss(pred, target[:, n_vis:n_vis + n_hid])
    d = target.size(-1)
    terms = [sigreg(target.reshape(-1, d), step, slices=slices)]
    for k, m in enumerate(mids):
        terms.append(sigreg(F.layer_norm(m.reshape(-1, d), (d,)), step + 1 + k, slices=slices))
    reg = torch.stack(terms).mean()
    return (1 - lam) * pred_loss + lam * reg, pred_loss, reg


@torch.no_grad()
def effective_rank(z: torch.Tensor) -> float:
    """Effective rank (Roy & Vetterli, 2007) of embeddings ``z`` (N, D).

    exp(entropy of the normalized singular-value spectrum): D for isotropic
    embeddings, 1 for fully collapsed ones.
    """
    z = z.float().cpu().numpy()
    z = z - z.mean(0)
    sv = np.linalg.svd(z / max(np.sqrt(z.shape[0] - 1), 1), compute_uv=False)
    p = sv ** 2 / max((sv ** 2).sum(), 1e-12)
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def forever(loader):
    while True:
        yield from loader


def main(argv=None):
    args = parse_args(argv)
    out = args.out or os.path.join('runs', args.symbol.lower())
    os.makedirs(out, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)

    ds = Windows(args.cache, args.symbol, day_to=args.train_to,
                 ctx=args.ctx, horizon=args.horizon, per_day=args.per_day)
    loader = DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=True)
    model = build_model(vars(args)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd,
                            betas=(0.9, 0.95))
    n_params = sum(p.numel() for p in model.parameters())
    print(f'{n_params / 1e6:.1f}M params, {len(ds.items)} train days, device={dev}', flush=True)

    start = 0
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        start = ck['step']
        print(f'resumed from {args.resume} at step {start}', flush=True)
    # Seed the data and mask streams by the start step, so a resumed run draws fresh batches.
    torch.manual_seed(args.seed + start)
    np.random.seed(args.seed + start)
    rng = np.random.default_rng(args.seed + start)

    run = None
    if args.wandb:
        import wandb  # optional dependency
        run = wandb.init(project='quotejepa', name=os.path.basename(out), id=os.path.basename(out),
                         config=vars(args), resume='allow')

    def save(steps_done):
        tmp = os.path.join(out, 'ckpt.tmp')
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(),
                    'step': steps_done, 'args': vars(args)}, tmp)
        os.replace(tmp, os.path.join(out, 'ckpt.pt'))  # atomic: never a half-written checkpoint

    def on_sigterm(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, on_sigterm)

    n_ctx = args.ctx // args.patch
    n_tot = (args.ctx + args.horizon) // args.patch
    taps = (args.depth // 3, 2 * args.depth // 3) if args.deep_sigreg else ()
    batches = forever(loader)
    done, t0 = start, time.time()
    model.train()
    with open(os.path.join(out, 'log.jsonl'), 'a') as log:
        try:
            for step in range(start, args.steps):
                lr = cosine_lr(step, args.lr, args.warmup, args.steps)
                for group in opt.param_groups:
                    group['lr'] = lr
                x, sec0 = next(batches)
                mask = sample_mask(n_ctx, n_tot, args.patch, rng)
                pos = None
                if mask.perm is not None:  # reorder on the CPU; the model gets true positions
                    x = permute_patches(x, mask.perm, args.patch)
                    pos = torch.from_numpy(mask.perm).to(dev)
                x, sec0 = x.to(dev, non_blocking=True), sec0.to(dev)

                pred, target, mids = model(x, sec0, mask.n_vis, mask.n_hid, pos, taps)
                loss, pred_loss, reg = lejepa_loss(pred, target, mids, mask.n_vis, mask.n_hid,
                                                   step, args.lam, args.slices)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                done = step + 1

                if step % LOG_EVERY == 0:
                    flat = target.detach().reshape(-1, target.size(-1))
                    rec = dict(step=step, loss=round(loss.item(), 4),
                               pred=round(pred_loss.item(), 4), sigreg=round(reg.item(), 4),
                               zstd=round(flat.std(0).mean().item(), 3), mode=mask.mode,
                               lr=round(lr, 6), ips=round((done - start) / (time.time() - t0), 2))
                    if step % RANK_EVERY == 0:
                        rec['erank'] = round(effective_rank(flat[:4096]), 1)
                    print(rec, flush=True)
                    log.write(json.dumps(rec) + '\n')
                    log.flush()
                    if run is not None:
                        run.log(rec, step=step)
                if done % CKPT_EVERY == 0:
                    save(done)
        except KeyboardInterrupt:
            save(done)
            print(f'\npaused after {done} steps; to continue, rerun with '
                  f'--resume {out}/ckpt.pt', flush=True)
            return
    save(done)
    print(f'done: {done - start} steps in {(time.time() - t0) / 60:.1f} min -> {out}/ckpt.pt',
          flush=True)


if __name__ == '__main__':
    main()
