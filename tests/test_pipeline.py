"""End to end on synthetic quotes: build the bar cache, pretrain, resume, probe."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from quotejepa import build_cache, probe, train

DAYS = ['2025-01-02', '2025-01-03', '2025-01-06', '2025-01-07', '2025-01-08',
        '2025-01-09', '2025-01-10', '2025-01-13', '2025-01-14', '2025-01-15']
TRAIN_TO = DAYS[4]


def write_day(path, day, rng, n=3000):
    open_ns = pd.Timestamp(f'{day} 09:30', tz='America/New_York').value
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, n)))
    half = 0.01 * rng.integers(1, 3, n)
    pq.write_table(pa.table({
        't_ns': open_ns + np.sort(rng.integers(0, 23_400 * 10**9, n)),
        'bp': mid - half, 'bs': rng.integers(1, 500, n).astype(float),
        'ap': mid + half, 'as': rng.integers(1, 500, n).astype(float)}), path)


def test_pipeline(tmp_path, capsys):
    rng = np.random.default_rng(0)
    for day in DAYS:
        (tmp_path / 'quotes' / day).mkdir(parents=True)
        write_day(tmp_path / 'quotes' / day / 'TEST.parquet', day, rng)
    cache, run = str(tmp_path / 'cache'), tmp_path / 'run'

    build_cache.main(['--symbols', 'TEST', '--quotes', str(tmp_path / 'quotes'), '--cache', cache,
                      '--start', DAYS[0], '--end', DAYS[-1], '--stats-end', TRAIN_TO])

    args = ['--symbol', 'TEST', '--cache', cache, '--out', str(run), '--train-to', TRAIN_TO,
            '--ctx', '120', '--horizon', '300', '--dim', '32', '--depth', '3', '--heads', '2',
            '--pdim', '16', '--pdepth', '1', '--bs', '4', '--per-day', '4', '--warmup', '1',
            '--slices', '16', '--deep-sigreg', '--device', 'cpu']
    train.main(args + ['--steps', '3'])
    assert torch.load(run / 'ckpt.pt')['step'] == 3
    train.main(args + ['--steps', '5', '--resume', str(run / 'ckpt.pt')])
    assert torch.load(run / 'ckpt.pt')['step'] == 5
    assert '5 train days' in capsys.readouterr().out  # held-out days never reach training

    probe.main(['--ckpt', str(run / 'ckpt.pt'), '--cache', cache, '--per-day', '8',
                '--folds', '2', '--embargo', '0', '--device', 'cpu'])
    out = capsys.readouterr().out
    assert '5 days, 40 windows' in out
    for row in ('raw', 'hand', 'jepa_ctx', 'jepa_pred', 'hand+jepa', 'kNN jepa_ctx',
                'attn jepa_seq'):
        assert f'\n  {row} ' in out
