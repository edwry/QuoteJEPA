import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from quotejepa.bars import CHANNELS, MIN_QUOTES, SESSION_SECONDS, day_bars

DAY = '2025-03-10'  # the Monday after the switch to daylight time
OPEN_NS = pd.Timestamp('2025-03-10 13:30', tz='UTC').value  # 09:30 EDT
C = {c: i for i, c in enumerate(CHANNELS)}
log = np.log

# (seconds after the open, bid, bid size, ask, ask size)
QUOTES = [
    (-5.0, 100.00, 100, 100.02, 100),                 # pre-open: dropped
    (0.5, 100.00, 300, 100.02, 100),                  # second 0: mid 100.01
    (0.7, 100.01, 200, 100.03, 200),                  # second 0: mid 100.02 (uptick)
    (2.2, 99.99, 100, 100.01, 300),                   # second 2: mid 100.00 (downtick)
    (3.0, 100.05, 100, 100.00, 100),                  # crossed: dropped
] + [(100.0 + i, 100.00, 100, 100.02, 100) for i in range(MIN_QUOTES)] + [
    (SESSION_SECONDS + 1.0, 100.00, 100, 100.02, 100),  # after the close: dropped
]


def write_quotes(path, quotes):
    q = np.asarray(quotes, dtype=np.float64)
    t_ns = OPEN_NS + np.round(q[:, 0] * 1e9).astype(np.int64)
    pq.write_table(pa.table({'t_ns': t_ns, 'bp': q[:, 1], 'bs': q[:, 2],
                             'ap': q[:, 3], 'as': q[:, 4]}), path)
    return path


def test_bar_features(tmp_path):
    bars, active = day_bars(write_quotes(tmp_path / 'q.parquet', QUOTES), DAY)
    assert bars.shape == (SESSION_SECONDS, len(CHANNELS)) and bars.dtype == np.float32
    assert active == 100 + MIN_QUOTES  # seconds up to and including the last valid quote

    # out-of-session and crossed quotes are dropped
    np.testing.assert_allclose(np.expm1(bars[:4, C['n_upd']]), [2, 0, 1, 0], atol=1e-6)
    # close-to-close returns, zero in quiet seconds; they telescope over the day
    np.testing.assert_allclose(bars[:4, C['ret']], [0, 0, log(100.00) - log(100.02), 0], atol=1e-7)
    assert bars[:, C['ret']].sum(dtype=np.float64) == pytest.approx(log(100.01) - log(100.02),
                                                                     abs=1e-7)
    # intra-second range vs the previous close
    assert bars[0, C['ret_high']] == pytest.approx(0.0, abs=1e-9)
    assert bars[0, C['ret_low']] == pytest.approx(log(100.01) - log(100.02), abs=1e-7)
    assert bars[2, C['rv']] == pytest.approx(log(100.02) - log(100.00), rel=1e-5)
    # spread in bps of mid (last and mean), imbalance of the last quote
    assert bars[0, C['spread']] == pytest.approx(0.02 / 100.02 * 1e4, rel=1e-5)
    assert bars[0, C['spread_mean']] == pytest.approx(1e4 * (0.02 / 100.01 + 0.02 / 100.02) / 2,
                                                      rel=1e-5)
    assert bars[2, C['imb']] == pytest.approx(-0.5)
    # tick pressure: one uptick in second 0, one downtick in second 2
    assert (bars[0, C['tickp']], bars[2, C['tickp']]) == (1, -1)


def test_unsorted_input_is_sorted(tmp_path):
    shuffled = [QUOTES[i] for i in np.random.default_rng(0).permutation(len(QUOTES))]
    a, _ = day_bars(write_quotes(tmp_path / 'a.parquet', QUOTES), DAY)
    b, _ = day_bars(write_quotes(tmp_path / 'b.parquet', shuffled), DAY)
    np.testing.assert_array_equal(a, b)


def test_sparse_day_is_skipped(tmp_path):
    assert day_bars(write_quotes(tmp_path / 'q.parquet', QUOTES[:5]), DAY) == (None, 0)
