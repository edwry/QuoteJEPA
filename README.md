# QuoteJEPA

[![CI](https://github.com/edwry/QuoteJEPA/actions/workflows/ci.yml/badge.svg)](https://github.com/edwry/QuoteJEPA/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Self-supervised representation learning for market microstructure. QuoteJEPA
pretrains a transformer on 1-second top-of-book quote data with
[LeJEPA](https://arxiv.org/abs/2511.08544): from the visible part of a window it
predicts the *embeddings* of the hidden parts (the next 15 s to 5 min, or
blocks in the middle), without labels. The frozen encoder is then probed on
seven months of held-out data against hand-engineered baselines.

## Highlights

- **LeJEPA, implemented from the paper and adapted to time series.** SIGReg, an
  Epps–Pulley normality test on random 1D projections, keeps the embeddings
  isotropic Gaussian. There is no EMA teacher, no stop-gradient and no other
  anti-collapse heuristic: one encoder and one trade-off weight.
- **From ticks to features.** Raw quotes become twelve 1-second channels
  (returns, intra-second range, realized volatility, spread, depth, imbalance,
  quote activity, tick pressure) in fully vectorized NumPy.
- **A ViT for intraday time series.** 5-second patch tokens, RoPE for relative
  position plus multi-scale time-of-day features for intraday seasonality, and
  a narrow V-JEPA-style predictor.
- **Trains on Apple silicon.** Masks are applied by permuting patches on the
  CPU, because scattered gathers are very slow on the MPS backend. Each mask
  mode has a fixed shape, and complex arithmetic is written out as cos / sin.
- **Leakage-aware evaluation.** Normalization statistics come from the
  training period only. Probes run on later days with purged, embargoed
  K-fold cross-validation, the same readers also run on raw and
  hand-engineered baselines, and every number is a mean ± std across folds.
- **Tested.** Unit tests for the bar features, SIGReg, masking and model,
  plus an end-to-end test in CI: synthetic quotes → cache → train → resume →
  probe.

## Method

```mermaid
flowchart LR
    Q["quote ticks"] --> B["1 s bars<br/>12 channels"]
    B --> T["5 s tokens<br/>+ time of day"]
    T -- "visible tokens" --> E1["encoder"]
    E1 --> P["predictor"]
    M["mask tokens at<br/>hidden positions"] --> P
    T -- "full window" --> E2["encoder<br/>(same weights)"]
    P --> L1(("latent<br/>MSE"))
    E2 -- "hidden tokens" --> L1
    E2 -- "all tokens" --> L2(("SIGReg"))
```

| | |
|---|---|
| **Window** | 30 min of context + 5 min horizon of 1 s bars, standardized with training-period statistics and clipped at ±10σ |
| **Tokens** | 5 s patches (strided Conv1d) plus a projection of sin / cos time-of-day features: 420 tokens per window |
| **Encoder** | 8-layer pre-norm transformer, width 384, 6 heads, RoPE, bidirectional attention (14.2M parameters) |
| **Predictor** | 4-layer transformer, width 192, 4 heads (1.9M parameters) |
| **Masks** | 50/50 per step. *Forecast*: hide the next 15, 30, 60, 120 or 300 s. *Interior*: hide 40% of tokens in 30–120 s blocks |

**Objective.** With encoder $f_\theta$ and predictor $g_\phi$:

```math
\mathcal{L} = (1-\lambda)\,\mathrm{MSE}\big(g_\phi(f_\theta(x_{\mathrm{vis}})),\ f_\theta(x)_{\mathrm{hid}}\big) + \lambda\,\mathrm{SIGReg}\big(f_\theta(x)\big), \qquad \lambda = 0.05
```

Without the second term, the encoder could make prediction trivial by
mapping every input to the same embedding. SIGReg rules that out by matching
the distribution of embeddings to an isotropic Gaussian, which LeJEPA shows
is the optimal target for downstream probes. Over $M = 256$ random unit
directions $a_m$, re-drawn every step, it averages the Epps–Pulley statistic

```math
\mathrm{EP}_m = n \int_{-5}^{5} \Big|\tfrac{1}{n}\textstyle\sum_i e^{\,\mathrm{i}\,t\,a_m^\top z_i} - e^{-t^2/2}\Big|^2 e^{-t^2/2}\, dt
```

Because collapse is ruled out explicitly, gradients flow into both branches
and no EMA target network is needed. `--deep-sigreg` additionally regularizes the encoder's intermediate layers at
1/3 and 2/3 of its depth.

<details>
<summary><b>The 12 bar channels</b></summary>

| Channel | Definition (per second) |
|---|---|
| `ret` | log-mid return, close to close |
| `ret_high`, `ret_low` | intra-second high / low of the log mid, relative to the previous close |
| `rv` | realized volatility: √Σ (tick log-return)² |
| `spread`, `spread_mean` | last and mean bid-ask spread, in bps of mid |
| `log_bs`, `log_as` | log(1 + size) at the best bid / ask |
| `imb` | top-of-book imbalance: (bid size − ask size) / (bid size + ask size) |
| `n_upd`, `n_mid` | log(1 + count) of quote updates / mid-price changes |
| `tickp` | tick pressure: (upticks − downticks) / mid-price changes |

</details>

## Results

**Setup.** One model per symbol, for AAPL and NVDA. Pretraining uses Jan 2 –
Sep 30, 2025 (186 trading days). All results are on Oct 1, 2025 – Apr 30,
2026 (146 days, 1,460 evenly spaced windows), which the encoder never saw.

**Training.** 20k steps at batch size 48, about 8 hours per symbol on an
Apple-silicon GPU. The embeddings do not collapse: their per-dimension
standard deviation stays at ≈ 1.0 and their effective rank at 140–150 of 384
dimensions.

**Probes.** Rank IC (Spearman correlation) between probe predictions and
realized forward log-returns over 1 s to 5 min, and realized volatility over
the next 5 min. Mean ± std over 5 purged folds; probes are fit to
rank-transformed targets. AAPL:

| Features | Reader | 1 s | 5 s | 30 s | 60 s | 5 min | Vol, 5 min |
|---|---|---:|---:|---:|---:|---:|---:|
| Raw summary | ridge | +0.017 ± 0.06 | −0.003 ± 0.02 | +0.001 ± 0.06 | +0.007 ± 0.06 | +0.031 ± 0.07 | 0.817 ± 0.06 |
| Hand-engineered | ridge | −0.055 ± 0.05 | −0.033 ± 0.03 | +0.003 ± 0.06 | **+0.061 ± 0.06** | **+0.091 ± 0.05** | **0.888 ± 0.02** |
| JEPA context | ridge | +0.014 ± 0.03 | +0.031 ± 0.04 | +0.008 ± 0.06 | +0.018 ± 0.02 | +0.019 ± 0.06 | 0.785 ± 0.19 |
| JEPA prediction | ridge | +0.025 ± 0.08 | +0.055 ± 0.04 | **+0.043 ± 0.06** | +0.021 ± 0.05 | +0.038 ± 0.02 | 0.594 ± 0.13 |
| Hand + JEPA | ridge | +0.021 ± 0.03 | +0.036 ± 0.04 | +0.015 ± 0.05 | +0.040 ± 0.04 | +0.037 ± 0.06 | 0.859 ± 0.08 |
| Hand-engineered | kNN | −0.031 ± 0.02 | −0.024 ± 0.03 | −0.010 ± 0.04 | −0.011 ± 0.01 | +0.046 ± 0.05 | 0.879 ± 0.03 |
| JEPA context | kNN | **+0.028 ± 0.05** | **+0.070 ± 0.04** | +0.016 ± 0.03 | +0.013 ± 0.07 | +0.026 ± 0.06 | 0.727 ± 0.09 |
| JEPA token sequence | attentive | −0.025 ± 0.06 | −0.000 ± 0.04 | +0.010 ± 0.04 | +0.038 ± 0.05 | +0.031 ± 0.05 | 0.782 ± 0.15 |

*Raw summary*: mean, std and last value of each channel. *Hand-engineered*:
returns, realized volatility and spread over the last 5 and 30 minutes;
imbalance, tick pressure and quote activity over the last 5; time of day.
*JEPA context*: encoder embeddings averaged over the window and over its last
5 minutes. *JEPA prediction*: the predictor's average embedding for the next
5 minutes. *Attentive*: a single learned query pools the token sequence,
followed by a linear head.

**Replication.** The same probes on NVDA, and on AAPL trained with
`--deep-sigreg` (a run paused at 12.7k of 20k steps):

- **NVDA: the short-horizon edge does not replicate.** At 5 s the JEPA
  features score −0.04 (ridge) and +0.00 (kNN), and the raw summary is the
  best reader at 1 s and 5 s (+0.09 and +0.05). Volatility ranks the feature
  sets as on AAPL: hand-engineered 0.91, raw 0.86, JEPA context 0.81.
- **Deep SIGReg strengthens the JEPA readers at longer horizons.** The
  attentive probe improves from +0.010 to +0.080 ± 0.02 at 30 s and from
  +0.031 to +0.087 ± 0.05 at 5 min, level with the hand features' +0.091.
  This is one run on one symbol: promising, not established.

<details>
<summary><b>Full tables: NVDA, and AAPL with deep SIGReg</b></summary>

NVDA:

| Features | Reader | 1 s | 5 s | 30 s | 60 s | 5 min | Vol, 5 min |
|---|---|---:|---:|---:|---:|---:|---:|
| Raw summary | ridge | +0.093 ± 0.04 | +0.053 ± 0.04 | +0.014 ± 0.03 | +0.035 ± 0.06 | +0.037 ± 0.06 | 0.857 ± 0.05 |
| Hand-engineered | ridge | +0.060 ± 0.08 | −0.013 ± 0.04 | −0.051 ± 0.02 | −0.043 ± 0.05 | −0.040 ± 0.04 | 0.913 ± 0.02 |
| JEPA context | ridge | +0.031 ± 0.07 | −0.040 ± 0.05 | −0.051 ± 0.05 | −0.017 ± 0.07 | −0.032 ± 0.10 | 0.812 ± 0.14 |
| JEPA prediction | ridge | +0.020 ± 0.08 | −0.025 ± 0.07 | −0.067 ± 0.05 | +0.008 ± 0.10 | −0.008 ± 0.06 | 0.568 ± 0.16 |
| Hand + JEPA | ridge | +0.015 ± 0.05 | −0.033 ± 0.05 | −0.048 ± 0.04 | +0.012 ± 0.06 | −0.031 ± 0.09 | 0.870 ± 0.08 |
| Hand-engineered | kNN | +0.035 ± 0.06 | −0.032 ± 0.07 | −0.041 ± 0.05 | +0.001 ± 0.06 | −0.033 ± 0.05 | 0.896 ± 0.03 |
| JEPA context | kNN | +0.049 ± 0.05 | +0.002 ± 0.06 | −0.061 ± 0.06 | −0.033 ± 0.11 | +0.020 ± 0.06 | 0.725 ± 0.07 |
| JEPA token sequence | attentive | +0.036 ± 0.05 | −0.018 ± 0.08 | −0.075 ± 0.04 | −0.038 ± 0.07 | +0.006 ± 0.05 | 0.792 ± 0.09 |

AAPL with `--deep-sigreg`, step 12,682 (the baseline rows are unchanged from
the AAPL table above, since they don't use the encoder):

| Features | Reader | 1 s | 5 s | 30 s | 60 s | 5 min | Vol, 5 min |
|---|---|---:|---:|---:|---:|---:|---:|
| JEPA context | ridge | +0.028 ± 0.06 | +0.040 ± 0.03 | +0.056 ± 0.05 | −0.010 ± 0.03 | +0.034 ± 0.07 | 0.780 ± 0.20 |
| JEPA prediction | ridge | +0.006 ± 0.07 | +0.011 ± 0.04 | +0.031 ± 0.04 | +0.008 ± 0.04 | +0.051 ± 0.03 | 0.687 ± 0.12 |
| Hand + JEPA | ridge | +0.024 ± 0.04 | +0.047 ± 0.03 | +0.051 ± 0.06 | −0.004 ± 0.04 | +0.030 ± 0.06 | 0.841 ± 0.11 |
| JEPA context | kNN | +0.026 ± 0.05 | +0.052 ± 0.05 | +0.045 ± 0.07 | +0.019 ± 0.06 | +0.041 ± 0.05 | 0.705 ± 0.09 |
| JEPA token sequence | attentive | −0.020 ± 0.06 | +0.048 ± 0.06 | +0.080 ± 0.02 | +0.032 ± 0.06 | +0.087 ± 0.05 | 0.794 ± 0.10 |

</details>

**What this shows.**

- **Volatility is predictable; direction mostly isn't.** Every feature set
  forecasts next-5-minute volatility well (rank IC 0.6–0.9 on both symbols).
  No feature set forecasts returns with |IC| above 0.1, as expected for two of
  the most liquid stocks in the world.
- **Label-free embeddings are competitive with engineered features, but not
  yet better.** Frozen JEPA features recover most of the volatility signal
  (0.78–0.81, against 0.89–0.91 for the hand features). Their short-horizon
  return signal on AAPL, positive under both a linear reader and the
  parameter-free kNN, did not carry over to NVDA, so it should be treated as
  noise until it holds across many symbols.
- **Regularizing intermediate layers is the most promising lead** (deep
  SIGReg above), together with cross-sectional pretraining (see Limitations).
- **This is not a trading strategy.** Sorting AAPL windows by the JEPA
  probe's prediction gives a top-minus-bottom decile spread in 1 s returns of
  +0.25 ± 0.55 bps, against a round-trip spread of about 1.2 bps.

## Quickstart

```sh
pip install -e ".[dev]"   # add ,wandb for Weights & Biases logging (--wandb)
pytest                    # unit tests + an end-to-end run on synthetic quotes (~15 s)
```

Market data is licensed and not included. `build_cache` reads one Parquet file
per symbol per day, `quotes/{YYYY-MM-DD}/{SYMBOL}.parquet`, with columns
`t_ns` (int64 epoch nanoseconds), `bp`, `bs`, `ap`, `as` (best bid / ask price
and size). Any top-of-book feed can be converted to this layout.

```sh
# 1. quotes -> 1 s bars in cache/bars/{SYMBOL}/, with training-period normalization stats
python -m quotejepa.build_cache --symbols AAPL NVDA

# 2. pretrain (about 8 h on Apple silicon; Ctrl-C saves a checkpoint, --resume continues)
python -m quotejepa.train --symbol AAPL

# 3. frozen-encoder probes on the held-out days
python -m quotejepa.probe --ckpt runs/aapl/ckpt.pt
```

## Repository layout

```
quotejepa/
├── bars.py          tick quotes → 1 s bar features
├── build_cache.py   CLI: bar cache + training-period normalization stats
├── data.py          window sampling
├── masking.py       forecast / interior masks, applied by permutation
├── model.py         encoder, predictor, RoPE, time-of-day features
├── sigreg.py        SIGReg (Epps–Pulley) regularizer
├── train.py         CLI: LeJEPA pretraining
└── probe.py         CLI: frozen-encoder evaluation
tests/               unit tests + end-to-end pipeline test
```

## Limitations and next steps

- **One symbol at a time.** The natural next step is a cross-sectional panel,
  with symbols as a second, "spatial" axis and ticker masking, the way video
  JEPAs mask across space and time.
- **Simple normalization and masking.** Statistics are static per symbol
  (training period, clipped at ±10σ), and each batch shares one mask.
- **Model selection, not a backtest.** Purged K-fold CV is a fair way to
  compare representations; estimating live performance would need
  walk-forward evaluation with transaction costs.

## References

1. R. Balestriero, Y. LeCun. *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics.* [arXiv:2511.08544](https://arxiv.org/abs/2511.08544), 2025.
2. M. Assran et al. *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture* (I-JEPA). CVPR 2023, [arXiv:2301.08243](https://arxiv.org/abs/2301.08243).
3. A. Bardes et al. *Revisiting Feature Prediction for Learning Visual Representations from Video* (V-JEPA). [arXiv:2404.08471](https://arxiv.org/abs/2404.08471), 2024.
4. T. W. Epps, L. B. Pulley. *A test for normality based on the empirical characteristic function.* Biometrika 70(3), 1983.
5. J. Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* [arXiv:2104.09864](https://arxiv.org/abs/2104.09864), 2021.
6. M. López de Prado. *Advances in Financial Machine Learning*, ch. 7 (purged K-fold cross-validation). Wiley, 2018.
