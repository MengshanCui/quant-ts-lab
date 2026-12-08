# Quant TS Lab

A small runnable extract from a larger personal quantitative research platform:
a controlled CNN/LSTM model family and complete-date cross-sectional ranking
labels. The contribution here is explicit model contracts and auditable ablations,
not a claim that neural predictions generate trading profits.

![Actual model structure](docs/architecture.png)

## Included

- A fixed `[batch, 60, 5]` CNN → LSTM backbone with two output heads.
- Four ablations: original, feature-wise LayerNorm, temporal attention, combined.
- Extra attention/head initialization uses an isolated CPU RNG stream, preserving
  shared-backbone initialization and the original global RNG consumption.
- An architecture manifest reporting dimensions, counts, and provenance limits.
- Complete-date supervised ranking labels with average ties, unknown outcomes,
  degenerate cross sections, and explicit role restrictions.
- A forward-only synthetic demo and independent contract tests.

The first output becomes an **uncalibrated** sigmoid probability; the second is a
dimensionless ranking score. Neither is a return forecast or a trading rule.
The attention design and rank normalization follow MIT-licensed Qlib portions;
see [third-party notices](THIRD_PARTY_NOTICES.md).

## Run offline

Python 3.10+; the recorded check used Python 3.12, CPU PyTorch 2.5.1,
NumPy 1.26.4, and pandas 2.2.3. Install dependencies in your own environment:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m quant_ts_lab.demo
PYTHONPATH=src python -m unittest discover -s tests -v
```

The demo creates synthetic tensors, uses `eval()` and `torch.no_grad()`, and does
not run training, open a market database, download weights, or contact a service.
`examples/synthetic_labels.csv` contains invented rows.

## Research boundaries

This extraction verifies shapes, parameter counts, initialization parity,
attention normalization, sample independence, label ties, and fail-closed label
roles. It does **not** reproduce the parent platform's training runs, benchmarks,
backtests, execution simulation, calibration, or locked final-test evaluation.
There is no measured alpha, profit, causal effect, or live readiness claim.

`rank_complete_dates` consumes future outcomes only as supervised labels. The
caller must establish label maturity and provide the complete eligible candidate
set per role/date; the function cannot independently prove that a caller did so.
Do not run ranking inside shuffled minibatches or use its output as input features.
Final-test roles are intentionally rejected. This repo does not construct feature
windows, certify point-in-time market data, or implement a train/validation split.

[Provenance](PROVENANCE.md) lists the precise source boundary.
[Verification](VERIFICATION.md) records the checks actually performed.
The public model extract is not a full Qlib/ALSTM reproduction.

## Layout

- `src/quant_ts_lab/`: model, encoder, target transform, synthetic audit.
- `tests/`: independent contract checks; no optimizer or real data.
- `examples/`: small invented label cross section.
- `docs/architecture.svg`: the implemented model flow.

No repository-wide license has been assigned. Retained Qlib portions remain
subject to the MIT notice in `licenses/Qlib-MIT.txt`.
