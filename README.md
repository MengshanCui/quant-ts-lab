# MarketRank Lab

**Controlled CNN–LSTM experiments for stock ranking.**

MarketRank Lab explores two connected questions: **how should a sequence model summarize a stock's recent history, and how should its performance be compared with other stocks on the same date?** It provides four PyTorch model variants, separate direction and ranking outputs, and a target-building function that preserves the meaning of a complete daily cross section.

For example, a stock can rise by 1% and still rank below stocks that rise by 2%. The model's direction output and relative-ranking output represent those different questions explicitly.

This repository publishes the model and label-construction components of a larger personal quantitative research project. Its runnable examples use synthetic inputs; training runs and market-performance results are outside this public release.

## What this project demonstrates

- **Controlled model comparisons.** Compare a baseline CNN–LSTM with LayerNorm, temporal attention, and their combination while preserving shared-backbone initialization under the same global seed.
- **Two prediction objectives.** Separate heads represent upward direction and relative ranking; their outputs are not interpreted as forecast returns.
- **Inspectable representations.** Access convolutional features, LSTM states, attention weights, and final representations to investigate how predictions are formed.
- **Date-level targets.** Handle ties, unknown outcomes, and cross sections without meaningful relative ordering explicitly.
- **Reproducible checks.** Synthetic examples and committed tests document shapes, parameter counts, initialization, and label semantics.

## Model design

Every variant accepts a tensor shaped **`[batch, 60, 5]`**: 60 time steps and five numeric features per step. The common encoder applies two temporal convolutions, max pooling, and a single-layer LSTM. Pooling reduces the sequence to 30 steps with 64 hidden features.

![Implemented CNN–LSTM model structure](docs/architecture.png)

| Variant | Change being examined | Representation used by the heads | Parameters |
| --- | --- | --- | ---: |
| `original` | Baseline CNN–LSTM | Last LSTM state, 64 dimensions | 46,786 |
| `layernorm` | Normalize the CNN-to-LSTM interface independently at each sample and time step | Last LSTM state, 64 dimensions | 46,914 |
| `attention` | Learn weights over the LSTM sequence | Last state + attention-weighted state, 128 dimensions | 49,026 |
| `combined` | Apply both normalization and temporal attention | Last state + attention-weighted state, 128 dimensions | 49,154 |

LayerNorm and attention change different parts of the model: the former changes the scale of the features entering the LSTM, while the latter changes how its sequence of hidden states is read. Keeping them as separate variants makes these design choices easier to examine.

Attention parameters and expanded heads use an isolated CPU random-number stream that preserves the common backbone's initialization. An architecture manifest exposes dimensions, parameter counts, and initialization choices.

See [the model](src/quant_ts_lab/model.py) and [the common encoder](src/quant_ts_lab/encoder.py).

## Why direction and rank are separate

The included [synthetic label example](examples/synthetic_labels.csv) contains one date with the following outcomes:

| Example | Observed return | Upward-direction label | Relative ranking target |
| --- | ---: | ---: | --- |
| A | +1% | 1 | Lower than B and C |
| B | +2% | 1 | Tied with C |
| C | +2% | 1 | Tied with B |
| D | Unknown | Unknown | Unknown |

All three known outcomes are positive. A nevertheless receives a negative normalized ranking target because its return is below the others. This is why a ranking score should not be interpreted as either a return percentage or the sign of a price move.

`rank_complete_dates` uses average ranks for ties and the Qlib-derived normalization `3.46 × (rank_pct − 0.5)`. Unknown outcomes remain unknown; a date with fewer than two known candidates or no distinct returns does not acquire an artificial relative-order target. Raw returns and direction labels are preserved.

The caller supplies the complete eligible candidate set for each date and role and is responsible for label maturity. The function requires that completeness to be explicitly declared, but cannot independently establish it. These targets belong in supervised label preparation, not input features or shuffled minibatch preprocessing. Final-test roles are rejected by this public helper.

See [the target implementation](src/quant_ts_lab/targets.py).

## Run the public demo

Requires Python 3.10 or later. From a clone of this repository:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m quant_ts_lab.demo
PYTHONPATH=src python -m unittest discover -s tests -v
```

The demo creates four synthetic samples and runs all four variants in evaluation mode without gradients. Its JSON report includes each model's parameter count, output shapes, readout dimension, and attention-weight sums. The expected output is available in [docs/demo-output.json](docs/demo-output.json).

To inspect one model directly:

```python
import torch
from quant_ts_lab.model import CSRankV2CNNLSTM, prediction_outputs

torch.manual_seed(17)
model = CSRankV2CNNLSTM("combined", seed=17).eval()
x = torch.randn(4, 60, 5)  # Synthetic numeric features.

with torch.no_grad():
    outputs = prediction_outputs(model(x))
    details = model.encode(x)

print(outputs["p_up"].shape)              # torch.Size([4])
print(outputs["pred_rank_score"].shape)  # torch.Size([4])
print(details["attention"].shape)        # torch.Size([4, 30, 1])
print(model.architecture_manifest())
```

Run this snippet with `src` on `PYTHONPATH`, as in the commands above. These freshly initialized models are used to inspect the implementation; their outputs are not trained predictions.

## Recorded verification

The committed [verification record](VERIFICATION.md), dated 2026-12-08, reports **8 passing tests** using Python 3.12.7, PyTorch 2.5.1, NumPy 1.26.4, and pandas 2.2.3. Checks cover output shapes, parameter counts, attention normalization, readout order, initialization parity, sample independence, and ranking-label semantics.

See [test output](docs/test-output.txt) and [test code](tests/test_core.py). These checks establish implementation behavior; the repository does not include a training loop, learned weights, calibrated probabilities, market-data splits, or backtest results. It also leaves feature definitions and point-in-time feature-window construction to the parent project.

## Provenance and attribution

The public extraction comes from the author's own quantitative research platform; [PROVENANCE.md](PROVENANCE.md) identifies the exported components. The temporal attention design and ranking normalization adapt specific MIT-licensed Microsoft Qlib portions, documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This model retains its own CNN, LSTM configuration, and two-head interface and is not a full Qlib ALSTM reproduction.

No repository-wide license has been assigned to the original contributions. The adapted Qlib portions retain the notice in [licenses/Qlib-MIT.txt](licenses/Qlib-MIT.txt).
