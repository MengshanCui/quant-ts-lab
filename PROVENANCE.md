# Export provenance

Prepared from the author's local quantitative research platform on 2026-12-08.
Only the following own-module source whitelist was used:

- `quant_nextday/model_fused.py`: `FusedCNNLSTMEncoder` only.
- `quant_nextday/csrank_v2/model.py`: model classes, initialization contract,
  architecture manifest, and prediction output conversion. The full-platform
  configuration loader was deliberately omitted; the encoder import is local.
- `quant_nextday/dual_horizon/label2/targets.py`: `rank_complete_dates` only.

The public extraction adds packaging, offline examples, independent synthetic
checks, and an architecture diagram. The model version string is retained as a
source identifier; it does not certify any full-platform experiment here.
Qlib-derived design/formula provenance is recorded in `THIRD_PARTY_NOTICES.md`.
No real observations, private reports, cluster configuration, or model weights
are needed to run this extraction.
