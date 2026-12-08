# Verification record

Executed on 2026-12-08 using Python 3.12.7; PyTorch 2.5.1; NumPy 1.26.4; pandas 2.2.3.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m quant_ts_lab.demo
```

- Unit/contract suite: **8 passed**, exit status 0.
- Synthetic demonstration: exit status 0.
- Training, market/news database reads, model downloads, and real news requests: none.
- SVG is an implementation diagram, not an empirical performance plot.

Shapes and exact parameter counts for all four variants; temporal attention normalization and readout order; shared-backbone/RNG parity; sample independence in evaluation; finite input/output contracts; complete-date label ties; unknown/degenerate labels; raw-return direction semantics; rejection of incomplete/date-role violations.

See `docs/test-output.txt` for actual successful test output and
`docs/demo-output.json` for actual demonstration output. The recorded environment
versions are pinned in `requirements.txt`; broader package metadata ranges do not
constitute evidence of testing every dependency version.

The checks establish these small implementation contracts only. They do not
validate predictive power, live provider interoperability, global news recall,
point-in-time market windows, a full research reproduction, or production readiness.
