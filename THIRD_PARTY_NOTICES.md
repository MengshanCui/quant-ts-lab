# Third-party notices

The temporal attention scorer and concatenation of the last state with an
attention-weighted state in `src/quant_ts_lab/model.py` are adapted from
[Microsoft Qlib, pytorch_alstm.py](https://github.com/microsoft/qlib/blob/54355232463878d2eebb91fe0ee5fa7fa1f5976c/qlib/contrib/model/pytorch_alstm.py).
The `3.46 * (rank_pct - 0.5)` target convention follows Qlib's CSRankNorm in
[processor.py](https://github.com/microsoft/qlib/blob/54355232463878d2eebb91fe0ee5fa7fa1f5976c/qlib/data/dataset/processor.py).
Pinned source revision: `54355232463878d2eebb91fe0ee5fa7fa1f5976c`.

Copyright (c) Microsoft Corporation. These adapted portions are MIT licensed;
the complete required notice is retained in `licenses/Qlib-MIT.txt`.
No Qlib vendor tree, pretrained weights, or Qlib market data is included.
This is not a full ALSTM or Qlib benchmark reproduction.

PyTorch, NumPy, pandas, and packaging tools are separately distributed
third-party dependencies governed by their respective licenses. No repository-wide
license is assigned here; the owner can select a license for original contributions
without replacing the notice or terms for the adapted Qlib portions.
