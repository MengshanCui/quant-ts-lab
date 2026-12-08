"""Controlled CNN/LSTM interface and temporal-readout ablations.

The attention scorer and last-state/weighted-state concatenation are adapted
from Microsoft Qlib's MIT-licensed pytorch_alstm.py at commit
54355232463878d2eebb91fe0ee5fa7fa1f5976c. This is not an ALSTM reproduction:
the existing CNN, one-layer LSTM, external dropout, two heads, labels and
training protocol remain this project's own contracts.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
from typing import Any

import torch
from torch import nn

from .encoder import FusedCNNLSTMEncoder

MODEL_VERSION = "e24_h15_csrank_v2_ln_attention_v1"
VARIANTS = ("original", "layernorm", "attention", "combined")
EXTRA_INITIALIZATION_VERSION = "csrank-v2-extra-v1"
ATTENTION_DROPOUT = 0.0
LAYERNORM_EPS = 1e-5


def extra_initialization_seed(seed: int) -> int:
    """Stable CPU-only initialization stream; does not touch sampling RNGs."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Nonnegative integer seed required")
    key = f"{EXTRA_INITIALIZATION_VERSION}:{seed}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63)


def _validate_input(x: torch.Tensor) -> None:
    if (not isinstance(x, torch.Tensor) or x.ndim != 3 or tuple(x.shape[1:]) != (60, 5)
            or not len(x) or not torch.is_floating_point(x) or not torch.isfinite(x).all()):
        raise ValueError("Finite nonempty [N,60,5] input required")


class CSRankV2Encoder(FusedCNNLSTMEncoder):
    """Original encoder, optionally normalize the interface and pool time.

    The inherited parameter creation order is unchanged. LayerNorm has only
    deterministic ones/zeros affine initialization. Attention is installed
    after the legacy heads have consumed their original initialization RNG.
    """

    def __init__(self, variant: str, **kwargs: Any) -> None:
        if variant not in VARIANTS:
            raise ValueError("Unknown CSRank V2 variant")
        super().__init__(**kwargs)
        self.variant = variant
        self.interface_norm = (nn.LayerNorm(64, eps=LAYERNORM_EPS, elementwise_affine=True)
                               if variant in ("layernorm", "combined") else nn.Identity())
        self.attention: nn.Module | None = None

    def install_attention(self) -> None:
        if self.variant not in ("attention", "combined") or self.attention is not None:
            raise ValueError("Attention installation requires a new C/D encoder")
        # Copyright (c) Microsoft Corporation. MIT licensed Qlib attention design.
        self.attention = nn.Sequential(OrderedDict([
            ("att_fc_in", nn.Linear(64, 32)),
            ("att_dropout", nn.Dropout(ATTENTION_DROPOUT)),
            ("att_act", nn.Tanh()),
            ("att_fc_out", nn.Linear(32, 1, bias=False)),
            ("att_softmax", nn.Softmax(dim=1)),
        ]))

    def encode(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        _validate_input(x)
        pooled_cnn = self.cnn_front(x.transpose(1, 2))
        cnn_output = self.cnn_temporal(pooled_cnn)
        # [B,C,T] -> [B,T,C]. Only C=64 is normalized at each sample/time.
        temporal = self.interface_norm(cnn_output.transpose(1, 2))
        sequence, (hidden, cell) = self.lstm(temporal)
        last = sequence[:, -1]
        attention = weighted = None
        if self.variant in ("attention", "combined"):
            if self.attention is None:
                raise RuntimeError("Attention parameters were not initialized")
            attention = self.attention(sequence)
            weighted = torch.sum(sequence * attention, dim=1)
            # Qlib order is last state first, temporal weighted state second.
            shared_pre_dropout = torch.cat((last, weighted), dim=1)
        else:
            shared_pre_dropout = last
        shared = self.dropout(shared_pre_dropout)
        return {"pooled_cnn": pooled_cnn, "cnn_output": cnn_output,
                "lstm_input": temporal, "sequence": sequence, "hidden": hidden,
                "cell": cell, "last_hidden": last, "attention": attention,
                "pooled": weighted, "shared_pre_dropout": shared_pre_dropout,
                "shared": shared, "direction_features": pooled_cnn.flatten(start_dim=1)}

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        values = self.encode(x)
        return values["sequence"], values["shared"], values["direction_features"]


class CSRankV2CNNLSTM(nn.Module):
    model_version = MODEL_VERSION

    def __init__(self, variant: str = "original", seed: int = 17, features: int = 5,
                 hidden: int = 64, lookback: int = 60, dropout: float = .1) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("Unknown CSRank V2 variant")
        if (features, hidden, lookback, dropout) != (5, 64, 60, .1):
            raise ValueError("Only the unchanged 60x5 / hidden64 / dropout.1 backbone")
        self.variant = variant
        self.seed = seed
        self.extra_seed = extra_initialization_seed(seed)
        self.encoder = CSRankV2Encoder(variant, features=features, hidden=hidden,
                                      lookback=lookback, dropout=dropout)
        # Preserve the exact legacy construction/RNG order, including both heads.
        self.direction_head = nn.Linear(hidden, 1)
        self.return_head = nn.Linear(hidden, 1)
        self.head_dim = 64
        if variant in ("attention", "combined"):
            if self.direction_head.weight.device.type != "cpu":
                raise ValueError("Initialize on CPU before .to(device), as in the frozen protocol")
            # Restore the CPU global RNG on exit. A CPU Generator is used instead
            # of torch.manual_seed so CUDA global states are not touched either.
            with torch.random.fork_rng(devices=[]):
                stream = torch.Generator(device="cpu").manual_seed(self.extra_seed)
                torch.set_rng_state(stream.get_state())
                self.encoder.install_attention()
                self.direction_head = nn.Linear(128, 1)
                self.return_head = nn.Linear(128, 1)
            self.head_dim = 128

    def encode(self, x: torch.Tensor) -> dict[str, torch.Tensor | None]:
        return self.encoder.encode(x)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        values = self.encode(x)
        shared = values["shared"]
        return {"up_logit": self.direction_head(shared).squeeze(-1),
                "label2_score": self.return_head(shared).squeeze(-1)}

    def architecture_manifest(self) -> dict[str, Any]:
        attention_count = (sum(p.numel() for p in self.encoder.attention.parameters())
                           if self.encoder.attention is not None else 0)
        norm_count = sum(p.numel() for p in self.encoder.interface_norm.parameters())
        return {"model_version": MODEL_VERSION, "variant": self.variant,
                "input_shape": [60, 5], "lstm_sequence_shape": [30, 64],
                "rnn": "LSTM", "rnn_layers": 1, "readout_dim": self.head_dim,
                "layernorm_axis": "feature dimension of [B,T,64] independently for each B,T",
                "layernorm_eps": LAYERNORM_EPS if norm_count else None,
                "layernorm_affine": bool(norm_count), "layernorm_parameters": norm_count,
                "attention_parameters": attention_count,
                "attention_dropout": ATTENTION_DROPOUT if attention_count else None,
                "attention_axis": 1 if attention_count else None,
                "attention_network": "Linear64to32+bias,Dropout0,Tanh,Linear32to1-no-bias,Softmax-time" if attention_count else None,
                "concatenation_order": ["last_hidden", "attention_weighted_hidden"] if attention_count else ["last_hidden"],
                "shared_external_dropout": .1,
                "total_parameters": sum(p.numel() for p in self.parameters()),
                "shared_parameters": sum(p.numel() for p in self.encoder.parameters()),
                "direction_head_parameters": sum(p.numel() for p in self.direction_head.parameters()),
                "rank_head_parameters": sum(p.numel() for p in self.return_head.parameters()),
                "extra_initialization_version": EXTRA_INITIALIZATION_VERSION,
                "extra_initialization_seed": self.extra_seed if attention_count else None,
                "base_initialization": "Original creation order and global CPU RNG consumed exactly; A/B heads match, C/D use separately initialized 128-dimensional heads",
                "full_qlib_alstm_reproduction": False}


def prediction_outputs(outputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Keep uncalibrated probability and dimensionless CSRank score separate."""
    logit, score = outputs["up_logit"], outputs["label2_score"]
    if (logit.ndim != 1 or score.shape != logit.shape or not len(logit)
            or not torch.isfinite(logit).all() or not torch.isfinite(score).all()):
        raise ValueError("Finite aligned head outputs required")
    return {"p_up": torch.sigmoid(logit), "pred_rank_score": score.to(torch.float64)}
