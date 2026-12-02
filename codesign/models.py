"""Workload descriptions: decoder only transformers (dense and MoE) and DLRM.

Parameter counts are exact (they are checked against the published counts of
Llama 3 8B, Llama 3 70B and Mixtral 8x7B in ``tests/test_models.py``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class TransformerConfig:
    name: str
    n_layers: int
    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    ffn_dim: int
    vocab: int
    n_experts: int = 0          # 0 means a dense MLP
    top_k: int = 0
    tied_embeddings: bool = False

    @property
    def is_moe(self) -> bool:
        return self.n_experts > 0

    # ---- parameter accounting -----------------------------------------------------------
    @property
    def attn_params(self) -> int:
        d, h, kv, dh = self.d_model, self.n_heads, self.n_kv_heads, self.head_dim
        return d * h * dh + 2 * d * kv * dh + h * dh * d

    @property
    def expert_params(self) -> int:
        """One gated (SwiGLU) MLP: gate, up and down projections."""
        return 3 * self.d_model * self.ffn_dim

    @property
    def mlp_params(self) -> int:
        if self.is_moe:
            return self.n_experts * self.expert_params + self.d_model * self.n_experts  # + router
        return self.expert_params

    @property
    def active_mlp_params(self) -> int:
        if self.is_moe:
            return self.top_k * self.expert_params + self.d_model * self.n_experts
        return self.expert_params

    @property
    def norm_params(self) -> int:
        return 2 * self.d_model

    @property
    def layer_params(self) -> int:
        return self.attn_params + self.mlp_params + self.norm_params

    @property
    def embedding_params(self) -> int:
        return self.vocab * self.d_model * (1 if self.tied_embeddings else 2)

    def param_count(self) -> int:
        return self.n_layers * self.layer_params + self.embedding_params + self.d_model

    def active_param_count(self) -> int:
        per_layer = self.attn_params + self.active_mlp_params + self.norm_params
        return self.n_layers * per_layer + self.embedding_params + self.d_model

    def kv_bytes_per_token(self, kv_bytes: float = 2.0) -> float:
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * kv_bytes


TRANSFORMERS: dict[str, TransformerConfig] = {
    "llama3-8b": TransformerConfig("llama3-8b", 32, 4096, 32, 8, 128, 14336, 128256),
    "llama3-70b": TransformerConfig("llama3-70b", 80, 8192, 64, 8, 128, 28672, 128256),
    "llama3.1-405b": TransformerConfig("llama3.1-405b", 126, 16384, 128, 8, 128, 53248, 128256),
    "mixtral-8x7b": TransformerConfig("mixtral-8x7b", 32, 4096, 32, 8, 128, 14336, 32000,
                                      n_experts=8, top_k=2),
    # Small model used for measured validation on CPU and on a Colab GPU.
    "tiny-llama": TransformerConfig("tiny-llama", 4, 1024, 16, 4, 64, 2816, 8192),
}


@dataclass(frozen=True)
class DLRMConfig:
    """A DLRM with DCNv2 style low rank cross layers.

    Table row counts follow the Criteo Terabyte tables used by MLPerf DLRM
    (rows capped at 40M). Pooling factors follow a power law profile with a
    mean of about 8 lookups per table per sample (an assumption, see docs).
    """
    name: str
    table_rows: tuple
    pooling: tuple
    emb_dim: int = 128
    dense_features: int = 13
    bottom_mlp: tuple = (512, 256, 128)
    top_mlp: tuple = (1024, 1024, 512, 256, 1)
    cross_layers: int = 3
    cross_rank: int = 512
    zipf_alpha: float = 1.05     # access skew used for on chip caching of hot rows

    @property
    def n_tables(self) -> int:
        return len(self.table_rows)

    @property
    def rows(self) -> np.ndarray:
        return np.asarray(self.table_rows, dtype=float)

    @property
    def pool(self) -> np.ndarray:
        return np.asarray(self.pooling, dtype=float)

    @property
    def interaction_dim(self) -> int:
        return self.n_tables * self.emb_dim + self.bottom_mlp[-1]

    def dense_flops_per_sample(self) -> float:
        f = 0.0
        prev = self.dense_features
        for w in self.bottom_mlp:
            f += 2 * prev * w
            prev = w
        F = self.interaction_dim
        f += self.cross_layers * 2 * (2 * F * self.cross_rank)   # low rank W = U V^T
        prev = F
        for w in self.top_mlp:
            f += 2 * prev * w
            prev = w
        return f

    def dense_params(self) -> float:
        p = 0.0
        prev = self.dense_features
        for w in self.bottom_mlp:
            p += prev * w + w
            prev = w
        F = self.interaction_dim
        p += self.cross_layers * (2 * F * self.cross_rank + F)
        prev = F
        for w in self.top_mlp:
            p += prev * w + w
            prev = w
        return p

    def table_bytes(self, elem_bytes: float) -> np.ndarray:
        return self.rows * self.emb_dim * elem_bytes


_CRITEO_TB_ROWS = (40_000_000, 40_000_000, 40_000_000, 40_000_000, 40_000_000, 3_067_956,
                   590_152, 405_282, 39_060, 20_265, 17_295, 12_973, 11_938, 7_424, 7_122,
                   2_209, 1_543, 976, 155, 108, 63, 36, 14, 10, 4, 3)
# Power law pooling profile (largest tables are looked up most often), mean ~ 8.
_POOLING = (100, 27, 12, 10, 9, 8, 7, 6, 6, 5, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)

DLRMS: dict[str, DLRMConfig] = {
    "dlrm-dcnv2": DLRMConfig("dlrm-dcnv2", _CRITEO_TB_ROWS, _POOLING),
}


def get(name: str):
    if name in TRANSFORMERS:
        return TRANSFORMERS[name]
    if name in DLRMS:
        return DLRMS[name]
    raise KeyError(f"unknown model {name!r}")
