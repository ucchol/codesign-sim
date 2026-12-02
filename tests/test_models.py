"""Exact parameter accounting against published counts and an independent PyTorch build."""
import pytest
import torch

from codesign.models import DLRMS, TRANSFORMERS, TransformerConfig
from codesign.validate.reference import ReferenceLM

# Published parameter counts (Hugging Face model cards / safetensors metadata).
PUBLISHED = {
    "llama3-8b": 8_030_261_248,
    "llama3-70b": 70_553_706_496,
    "mixtral-8x7b": 46_702_792_704,
}


@pytest.mark.parametrize("name,count", PUBLISHED.items())
def test_published_parameter_counts(name, count):
    assert TRANSFORMERS[name].param_count() == count


def test_mixtral_active_parameters():
    # 12.9B active parameters per token is the published figure for Mixtral 8x7B.
    assert TRANSFORMERS["mixtral-8x7b"].active_param_count() == 12_879_925_248


@pytest.mark.parametrize("cfg", [
    TransformerConfig("dense", 2, 128, 8, 2, 16, 352, 300),
    TransformerConfig("mha", 3, 96, 4, 4, 24, 256, 211),
    TransformerConfig("moe", 2, 64, 4, 2, 16, 128, 97, n_experts=4, top_k=2),
])
def test_parameter_count_matches_pytorch_module(cfg):
    m = ReferenceLM(cfg)
    assert sum(p.numel() for p in m.parameters()) == cfg.param_count()


def test_kv_cache_bytes_per_token():
    # 2 (K,V) x 80 layers x 8 KV heads x 128 dims x 2 bytes
    assert TRANSFORMERS["llama3-70b"].kv_bytes_per_token(2.0) == 327_680


def test_dlrm_tables():
    c = DLRMS["dlrm-dcnv2"]
    assert c.n_tables == 26
    assert c.interaction_dim == 26 * 128 + 128
    assert 40e9 < c.table_bytes(2.0).sum() < 60e9      # MLPerf DLRMv2 is described as ~50 GB
