"""Analytical FLOPs must equal what torch.utils.flop_counter sees on an independent model."""
import numpy as np
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from codesign.models import TransformerConfig
from codesign.ops import forward_ops, matmul_flops
from codesign.validate.reference import ReferenceLM

CFGS = [
    TransformerConfig("gqa", 2, 256, 8, 2, 32, 704, 1000),
    TransformerConfig("mha", 3, 192, 6, 6, 32, 512, 777),
    TransformerConfig("mqa", 2, 128, 4, 1, 32, 384, 500),
    TransformerConfig("moe", 2, 128, 4, 4, 32, 256, 500, n_experts=4, top_k=2),
]


def _count(fn):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


@pytest.mark.parametrize("cfg", CFGS, ids=lambda c: c.name)
@pytest.mark.parametrize("B,S", [(1, 1), (3, 17), (2, 64)])
def test_prefill_flops_exact(cfg, B, S):
    torch.manual_seed(0)
    m = ReferenceLM(cfg, explicit_attention=True).eval()
    tok = torch.randint(0, cfg.vocab, (B, S))
    measured = _count(lambda: m(tok))
    model = matmul_flops(forward_ops(cfg, batch=B, new_tokens=S, past=0, causal_skip=False,
                                     lm_head_tokens=B * S))
    assert measured == model


@pytest.mark.parametrize("cfg", CFGS, ids=lambda c: c.name)
@pytest.mark.parametrize("B,P", [(1, 5), (4, 33)])
def test_decode_flops_exact(cfg, B, P):
    torch.manual_seed(1)
    m = ReferenceLM(cfg, explicit_attention=True).eval()
    cache = m.new_cache()
    with torch.no_grad():
        m(torch.randint(0, cfg.vocab, (B, P)), cache=cache)
    step = torch.randint(0, cfg.vocab, (B, 1))
    measured = _count(lambda: m(step, cache=cache, start=P))
    model = matmul_flops(forward_ops(cfg, batch=B, new_tokens=1, past=P, causal_skip=False, lm_head_tokens=B))
    assert measured == model


@pytest.mark.parametrize("t", [1, 2, 4])
def test_tensor_parallel_shards_sum_to_whole(t):
    cfg = TransformerConfig("tp", 2, 256, 8, 4, 32, 768, 1024)
    whole = matmul_flops(forward_ops(cfg, batch=2, new_tokens=9, past=3, tp=1))
    shard = matmul_flops(forward_ops(cfg, batch=2, new_tokens=9, past=3, tp=t))
    assert np.isclose(shard * t, whole, rtol=1e-12)


def test_kv_heads_replicate_when_tp_exceeds_them():
    cfg = TransformerConfig("rep", 1, 256, 8, 2, 32, 768, 1024)
    f4 = matmul_flops(forward_ops(cfg, batch=1, new_tokens=1, past=0, tp=4))
    f1 = matmul_flops(forward_ops(cfg, batch=1, new_tokens=1, past=0, tp=1))
    assert f4 * 4 > f1      # replicated K and V projections cost extra work
