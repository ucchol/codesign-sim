"""LLM serving model: prefill, decode, memory feasibility and throughput.

Serving model. A replica of ``tp * pp`` devices serves a batch of ``batch``
requests, each with ``prompt`` input tokens and ``gen`` output tokens.

    TTFT        prefill of a single request (requests arrive one by one)
    TPOT        one decode step for the whole batch at the mean context length
    throughput  batch * gen / (prefill(batch) + gen * TPOT), output tokens per second

With pipeline parallelism the batch is split into ``pp`` micro batches that
occupy the ``pp`` stages in turn, so TPOT = pp * (stage time of one micro batch).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from . import comm
from .hardware import DTYPE_BYTES
from .models import TransformerConfig
from .ops import forward_ops, time_ops, weight_bytes_per_device, weight_residency


def _f(x):
    return np.asarray(x, dtype=float)


@dataclass
class StepResult:
    time: Any          # latency through all stages
    stage_time: Any    # time of the slowest stage (the last one, which also runs the head)
    breakdown: dict
    hbm_bytes: Any
    flops: Any


def step(m: TransformerConfig, hw, *, batch, new_tokens, past, tp=1, ep=1, pp=1,
         wq="bf16", kvq="bf16", causal_skip=True) -> StepResult:
    """Latency of one forward step for a batch through all ``pp`` stages in sequence."""
    if np.ndim(ep) != 0:
        raise ValueError("ep must be a scalar (enumerate expert parallel modes outside)")
    wb, kvb = DTYPE_BYTES[wq], DTYPE_BYTES[kvq]
    fp8 = wq == "fp8"
    pp = _f(pp)
    layers = m.n_layers / pp
    ops = forward_ops(m, batch=batch, new_tokens=new_tokens, past=past, tp=tp, ep=ep,
                      w_bytes=wb, kv_bytes=kvb, fp8_compute=fp8, causal_skip=causal_skip,
                      layers=layers, lm_head_tokens=batch if not (m.is_moe and ep > 1) else _f(batch) / ep)
    wdev = weight_bytes_per_device(m, tp=tp, ep=ep, pp=pp, w_bytes=wb)
    wres = weight_residency(hw, wdev)
    head_names = ("embedding", "lm_head")
    layer_ops = [o for o in ops if o.name not in head_names]
    head_ops = [o for o in ops if o.name in head_names]
    t_layers, bd, hbm_l, fl_l = time_ops(layer_ops, hw, w_resident=wres)
    t_head, bd_h, hbm_h, fl_h = time_ops(head_ops, hw, w_resident=wres)
    bw, alpha = comm.group_link(hw, pp, stride=tp)
    act = _f(batch) * _f(new_tokens) * m.d_model * 2.0
    hop = comm.p2p_time(act, bw, alpha, active=pp > 1)
    # Every stage holds L/pp layers. The last stage also runs the head.
    total = pp * t_layers + t_head + (pp - 1) * hop
    stage_time = t_layers + t_head + np.where(pp > 1, hop, 0.0)
    bd = {k: v * pp for k, v in bd.items()}
    bd.update(bd_h)
    bd["pp_p2p"] = (pp - 1) * hop
    return StepResult(total, stage_time, bd, hbm_l * pp + hbm_h, fl_l * pp + fl_h)


def memory_per_device(m: TransformerConfig, *, batch, max_ctx, tp=1, ep=1, pp=1,
                      wq="bf16", kvq="bf16", prefill_tokens=0):
    wb, kvb = DTYPE_BYTES[wq], DTYPE_BYTES[kvq]
    t, pp = _f(tp), _f(pp)
    weights = weight_bytes_per_device(m, tp=tp, ep=ep, pp=pp, w_bytes=wb)
    if m.is_moe and ep > 1:
        kv_t, seqs = m.n_kv_heads, _f(batch) / ep
    else:
        kv_t, seqs = np.ceil(m.n_kv_heads / t), _f(batch)
    kv = seqs * _f(max_ctx) * 2 * (m.n_layers / pp) * kv_t * m.head_dim * kvb
    # Peak transient activations during prefill: a few buffers of width max(d, ffn/t).
    width = np.maximum(m.d_model, m.ffn_dim / t)
    act = 4.0 * _f(prefill_tokens) * width * 2.0
    return weights + kv + act, {"weights": weights, "kv_cache": kv, "activations": act}


def serve(m: TransformerConfig, hw, *, batch, prompt=2048, gen=512, tp=1, ep=1, pp=1,
          wq="bf16", kvq="bf16", mem_headroom=0.92) -> dict:
    """End to end serving metrics for one replica. Every argument except ``ep`` may be an array."""
    B = _f(batch)
    pf_b = step(m, hw, batch=B, new_tokens=prompt, past=0, tp=tp, ep=ep, pp=pp, wq=wq, kvq=kvq)
    pf_1 = step(m, hw, batch=1.0, new_tokens=prompt, past=0, tp=tp, ep=ep, pp=pp, wq=wq, kvq=kvq)
    mean_ctx = _f(prompt) + _f(gen) / 2.0
    pp_ = _f(pp)
    # Steady state decode: pp micro batches of B/pp rotate through the pp stages, so one
    # token for every sequence takes pp slots of the slowest stage.
    dec = step(m, hw, batch=B / pp_, new_tokens=1, past=mean_ctx, tp=tp, ep=ep, pp=pp, wq=wq, kvq=kvq)
    tpot = pp_ * dec.stage_time
    devices = _f(tp) * pp_
    total_time = pf_b.time + _f(gen) * tpot
    tput = B * _f(gen) / total_time
    mem, mem_bd = memory_per_device(m, batch=B, max_ctx=_f(prompt) + _f(gen), tp=tp, ep=ep, pp=pp,
                                    wq=wq, kvq=kvq, prefill_tokens=_f(prompt) * B / pp_)
    fits = mem <= mem_headroom * hw.hbm_bytes
    # Achieved rates for the power model.
    flops_rate = (pf_b.flops + _f(gen) * pp_ * dec.flops) / total_time / devices
    hbm_rate = (pf_b.hbm_bytes + _f(gen) * pp_ * dec.hbm_bytes) / total_time / devices
    shape = np.broadcast_shapes(np.shape(tput), np.shape(mem), np.shape(pf_1.time), np.shape(hw.hbm_bytes))
    b = lambda x: np.broadcast_to(x, shape)
    return {
        "ttft_s": b(pf_1.time),
        "tpot_s": b(tpot),
        "throughput_tok_s": b(tput),
        "throughput_per_device": b(tput / devices),
        "devices": devices,
        "memory_bytes": b(mem),
        "memory_breakdown": mem_bd,
        "fits": b(fits),
        "decode_breakdown": dec.breakdown,
        "prefill_breakdown": pf_b.breakdown,
        "flops_rate": flops_rate,
        "hbm_rate": hbm_rate,
    }
