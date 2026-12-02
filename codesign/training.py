"""3D parallel (TP x PP x DP) training step model with ZeRO-1 and activation recompute.

Layout follows Megatron and the Llama 3 training stack: TP innermost (stride 1),
then PP (stride tp), then DP (stride tp * pp). Groups whose span exceeds a
scale-up domain run over the scale-out network.

Step time
    (m + (pp-1)/v) * (t_fwd + t_bwd + t_recompute)       interleaved 1F1B schedule
  + p2p activation and gradient hand offs
  + (1 - overlap) * t_dp                                   exposed gradient reduce-scatter/all-gather
  + t_optimizer                                            memory bound Adam update of the local shard

MFU uses the PaLM convention: model FLOPs are 3x the forward matmul FLOPs with
attention counted without causal skipping, divided by the dense BF16 peak.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import comm
from .hardware import DTYPE_BYTES
from .models import TransformerConfig
from .ops import forward_ops, matmul_flops, time_ops, weight_bytes_per_device


def _f(x):
    return np.asarray(x, dtype=float)


def _scaled(ops, flop_mult, byte_mult):
    out = []
    for o in ops:
        if o.kind == "comm":
            out.append(o)
        else:
            mult = flop_mult * (1.25 if o.kind == "attn" else 1.0)   # FlashAttention bwd is 2.5x fwd
            out.append(replace(o, flops=_f(o.flops) * mult,
                               w_bytes=_f(o.w_bytes) * byte_mult, io_bytes=_f(o.io_bytes) * byte_mult))
    return out


def model_flops_per_token(m: TransformerConfig, seq) -> np.ndarray:
    ops = forward_ops(m, batch=1, new_tokens=seq, past=0, causal_skip=False,
                      lm_head_tokens=_f(seq))
    return 3.0 * matmul_flops(ops) / _f(seq)


def train_step(m: TransformerConfig, hw, *, seq, global_batch, tp=1, pp=1, dp=1, mbs=1, vpp=1,
               recompute="none", dp_overlap=0.9, grad_bytes=2.0, wq="bf16") -> dict:
    t, p, d_, b, v = _f(tp), _f(pp), _f(dp), _f(mbs), _f(vpp)
    n_mb = _f(global_batch) / (d_ * b)
    wb = DTYPE_BYTES[wq]
    layers = m.n_layers / p
    fwd = forward_ops(m, batch=b, new_tokens=seq, past=0, tp=tp, w_bytes=wb,
                      fp8_compute=(wq == "fp8"), layers=layers, lm_head_tokens=b * _f(seq))
    for o in fwd:   # PP is outside TP: TP groups never leave the node when tp <= domain
        o.stride = 1.0
    bwd = _scaled(fwd, 2.0, 2.0)
    t_f, bd_f, _, fl_f = time_ops(fwd, hw)
    t_b, bd_b, _, fl_b = time_ops(bwd, hw)
    if recompute == "full":
        t_r = t_f
    elif recompute == "selective":
        t_r = bd_f.get("attention", 0.0)
    elif recompute == "none":
        t_r = 0.0 * t_f
    else:
        raise ValueError(recompute)
    t_mb = t_f + t_b + t_r
    comm_mb = sum(bd_f.get(k, 0.0) + bd_b.get(k, 0.0) for k in ("attn_allreduce", "mlp_allreduce"))

    bw_pp, a_pp = comm.group_link(hw, p, stride=t)
    act = b * _f(seq) * m.d_model * 2.0 / t
    hop = comm.p2p_time(act, bw_pp, a_pp, active=p > 1)
    slots = n_mb + (p - 1) / v
    t_pipe = slots * (t_mb + 2.0 * v * hop * (p > 1))
    bubble = (p - 1) / v * t_mb

    params_dev = weight_bytes_per_device(m, tp=tp, pp=pp, w_bytes=1.0)
    bw_dp, a_dp = comm.group_link(hw, d_, stride=t * p)
    t_dp = 2.0 * comm.reducescatter_time(params_dev * grad_bytes, d_, bw_dp, a_dp)  # RS grads + AG params
    exposed_dp = (1.0 - dp_overlap) * t_dp
    t_opt = 32.0 * params_dev / d_ / (hw.hbm_bw * np.asarray(hw.mem_eff, float))
    step_time = t_pipe + exposed_dp + t_opt

    tokens = _f(global_batch) * _f(seq)
    n_dev = t * p * d_
    mf = model_flops_per_token(m, seq) * tokens
    mfu = mf / (step_time * n_dev * hw.flops)

    # Memory: bf16 weights, fp32 main grads, ZeRO-1 sharded fp32 master + Adam moments.
    weights = params_dev * wb
    grads = params_dev * 4.0
    optim = params_dev * 12.0 / d_
    h, kv, dh, f = m.n_heads, m.n_kv_heads, m.head_dim, m.ffn_dim
    act_tok_layer = 2.0 * (4 * m.d_model + (2 * h + 2 * kv) * dh + 3 * f) / t
    if recompute == "full":
        act_tok_layer = 2.0 * m.d_model / t
    in_flight_layers = m.n_layers * (1.0 + (p - 1) / (p * v))
    acts = in_flight_layers * b * _f(seq) * act_tok_layer
    mem = weights + grads + optim + acts
    return {
        "step_time_s": step_time,
        "mfu": mfu,
        "tokens_per_s_per_device": tokens / step_time / n_dev,
        "tflops_per_device": mf / step_time / n_dev / 1e12,
        "devices": n_dev,
        "memory_bytes": mem,
        "fits": mem <= 0.92 * hw.hbm_bytes,
        "breakdown": {
            "compute": n_mb * (t_mb - comm_mb),
            "tp_comm": n_mb * comm_mb,
            "pp_bubble": bubble,
            "pp_p2p": slots * 2.0 * v * hop * (p > 1),
            "dp_exposed": exposed_dp,
            "optimizer": t_opt,
        },
        "memory_breakdown": {"weights": weights, "grads": grads, "optimizer": optim, "activations": acts},
        "hw_flops_per_step": (fl_f + fl_b) * n_mb * n_dev,
    }
