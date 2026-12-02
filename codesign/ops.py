"""Operator level cost model of a decoder only transformer, and a roofline timer.

Each operator carries its FLOPs, the weight bytes it reads, the other memory
traffic it causes (activations, KV cache) and, for communication operators, the
collective it performs. All quantities broadcast, so batch size, tensor parallel
degree, quantisation and hardware can each be arrays.

Conventions
    B   sequences in the batch on this replica
    S   new tokens per sequence in this step (prompt length for prefill, 1 for decode)
    P   tokens already in the KV cache
    t   tensor parallel degree, heads and FFN columns are split t ways (Megatron)
    e   expert parallel degree for MoE (attention then runs data parallel in the group)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from . import comm
from .models import TransformerConfig


@dataclass
class Op:
    name: str
    kind: str                 # gemm | attn | vector | comm
    flops: Any = 0.0
    w_bytes: Any = 0.0        # weight bytes, eligible for SRAM residency
    io_bytes: Any = 0.0       # other memory traffic
    count: Any = 1.0          # occurrences per forward pass
    mnk: tuple | None = None  # GEMM shape, used for the tiling traffic term
    collective: str = ""      # allreduce | alltoall | p2p
    comm_bytes: Any = 0.0
    group: Any = 1.0
    stride: Any = 1.0
    fp8: Any = False          # GEMM runs on FP8 tensor cores


def _f(x):
    return np.asarray(x, dtype=float)


def forward_ops(m: TransformerConfig, *, batch, new_tokens, past=0, tp=1, ep=1,
                w_bytes=2.0, a_bytes=2.0, kv_bytes=2.0, fp8_compute=False,
                causal_skip=True, lm_head_tokens=None, layers=None) -> list[Op]:
    """Operators for one forward pass over ``layers`` layers on one device."""
    B, S, P = _f(batch), _f(new_tokens), _f(past)
    t, e = _f(tp), _f(ep)
    wb, ab, kvb = _f(w_bytes), _f(a_bytes), _f(kv_bytes)
    L = m.n_layers if layers is None else layers
    d, dh, f, V = m.d_model, m.head_dim, m.ffn_dim, m.vocab

    # Attention is tensor parallel over t, except in MoE expert parallel mode where the
    # group runs attention data parallel (each device holds B/e sequences, full heads).
    moe_ep = m.is_moe and np.any(e > 1)
    if moe_ep:
        t_att = np.ones_like(t)
        B_att = B / e
    else:
        t_att = t
        B_att = B
    T = B_att * S                                   # tokens processed by this device's attention
    h_t = m.n_heads / t_att
    kv_t = np.ceil(m.n_kv_heads / t_att)            # KV heads are replicated when t > n_kv_heads
    qkv_cols = (h_t + 2 * kv_t) * dh

    ops: list[Op] = []
    ops.append(Op("norm_in", "vector", flops=8 * T * d, io_bytes=2 * T * d * ab, count=L))
    ops.append(Op("qkv_proj", "gemm", flops=2 * T * d * qkv_cols, w_bytes=d * qkv_cols * wb,
                  io_bytes=T * d * ab + T * qkv_cols * ab, count=L, mnk=(T, qkv_cols, d), fp8=fp8_compute))
    ops.append(Op("rope_kv_write", "vector", flops=6 * T * (h_t + kv_t) * dh,
                  io_bytes=2 * T * (h_t + kv_t) * dh * ab + T * 2 * kv_t * dh * kvb, count=L))
    c_eff = P + ((S + 1) / 2 if causal_skip else S)
    ops.append(Op("attention", "attn", flops=4 * B_att * S * c_eff * h_t * dh,
                  io_bytes=B_att * (P + S) * 2 * kv_t * dh * kvb + 2 * T * h_t * dh * ab, count=L))
    ops.append(Op("o_proj", "gemm", flops=2 * T * h_t * dh * d, w_bytes=h_t * dh * d * wb,
                  io_bytes=T * h_t * dh * ab + T * d * ab, count=L, mnk=(T, d, h_t * dh), fp8=fp8_compute))
    ops.append(Op("attn_allreduce", "comm", collective="allreduce", comm_bytes=T * d * ab,
                  group=t_att, count=L))
    ops.append(Op("residual_norm", "vector", flops=8 * T * d, io_bytes=4 * T * d * ab, count=L))

    if not m.is_moe:
        f_t = f / t
        ops.append(Op("gate_up_proj", "gemm", flops=2 * T * d * 2 * f_t, w_bytes=2 * d * f_t * wb,
                      io_bytes=T * d * ab + 2 * T * f_t * ab, count=L, mnk=(T, 2 * f_t, d), fp8=fp8_compute))
        ops.append(Op("swiglu", "vector", flops=5 * T * f_t, io_bytes=3 * T * f_t * ab, count=L))
        ops.append(Op("down_proj", "gemm", flops=2 * T * f_t * d, w_bytes=f_t * d * wb,
                      io_bytes=T * f_t * ab + T * d * ab, count=L, mnk=(T, d, f_t), fp8=fp8_compute))
        ops.append(Op("mlp_allreduce", "comm", collective="allreduce", comm_bytes=T * d * ab,
                      group=t, count=L))
    else:
        E, k = m.n_experts, m.top_k
        ops.append(Op("router", "gemm", flops=2 * T * d * E, w_bytes=d * E * wb,
                      io_bytes=T * d * ab, count=L, mnk=(T, E, d)))
        T_glob = B * S                                       # tokens routed across the group
        p_touch = 1.0 - (1.0 - k / E) ** T_glob              # P(expert receives >= 1 token)
        if moe_ep:
            experts_dev, split = E / e, 1.0
            tok_dev = T_glob * k / e                         # balanced routing
        else:
            experts_dev, split = E, t
            tok_dev = T_glob * k
        f_s = f / split
        w_touch = experts_dev * p_touch * 3 * d * f_s * wb
        ops.append(Op("experts", "gemm", flops=2 * tok_dev * 3 * d * f_s, w_bytes=w_touch,
                      io_bytes=tok_dev * (2 * d + 3 * f_s) * ab, count=L,
                      mnk=(tok_dev / np.maximum(experts_dev * p_touch, 1.0), 3 * f_s, d), fp8=fp8_compute))
        if moe_ep:
            ops.append(Op("moe_alltoall", "comm", collective="alltoall",
                          comm_bytes=2 * (T_glob / e) * k * d * ab, group=e, count=L))
        else:
            ops.append(Op("mlp_allreduce", "comm", collective="allreduce", comm_bytes=T * d * ab,
                          group=t, count=L))
    ops.append(Op("residual", "vector", flops=T * d, io_bytes=3 * T * d * ab, count=L))

    # Model head and embedding run once per forward pass (outside the layer loop).
    if layers is None or lm_head_tokens is not None:
        n_out = B_att if lm_head_tokens is None else _f(lm_head_tokens)
        v_t = V / t_att
        ops.append(Op("embedding", "vector", io_bytes=2 * T * d * ab, count=1.0))
        ops.append(Op("lm_head", "gemm", flops=2 * n_out * d * v_t, w_bytes=d * v_t * wb,
                      io_bytes=n_out * d * ab + n_out * v_t * 4, count=1.0, mnk=(n_out, v_t, d), fp8=fp8_compute))
    return ops


def weight_bytes_per_device(m: TransformerConfig, tp=1, ep=1, pp=1, w_bytes=2.0):
    """Resident weight bytes on one device."""
    t, e, p, wb = _f(tp), _f(ep), _f(pp), _f(w_bytes)
    if m.is_moe and np.any(e > 1):
        attn = m.attn_params
        mlp = m.n_experts * m.expert_params / e + m.d_model * m.n_experts
        emb = m.embedding_params
    else:
        h_t = m.n_heads / t
        kv_t = np.ceil(m.n_kv_heads / t)
        attn = m.d_model * (h_t + 2 * kv_t) * m.head_dim + h_t * m.head_dim * m.d_model
        mlp = m.mlp_params / t if not m.is_moe else (m.n_experts * m.expert_params / t + m.d_model * m.n_experts)
        emb = m.embedding_params / t
    per_layer = attn + mlp + m.norm_params
    return (m.n_layers * per_layer / p + emb / p + m.d_model) * wb


# ---------------------------------------------------------------------------------------
# Roofline timer
# ---------------------------------------------------------------------------------------
def tile_size(hw, elem_bytes):
    """Effective square GEMM tile from on chip capacity, a = sqrt(SRAM / (3 b))."""
    return np.sqrt(np.maximum(hw.sram_bytes, 1.0) / (3.0 * elem_bytes))


def op_time(op: Op, hw, w_resident=0.0, a_bytes=2.0):
    """Time of one occurrence of ``op`` and its (hbm_bytes, flops) for accounting."""
    if op.kind == "comm":
        bw, alpha = comm.group_link(hw, op.group, op.stride)
        if op.collective == "allreduce":
            t = comm.allreduce_time(op.comm_bytes, op.group, bw, alpha)
        elif op.collective == "alltoall":
            t = comm.alltoall_time(op.comm_bytes, op.group, bw, alpha)
        elif op.collective == "p2p":
            t = comm.p2p_time(op.comm_bytes, bw, alpha, active=np.asarray(op.group) > 1)
        else:
            raise ValueError(op.collective)
        return t, 0.0, 0.0
    flops = _f(op.flops)
    if op.kind == "vector":
        rate = hw.flops / np.asarray(hw.vector_ratio, float)
    else:
        speed = np.where(op.fp8, np.asarray(hw.fp8_speedup, float), 1.0)
        rate = hw.flops * np.asarray(hw.gemm_eff, float) * speed
    wres = np.clip(w_resident, 0.0, 1.0)
    hbm = _f(op.io_bytes) + (1.0 - wres) * _f(op.w_bytes)
    if op.mnk is not None:
        M, N, K = (np.asarray(x, dtype=float) for x in op.mnk)
        a = tile_size(hw, a_bytes)
        compulsory_in = (M * K + K * N) * a_bytes
        tiled_in = 2.0 * M * N * K * a_bytes / a
        hbm = hbm + np.maximum(tiled_in - compulsory_in, 0.0)
        skinny = np.minimum(M, N)
        m_half = np.asarray(hw.gemm_m_half, float)
        rate = rate * skinny / (skinny + m_half)
    t_compute = flops / rate
    t_mem = np.maximum(hbm / (hw.hbm_bw * np.asarray(hw.mem_eff, float)),
                       wres * _f(op.w_bytes) / hw.sram_bw)
    ov = np.asarray(hw.overlap, float)
    t = (np.maximum(t_compute, t_mem) + (1.0 - ov) * np.minimum(t_compute, t_mem)
         + np.asarray(hw.kernel_us, float) * 1e-6)
    return t, hbm, flops


def time_ops(ops: list[Op], hw, w_resident=0.0, a_bytes=2.0, scale=1.0):
    """Total time, and a breakdown by operator name (each entry already multiplied by count)."""
    total = 0.0
    breakdown = {}
    hbm_total = 0.0
    flop_total = 0.0
    for op in ops:
        t, hbm, fl = op_time(op, hw, w_resident, a_bytes)
        c = _f(op.count) * scale
        breakdown[op.name] = breakdown.get(op.name, 0.0) + t * c
        total = total + t * c
        hbm_total = hbm_total + hbm * c
        flop_total = flop_total + fl * c
    return total, breakdown, hbm_total, flop_total


def weight_residency(hw, weight_bytes_dev, usable=0.75):
    """Fraction of weights pinned in on chip SRAM (optimal static allocation)."""
    return np.clip(usable * hw.sram_bytes / np.maximum(weight_bytes_dev, 1.0), 0.0, 1.0)


def matmul_flops(ops: list[Op]) -> Any:
    """FLOPs of matrix multiplies only (GEMMs and attention), the quantity a FLOP counter sees."""
    total = 0.0
    for op in ops:
        if op.kind in ("gemm", "attn"):
            total = total + _f(op.flops) * _f(op.count)
    return total
