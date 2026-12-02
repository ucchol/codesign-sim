"""A plain PyTorch Llama style decoder used as an independent reference.

It is deliberately written from the architecture description, not from
``codesign.ops``, so that FLOP counts from ``torch.utils.flop_counter`` and
measured runtimes are an independent check on the analytical model.
Supports grouped query attention, RoPE, SwiGLU, an optional top-k MoE and a KV cache.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import TransformerConfig


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope(x, pos):
    d = x.shape[-1]
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    ang = pos[:, None].float() * inv[None, :]
    cos, sin = ang.cos().to(x.dtype)[:, None, :], ang.sin().to(x.dtype)[:, None, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.gate_up = nn.Linear(d, 2 * f, bias=False)
        self.down = nn.Linear(f, d, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class MoE(nn.Module):
    def __init__(self, d, f, n_experts, top_k):
        super().__init__()
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(d, f) for _ in range(n_experts))
        self.k = top_k

    def forward(self, x):
        shp = x.shape
        x = x.reshape(-1, shp[-1])
        probs = self.router(x).softmax(-1)
        w, idx = probs.topk(self.k, dim=-1)
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            rows, slot = (idx == e).nonzero(as_tuple=True)
            if rows.numel():
                out.index_add_(0, rows, expert(x[rows]) * w[rows, slot, None])
        return out.reshape(shp)


class KVCache:
    """Preallocated KV cache written in place, as in production inference engines."""

    def __init__(self, c: TransformerConfig, batch, max_len, device, dtype):
        shape = (c.n_layers, batch, c.n_kv_heads, max_len, c.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.length = 0
        self.n_layers = c.n_layers

    def append(self, layer, k, v):
        s = k.shape[2]
        a, b = self.length, self.length + s
        self.k[layer, :, :, a:b] = k
        self.v[layer, :, :, a:b] = v
        if layer == self.n_layers - 1:
            self.length = b
        return self.k[layer, :, :, :b], self.v[layer, :, :, :b]


class Block(nn.Module):
    def __init__(self, c: TransformerConfig, explicit_attention: bool, layer_id: int = 0):
        super().__init__()
        self.c = c
        self.layer_id = layer_id
        self.explicit = explicit_attention
        self.n1, self.n2 = RMSNorm(c.d_model), RMSNorm(c.d_model)
        self.qkv = nn.Linear(c.d_model, (c.n_heads + 2 * c.n_kv_heads) * c.head_dim, bias=False)
        self.o = nn.Linear(c.n_heads * c.head_dim, c.d_model, bias=False)
        self.mlp = MoE(c.d_model, c.ffn_dim, c.n_experts, c.top_k) if c.is_moe else SwiGLU(c.d_model, c.ffn_dim)

    def forward(self, x, pos, cache):
        c = self.c
        B, S, _ = x.shape
        q, k, v = self.qkv(self.n1(x)).split(
            [c.n_heads * c.head_dim, c.n_kv_heads * c.head_dim, c.n_kv_heads * c.head_dim], dim=-1)
        q = rope(q.view(B, S, c.n_heads, c.head_dim), pos).transpose(1, 2)
        k = rope(k.view(B, S, c.n_kv_heads, c.head_dim), pos).transpose(1, 2)
        v = v.view(B, S, c.n_kv_heads, c.head_dim).transpose(1, 2)
        rep = c.n_heads // c.n_kv_heads
        if isinstance(cache, KVCache):
            k, v = cache.append(self.layer_id, k, v)
        elif cache is not None:
            if cache[0] is not None:
                k = torch.cat([cache[0], k], dim=2)
                v = torch.cat([cache[1], v], dim=2)
            cache[0], cache[1] = k, v
        P = k.shape[2] - S
        if self.explicit:
            kk = k.repeat_interleave(rep, dim=1)
            vv = v.repeat_interleave(rep, dim=1)
            att = (q @ kk.transpose(-1, -2)) / math.sqrt(c.head_dim)
            mask = torch.ones(S, P + S, dtype=torch.bool, device=x.device).tril(P)
            att = att.masked_fill(~mask, float("-inf")).softmax(-1)
            y = att @ vv
        elif S == 1:
            # Decode: grouped query attention without materialising repeated K and V.
            qg = q.reshape(B, c.n_kv_heads, rep, c.head_dim)
            att = (qg @ k.transpose(-1, -2)) * (1.0 / math.sqrt(c.head_dim))
            y = (att.softmax(-1) @ v).reshape(B, c.n_heads, 1, c.head_dim)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(P == 0), enable_gqa=True)
        y = y.transpose(1, 2).reshape(B, S, c.n_heads * c.head_dim)
        x = x + self.o(y)
        return x + self.mlp(self.n2(x))


class ReferenceLM(nn.Module):
    def __init__(self, c: TransformerConfig, explicit_attention=False):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d_model)
        self.blocks = nn.ModuleList(Block(c, explicit_attention, i) for i in range(c.n_layers))
        self.norm = RMSNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab, bias=False)

    def new_cache(self):
        return [[None, None] for _ in self.blocks]

    def forward(self, tokens, cache=None, start=0, last_only=False):
        B, S = tokens.shape
        pos = torch.arange(start, start + S, device=tokens.device)
        x = self.emb(tokens)
        for i, blk in enumerate(self.blocks):
            c = cache if isinstance(cache, KVCache) or cache is None else cache[i]
            x = blk(x, pos, c)
        x = self.norm(x)
        if last_only:
            x = x[:, -1:, :]
        return self.head(x)
