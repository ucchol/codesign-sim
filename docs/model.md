# How the model works

This document gives every equation the code implements, in the order the code applies them. Symbols follow the code. B is sequences in a batch, S is new tokens per sequence in a step, P is tokens already in the KV cache, d is the model width, h and k are query and KV heads, d_h is the head dimension, f is the FFN width, V is the vocabulary, t is the tensor parallel degree and e is the expert parallel degree.

## 1. Operators

A decoder layer is lowered into the operators below, per device. Heads split t ways. KV heads are replicated when t exceeds k, so a device holds ⌈k/t⌉ of them. T = B·S tokens pass through each operator.

| Operator | FLOPs | Weight bytes | Other traffic |
|---|---|---|---|
| QKV projection | 2·T·d·(h/t + 2⌈k/t⌉)·d_h | d·(h/t + 2⌈k/t⌉)·d_h·b_w | inputs and outputs |
| Attention | 4·B·S·c·(h/t)·d_h | none | KV cache read B·(P+S)·2⌈k/t⌉·d_h·b_kv |
| Output projection | 2·T·(h/t)·d_h·d | (h/t)·d_h·d·b_w | inputs and outputs |
| Gate and up | 4·T·d·f/t | 2·d·(f/t)·b_w | inputs and outputs |
| Down | 2·T·(f/t)·d | (f/t)·d·b_w | inputs and outputs |
| Two all-reduces | none | none | T·d·b_a each over the TP group |
| Norms, RoPE, SwiGLU, residuals | a few per element | none | reads and writes of each tensor |

The effective context c is P + (S+1)/2 when causal masking lets the kernel skip masked tiles, and P + S otherwise. The head is a GEMM over the last token of each sequence in inference and over every token in training.

For mixture of experts with top k' routing over E experts, a batch of T tokens touches an expected E·(1 − (1 − k'/E)^T) experts, and only those weights are read. With expert parallelism the group runs attention data parallel, each device keeps E/e experts, and two all-to-alls replace the MLP all-reduce.

## 2. Roofline timer

For one occurrence of an operator with F FLOPs and memory traffic M,

```
t = max(t_c, t_m) + (1 − overlap)·min(t_c, t_m) + launch
t_c = F / (peak · gemm_eff · fp8_speedup · s / (s + m_half))      s = min(M_rows, N_cols)
t_m = max(M_hbm / (BW_hbm · mem_eff), M_sram / BW_sram)
```

overlap is 1 and m_half is 0 by default, which gives the pure roofline. The validation protocol fits both on one set of GEMMs and tests them on others.

Two terms tie memory traffic to on chip SRAM. First, a GEMM of shape M×N×K is tiled with square tiles of side a = √(SRAM / 3b), so its input traffic is the larger of the compulsory MK + KN elements and the tiled 2MNK/a. Second, a fraction r = min(1, 0.75·SRAM / W_dev) of the device's weights stays resident on chip and is read at SRAM bandwidth. That is the optimal static allocation. An LRU cache facing a cyclic weight stream would hit nothing.

## 3. Collectives

Ranks are laid out with TP innermost. A group of p ranks at stride s uses the scale up fabric if p·s fits in one scale up domain and the scale out network otherwise. With per direction bandwidth β and per step latency α,

```
ring all-reduce    2(p−1)/p · n/β + 2(p−1)·α
all-gather, reduce-scatter, all-to-all    (p−1)/p · n/β + (p−1)·α
point to point     n/β + α
```

## 4. Serving

A replica of t·p devices serves B requests of S_in prompt and S_out output tokens. Time to first token is the prefill of a single request. Time per output token is one decode step at the mean context S_in + S_out/2. With p pipeline stages the batch splits into p micro batches that rotate through the stages, so a token for every sequence costs p slots of the slowest stage, which is the one holding the head. Throughput is B·S_out divided by the prefill of the whole batch plus S_out decode steps. Memory per device is the weight shard, the KV cache at full context and the prefill activations, and it must stay under 92 percent of HBM.

## 5. Training

Forward operators are built for a micro batch of size b. Backward operators carry twice the forward FLOPs and bytes, and attention backward carries 2.5 times (FlashAttention recomputes the scores). Recompute adds the whole forward (full) or the attention forward (selective). With m micro batches per data parallel rank and v interleaved stages,

```
step = (m + (p−1)/v)·(t_fwd + t_bwd + t_recompute) + p2p
     + (1 − 0.9)·t_dp + t_optimizer
```

t_dp is a reduce-scatter of BF16 gradients plus an all-gather of parameters over the data parallel group, 90 percent hidden behind compute. The optimizer reads and writes 32 bytes per local parameter. MFU uses the PaLM convention, three times the forward matmul FLOPs with full (non causal) attention, divided by dense BF16 peak.

Memory is BF16 weights, FP32 gradients, FP32 master weights and Adam moments sharded across data parallel ranks, and activations. A layer stores 2·(4d + (2h + 2k)·d_h + 3f)/t bytes per token without recompute and 2d/t with full recompute. Under 1F1B the first stage holds L·(1 + (p−1)/(p·v)) layers of activations.

## 6. DLRM

Tables are sharded table wise by LPT on lookup traffic. Gathers run at 55 percent of HBM bandwidth to account for random row access. Half the SRAM caches hot rows, split across a device's tables in proportion to traffic. With Zipf(α) popularity over N rows, caching the top C rows serves (C^(1−α) − 1)/(N^(1−α) − 1) of lookups. Pooled vectors return through an all-to-all. The bottom MLP, three low rank DCNv2 cross layers and the top MLP run data parallel. Row counts follow the Criteo Terabyte tables capped at 40M rows. The pooling profile is an assumption, a power law with mean near 8 lookups per table per sample.

## 7. Silicon, power and cost

A design is peak TFLOP/s F, SRAM S, HBM stacks H and scale up bandwidth L.

```
area  = F/ρ + S·a_sram + H·a_phy + L·a_link + a_uncore   (+30 mm² per die if split)
dies  = ⌈area / 830 mm²⌉, at most 2
TDP   = F·E_flop + H·BW_stack·8·E_hbm + 2·L·8·E_link + area·P_static,  at most 1,200 W
yield = (1 + A_die·D0/3)^−3
capex = dies·wafer/(dies per wafer · yield) + H·c_hbm + area·c_package + c_system
TCO/h = capex/lifetime + P_operating·PUE·price
```

ρ (TFLOP/s per mm²) and E_flop (pJ per FLOP) are not assumed. They are solved so that an H100 like design (989.4 TFLOP/s, 50 MB, six HBM PHYs at 3.35 TB/s, 450 GB/s) reproduces the H100 die area of 814 mm² and its 700 W rating exactly. The other fifteen coefficients have a nominal value and a range in `ppa.PRIORS`, and `experiments/sensitivity.py` samples all of them.

Operating power is static power plus E_flop times the achieved FLOP rate plus E_hbm times the achieved HBM traffic. Both rates come from the performance model, so a deployment that leaves compute idle costs less energy.

## 8. The game

The leader picks d to maximise

```
V(d) = Σ_w a_w · [ u_L(d, c_w) − u_L(ref, c_w^ref) ]
u_L(d, c) = log( throughput(d, c) · 3600 / TCO_rate(d, c) )
```

and the follower for workload w answers with c_w drawn from its feasible configurations (memory fits, SLO met). Its utility is u_F(d, c) = log throughput(d, c). Under SSE it plays an argmax of u_F with ties broken for the leader, under WSE with ties broken against the leader, and under QSE it plays c with probability proportional to exp(λ·u_F(d, c)). TEAM lets the leader choose c as well and bounds every equilibrium from above. The reference is evaluated under the same follower model, so exp(V) compares chips at equal software maturity.

The branch and bound splits the design grid into boxes. For a box with top corner d⁺ and any design d inside it,

```
V(d) ≤ Σ_w a_w · [ max_c log throughput_w(d⁺, c) + log 3600 − min_{d ∈ box} log TCO_floor(d) − ref_w ]
```

because throughput is monotone in every resource, a follower's realised throughput never exceeds its best, and TCO is at least capex plus static power. The minimum TCO floor is taken over every design in the box, since capex is not monotone across the one die to two die boundary.
