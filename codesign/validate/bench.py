"""Measured validation of the roofline model on whatever device is available.

Protocol (the same on a laptop CPU and on a Colab GPU)

1. Calibrate. Three microbenchmarks fix the only hardware numbers the model needs
   that a datasheet cannot give: sustained GEMM rate, sustained memory bandwidth
   and per kernel launch overhead. Nothing else is fitted.
2. Predict out of sample. GEMMs of transformer shapes across four orders of
   magnitude of arithmetic intensity, then whole forward passes (prefill and
   decode with a KV cache) of a reference PyTorch decoder.
3. Compare. Report the relative error of every prediction and the mean absolute
   percentage error per category.

Run ``python -m codesign.validate.bench --device cuda --out results/`` on a GPU.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from ..hardware import Accelerator
from ..models import TRANSFORMERS, TransformerConfig
from ..ops import Op, forward_ops, time_ops
from .reference import ReferenceLM


def _sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def timeit(fn, device, warmup=3, iters=10, min_time=0.2):
    """Minimum over repetitions: the standard estimator of uncontended runtime on a shared host."""
    for _ in range(warmup):
        fn()
    _sync(device)
    n, total = 0, 0.0
    times = []
    while n < iters or total < min_time:
        t0 = time.perf_counter()
        fn()
        _sync(device)
        dt = time.perf_counter() - t0
        times.append(dt)
        total += dt
        n += 1
        if n > 2000:
            break
    return float(np.min(times))


@dataclass
class Calibration:
    device: str
    dtype: str
    gemm_flops: float        # sustained FLOP/s on a large square GEMM
    mem_bw: float            # sustained bytes/s streaming a large weight matrix through a GEMV
    copy_bw: float           # sustained bytes/s on a large copy (read + write), for reference
    cache_bw: float          # sustained bytes/s on a copy that fits in the last level cache
    launch_s: float          # time of a trivial kernel
    cache_bytes: float       # last level cache size used for the residency model


def calibrate(device="cpu", dtype=torch.float32, gemm_n=None, big_bytes=None, cache_bytes=None) -> Calibration:
    is_gpu = device.startswith("cuda")
    gemm_n = gemm_n or (8192 if is_gpu else 1536)
    a = torch.randn(gemm_n, gemm_n, device=device, dtype=dtype)
    b = torch.randn(gemm_n, gemm_n, device=device, dtype=dtype)
    t = timeit(lambda: a @ b, device)
    gemm_flops = 2 * gemm_n ** 3 / t
    del a, b
    big_bytes = big_bytes or (2 * 1024 ** 3 if is_gpu else 1024 ** 3)
    n = int(big_bytes // torch.tensor([], dtype=dtype).element_size())
    x = torch.empty(n, device=device, dtype=dtype)
    y = torch.empty_like(x)
    t = timeit(lambda: y.copy_(x), device, iters=5)
    copy_bw = 2 * big_bytes / t
    del x, y
    # Attainable bandwidth for the access pattern that dominates decode: a matrix vector
    # product that streams a weight matrix far larger than the last level cache.
    side = 16384 if is_gpu else 8192
    wmat = torch.randn(side, side, device=device, dtype=dtype)
    vec = torch.randn(1, side, device=device, dtype=dtype)
    t = timeit(lambda: vec @ wmat, device, iters=10)
    mem_bw = side * side * wmat.element_size() / t
    del wmat, vec
    if cache_bytes is None:
        cache_bytes = (torch.cuda.get_device_properties(device).L2_cache_size if is_gpu else 32 * 1024 ** 2)
    m = int(cache_bytes // 4 // torch.tensor([], dtype=dtype).element_size())
    x = torch.randn(m, device=device, dtype=dtype)
    y = torch.empty_like(x)
    t = timeit(lambda: y.copy_(x), device, iters=50)
    cache_bw = 2 * m * x.element_size() / t
    s = torch.zeros(1, device=device, dtype=dtype)
    launch = timeit(lambda: s.add_(1.0), device, iters=200)
    return Calibration(device, str(dtype).replace("torch.", ""), gemm_flops, mem_bw, copy_bw, cache_bw, launch,
                       float(cache_bytes))


def calibrated_accelerator(cal: Calibration) -> Accelerator:
    """An Accelerator whose efficiencies are folded into the measured peaks."""
    return Accelerator(
        name=f"measured-{cal.device}", peak_tflops=cal.gemm_flops / 1e12, fp8_speedup=1.0,
        hbm_gb=1e6, hbm_tbps=cal.mem_bw / 1e12, sram_mb=cal.cache_bytes / 1e6,
        sram_tbps=cal.cache_bw / 1e12, scaleup_gbps=1, scaleup_domain=1, scaleout_gbps=1, tdp_w=0,
        gemm_eff=1.0, mem_eff=1.0, vector_ratio=8.0, kernel_us=cal.launch_s * 1e6, link_us=0.0)


# ---------------------------------------------------------------------------------------
def gemm_sweep(cal: Calibration, hw: Accelerator, dtype=torch.float32, shapes=None):
    device = cal.device
    eb = torch.tensor([], dtype=dtype).element_size()
    if shapes is None:
        dims = [(1024, 1024), (1024, 2816), (2816, 1024), (4096, 4096), (4096, 14336)]
        Ms = [1, 4, 16, 64, 256, 1024] + ([4096] if device.startswith("cuda") else [])
        shapes = [(M, N, K) for (K, N) in dims for M in Ms]
    rows = []
    for M, N, K in shapes:
        a = torch.randn(M, K, device=device, dtype=dtype)
        w = torch.randn(K, N, device=device, dtype=dtype)
        t = timeit(lambda: a @ w, device, iters=10)
        op = Op("gemm", "gemm", flops=2.0 * M * N * K, w_bytes=K * N * eb,
                io_bytes=(M * K + M * N) * eb, mnk=(M, N, K))
        wres = min(1.0, 0.75 * hw.sram_bytes / (K * N * eb))
        pred, _, _, _ = time_ops([op], hw, w_resident=wres, a_bytes=eb)
        rows.append(dict(M=M, N=N, K=K, intensity=2.0 * M * N * K / ((M * K + K * N + M * N) * eb),
                         measured_s=t, predicted_s=float(pred), rel_err=float(pred / t - 1)))
        del a, w
    return rows


def gemm_sweep_predict(rows, hw: Accelerator, dtype=torch.float32):
    """Re-predict measured GEMMs with a different hardware model (no new measurements)."""
    eb = torch.tensor([], dtype=dtype).element_size()
    out = []
    for r in rows:
        M, N, K = r["M"], r["N"], r["K"]
        op = Op("gemm", "gemm", flops=2.0 * M * N * K, w_bytes=K * N * eb,
                io_bytes=(M * K + M * N) * eb, mnk=(M, N, K))
        wres = min(1.0, 0.75 * hw.sram_bytes / (K * N * eb))
        pred, _, _, _ = time_ops([op], hw, w_resident=wres, a_bytes=eb)
        out.append(dict(r, predicted_s=float(pred), rel_err=float(pred / r["measured_s"] - 1)))
    return out


def forward_sweep(cal: Calibration, hw: Accelerator, cfg: TransformerConfig, dtype=torch.float32,
                  batches=(1, 4, 16, 64), prompt=128, past=512, measured=None):
    """Measure (or reuse ``measured`` timings) and predict whole forward passes."""
    device = cal.device
    if measured is not None:
        eb = torch.tensor([], dtype=dtype).element_size()
        wbytes = cfg.param_count() * eb
        wres = min(1.0, 0.75 * hw.sram_bytes / wbytes)
        out = []
        for r in measured:
            if r["phase"] == "prefill":
                ops = forward_ops(cfg, batch=r["batch"], new_tokens=prompt, past=0, w_bytes=eb, a_bytes=eb, kv_bytes=eb)
            else:
                ops = forward_ops(cfg, batch=r["batch"], new_tokens=1, past=past, w_bytes=eb, a_bytes=eb, kv_bytes=eb)
            pred, _, _, _ = time_ops(ops, hw, w_resident=wres, a_bytes=eb)
            out.append(dict(r, predicted_s=float(pred), rel_err=float(pred / r["measured_s"] - 1)))
        return out
    eb = torch.tensor([], dtype=dtype).element_size()
    torch.manual_seed(0)
    model = ReferenceLM(cfg, explicit_attention=False).to(device=device, dtype=dtype).eval()
    wbytes = sum(p.numel() for p in model.parameters()) * eb
    wres = min(1.0, 0.75 * hw.sram_bytes / wbytes)
    rows = []
    for B in batches:
        tok = torch.randint(0, cfg.vocab, (B, prompt), device=device)
        with torch.no_grad():
            t = timeit(lambda: model(tok, last_only=True), device, iters=8)
        ops = forward_ops(cfg, batch=B, new_tokens=prompt, past=0, w_bytes=eb, a_bytes=eb, kv_bytes=eb)
        pred, _, _, _ = time_ops(ops, hw, w_resident=wres, a_bytes=eb)
        rows.append(dict(phase="prefill", batch=B, tokens=prompt, measured_s=t, predicted_s=float(pred),
                         rel_err=float(pred / t - 1)))
        # Decode one token with a preallocated KV cache already holding `past` tokens.
        from .reference import KVCache
        cache = KVCache(cfg, B, past + 1, device, dtype)
        ctx = torch.randint(0, cfg.vocab, (B, past), device=device)
        with torch.no_grad():
            model(ctx, cache=cache)
        step = torch.randint(0, cfg.vocab, (B, 1), device=device)

        def dec():
            cache.length = past        # overwrite the same slot every step, context stays fixed
            return model(step, cache=cache, start=past)
        with torch.no_grad():
            t = timeit(dec, device, iters=30)
        ops = forward_ops(cfg, batch=B, new_tokens=1, past=past, w_bytes=eb, a_bytes=eb, kv_bytes=eb)
        pred, _, _, _ = time_ops(ops, hw, w_resident=wres, a_bytes=eb)
        rows.append(dict(phase="decode", batch=B, tokens=1, measured_s=t, predicted_s=float(pred),
                         rel_err=float(pred / t - 1)))
    return rows


def fit_refinement(cal: Calibration, hw: Accelerator, rows):
    """Fit overlap and the skinny GEMM half point on the calibration GEMMs only (K = N = 1024).

    A grid search on mean absolute log error keeps the fit transparent and bounded.
    """
    from dataclasses import replace as _r
    calib = [r for r in rows if r["K"] == 1024 and r["N"] == 1024]
    eb = 2 if "16" in cal.dtype else 4
    best = (np.inf, 1.0, 0.0)
    for ov in np.linspace(0.0, 1.0, 21):
        for mh in [0.0, 1, 2, 4, 8, 16, 32, 64, 128, 256]:
            h = _r(hw, overlap=ov, gemm_m_half=mh)
            err = []
            for r in calib:
                M, N, K = r["M"], r["N"], r["K"]
                op = Op("gemm", "gemm", flops=2.0 * M * N * K, w_bytes=K * N * eb,
                        io_bytes=(M * K + M * N) * eb, mnk=(M, N, K))
                wres = min(1.0, 0.75 * h.sram_bytes / (K * N * eb))
                p, _, _, _ = time_ops([op], h, w_resident=wres, a_bytes=eb)
                err.append(abs(np.log(float(p) / r["measured_s"])))
            e = float(np.mean(err))
            if e < best[0]:
                best = (e, float(ov), float(mh))
    return _r(hw, overlap=best[1], gemm_m_half=best[2]), dict(overlap=best[1], gemm_m_half=best[2],
                                                               calib_mean_abs_log_err=best[0])


class _OpCounter:
    """Counts ATen operators dispatched during a forward pass (the eager kernel count)."""

    def __init__(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        counter = self

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                name = str(func)
                if not any(v in name for v in ("view", "detach", "t.default", "_unsafe_view", "expand",
                                                "transpose", "slice", "select", "unsqueeze", "split",
                                                "reshape", "alias", "as_strided", "permute")):
                    counter.n += 1
                return func(*args, **(kwargs or {}))
        self.mode = Mode()
        self.n = 0

    def __enter__(self):
        self.n = 0
        self.mode.__enter__()
        return self

    def __exit__(self, *a):
        self.mode.__exit__(*a)


def dispatch_overhead(device, dtype, cfg: TransformerConfig, prompt, past, batches):
    """Eager software overhead: ops launched per forward, and seconds per op.

    The per op cost is measured on a structurally identical model with tiny widths,
    where the arithmetic and memory traffic are negligible, so its runtime divided by
    its op count is the per op dispatch and launch cost of the eager stack.
    """
    from dataclasses import replace as _r
    from .reference import KVCache
    tiny = _r(cfg, d_model=32, n_heads=4, n_kv_heads=max(1, 4 * cfg.n_kv_heads // cfg.n_heads),
              head_dim=8, ffn_dim=64, vocab=64)
    torch.manual_seed(0)
    mt = ReferenceLM(tiny).to(device=device, dtype=dtype).eval()
    tok = torch.randint(0, tiny.vocab, (1, 4), device=device)
    with torch.no_grad(), _OpCounter() as oc:
        mt(tok, last_only=True)
    n_tiny = oc.n
    with torch.no_grad():
        t = timeit(lambda: mt(tok, last_only=True), device, iters=50)
    per_op = t / n_tiny
    counts = {}
    model = ReferenceLM(cfg).to(device=device, dtype=dtype).eval()
    for B in batches:
        tk = torch.randint(0, cfg.vocab, (B, prompt), device=device)
        with torch.no_grad(), _OpCounter() as oc:
            model(tk, last_only=True)
        counts[("prefill", B)] = oc.n
        cache = KVCache(cfg, B, past + 1, device, dtype)
        cache.length = past
        st = torch.randint(0, cfg.vocab, (B, 1), device=device)
        with torch.no_grad(), _OpCounter() as oc:
            model(st, cache=cache, start=past)
        counts[("decode", B)] = oc.n
    return per_op, counts


def mape(rows):
    e = np.abs([r["rel_err"] for r in rows])
    return float(np.mean(e)) if len(e) else float("nan")


def run(device="cpu", dtype="float32", model="tiny-llama", out=None, batches=(1, 4, 16, 64)):
    dt = getattr(torch, dtype)
    if device == "cpu":
        torch.set_num_threads(max(1, torch.get_num_threads()))
    cal = calibrate(device, dt)
    hw = calibrated_accelerator(cal)
    gem = gemm_sweep(cal, hw, dt)
    fwd = forward_sweep(cal, hw, TRANSFORMERS[model], dt, batches=batches)
    # Refined model: two more parameters fitted on the calibration GEMMs (K = N = 1024) only,
    # then every other GEMM and every forward pass is predicted out of sample.
    hw2, fit = fit_refinement(cal, hw, gem)
    gem2 = gemm_sweep_predict(gem, hw2, dt)
    fwd2 = forward_sweep(cal, hw2, TRANSFORMERS[model], dt, batches=batches, measured=fwd)
    test = lambda rows: [r for r in rows if not (r["K"] == 1024 and r["N"] == 1024)]
    # Eager stack overhead: replace the model's fused kernel count by the measured op count.
    per_op, counts = dispatch_overhead(device, dt, TRANSFORMERS[model], 128, 512, batches)
    fwd3 = []
    for r in fwd2:
        ops = forward_ops(TRANSFORMERS[model], batch=r["batch"], new_tokens=128 if r["phase"] == "prefill" else 1,
                          past=0 if r["phase"] == "prefill" else 512)
        n_model = sum(float(np.asarray(o.count)) for o in ops)
        n_eager = counts[(r["phase"], r["batch"])]
        pred = r["predicted_s"] - n_model * hw2.kernel_us * 1e-6 + n_eager * per_op
        fwd3.append(dict(r, predicted_s=pred, rel_err=pred / r["measured_s"] - 1, eager_ops=n_eager,
                         model_kernels=n_model))
    info = dict(platform=platform.platform(), torch=torch.__version__,
                device_name=(torch.cuda.get_device_name(device) if device.startswith("cuda") else platform.processor()))
    summary = dict(
        calibration=asdict(cal), refinement=fit, info=info, model=model,
        roofline=dict(mape_gemm_test=mape(test(gem)),
                      mape_prefill=mape([r for r in fwd if r["phase"] == "prefill"]),
                      mape_decode=mape([r for r in fwd if r["phase"] == "decode"])),
        refined=dict(mape_gemm_test=mape(test(gem2)),
                     mape_prefill=mape([r for r in fwd2 if r["phase"] == "prefill"]),
                     mape_decode=mape([r for r in fwd2 if r["phase"] == "decode"])),
        eager=dict(per_op_s=per_op, mape_prefill=mape([r for r in fwd3 if r["phase"] == "prefill"]),
                   mape_decode=mape([r for r in fwd3 if r["phase"] == "decode"])),
        gemm=gem, gemm_refined=gem2, forward=fwd, forward_refined=fwd2, forward_eager=fwd3)
    if out:
        import os
        os.makedirs(out, exist_ok=True)
        tag = "gpu" if device.startswith("cuda") else "cpu"
        with open(os.path.join(out, f"validation_{tag}.json"), "w") as fh:
            json.dump(summary, fh, indent=1)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--model", default="tiny-llama")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    dtype = a.dtype or ("float16" if a.device.startswith("cuda") else "float32")
    s = run(a.device, dtype, a.model, a.out)
    print(json.dumps({k: s[k] for k in ("calibration", "refinement", "roofline", "refined", "eager")}, indent=1))
