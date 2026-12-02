"""Export golden cases from the Python model for the JavaScript parity test.

Run from the repository root:  python tests/js/export_golden.py && node tests/js/parity.mjs
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from codesign import dlrm, inference, ppa, training            # noqa: E402
from codesign.games import sharding as G                        # noqa: E402
from codesign.games import stackelberg as SG                    # noqa: E402
from codesign.hardware import PRESETS                           # noqa: E402
from codesign.models import DLRMS, TRANSFORMERS                 # noqa: E402

rng = np.random.default_rng(42)
F = lambda x: float(np.asarray(x))
cases = {"serve": [], "train": [], "dlrm": [], "ppa": [], "leader": [], "solve": [], "sharding": []}

hw_names = list(PRESETS)
for _ in range(150):
    m = rng.choice(["llama3-8b", "llama3-70b", "mixtral-8x7b", "llama3.1-405b"])
    h = str(rng.choice(hw_names))
    tp = int(rng.choice([1, 2, 4, 8]))
    pp = int(rng.choice([1, 1, 2, 4]))
    ep = int(rng.choice([1, tp])) if m == "mixtral-8x7b" else 1
    args = dict(batch=float(rng.choice([1, 3, 16, 64, 256])), prompt=int(rng.choice([128, 2048])),
                gen=int(rng.choice([64, 512])), tp=tp, ep=ep, pp=pp, wq=str(rng.choice(["bf16", "fp8"])),
                kvq=str(rng.choice(["bf16", "fp8"])))
    r = inference.serve(TRANSFORMERS[m], PRESETS[h], **args)
    cases["serve"].append(dict(model=m, hw=h, args=args, out={k: F(r[k]) for k in
                          ("ttft_s", "tpot_s", "throughput_per_device", "memory_bytes", "flops_rate", "hbm_rate")},
                          fits=bool(r["fits"])))

for _ in range(80):
    m = str(rng.choice(["llama3-8b", "llama3-70b", "llama3.1-405b"]))
    h = str(rng.choice(["A100-SXM-80GB", "H100-SXM", "B200", "MI300X"]))
    tp, pp = int(rng.choice([1, 2, 4, 8])), int(rng.choice([1, 2, 4, 8, 16]))
    dp = int(rng.choice([1, 8, 64]))
    args = dict(seq=int(rng.choice([2048, 8192])), global_batch=int(dp * rng.choice([4, 16, 32])), tp=tp, pp=pp, dp=dp,
                mbs=int(rng.choice([1, 2])), vpp=int(rng.choice([1, 2, 4])), recompute=str(rng.choice(["none", "selective", "full"])))
    r = training.train_step(TRANSFORMERS[m], PRESETS[h], **args)
    cases["train"].append(dict(model=m, hw=h, args=args, out={k: F(r[k]) for k in
                          ("step_time_s", "mfu", "memory_bytes", "hw_flops_per_step")}))

for _ in range(40):
    h = str(rng.choice(hw_names))
    args = dict(batch=float(rng.choice([256, 4096, 65536])), n_dev=int(rng.choice([1, 2, 3, 4, 8])),
                emb_dtype=str(rng.choice(["fp16", "int8"])))
    r = dlrm.infer(DLRMS["dlrm-dcnv2"], PRESETS[h], **args)
    cases["dlrm"].append(dict(hw=h, args=args, out={k: F(r[k]) for k in ("latency_s", "memory_bytes", "flops_rate", "hbm_rate")},
                         fits=bool(r["fits"])))

for _ in range(40):
    d = [float(rng.uniform(300, 3000)), float(rng.uniform(8, 512)), float(rng.integers(2, 9)), float(rng.uniform(150, 1800))]
    r = ppa.evaluate(*d)
    cases["ppa"].append(dict(design=d, out={k: F(r[k]) for k in ("area_mm2", "tdp_w", "capex_usd", "yield")},
                             feasible=bool(r["feasible"])))

W = SG.default_workloads()
for model, lam in [("sse", 0), ("wse", 0), ("team", 0), ("qse", 3.0), ("qse", 20.0)]:
    ref = SG.reference_values(W, None, model, lam)
    for _ in range(6):
        d = [float(rng.choice([600, 1000, 1400, 1600])), float(rng.choice([32, 128, 512])), float(rng.choice([4, 6, 8])),
             float(rng.choice([225, 450, 900]))]
        tabs = [SG.payoff_table(w, *[[x] for x in d]) for w in W]
        v = SG.leader_objective(tabs, W, ref, model, lam)
        cases["leader"].append(dict(model=model, lam=lam, design=d, value=F(v[0]), ref=[F(x) for x in ref]))

for model, lam in [("sse", 0), ("qse", 3.0)]:
    s = SG.solve_exhaustive(SG.DesignSpace.default(), W, model, lam)
    cases["solve"].append(dict(model=model, lam=lam, design=[F(s.design[k]) for k in ("tflops", "sram_mb", "hbm_stacks", "link_gbps")],
                               value=s.value))

for _ in range(30):
    m = int(rng.integers(2, 5))
    w = [float(x) for x in rng.integers(1, 60, int(rng.integers(4, 12)))]
    opt, _ = G.optimal_milp(np.array(w), m)
    cases["sharding"].append(dict(w=w, m=m, opt=opt, lpt=G.makespan(np.array(w), G.lpt(np.array(w), m), m)))

out = os.path.join(os.path.dirname(__file__), "golden.json")
with open(out, "w") as fh:
    json.dump(cases, fh)
print("wrote", out, {k: len(v) for k, v in cases.items()})
