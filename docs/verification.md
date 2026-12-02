# Verification and validation

Verification asks whether the code computes what the equations say. Validation asks whether the equations describe real hardware. This report covers both, and gives the number behind every claim on the website. Commands to reproduce each item are at the end.

## Verification

**Parameter counts.** `param_count` returns 8,030,261,248 for Llama 3 8B, 70,553,706,496 for Llama 3 70B and 46,702,792,704 for Mixtral 8x7B, the published counts. Mixtral's active count is 12,879,925,248. For three further configurations (dense, MHA and MoE) the count equals `sum(p.numel())` of the PyTorch reference model.

**FLOPs.** `codesign/validate/reference.py` is a decoder written from the architecture description and not from `codesign.ops`. For GQA, MHA, MQA and MoE configurations, at three prefill shapes and two decode shapes with a KV cache, the analytical matmul FLOPs equal the count from `torch.utils.flop_counter.FlopCounterMode` exactly. Tensor parallel shards multiply back to the unsharded count when KV heads divide evenly, and exceed it when KV heads are replicated.

**Collectives.** `simulate_ring_allreduce` runs reduce-scatter then all-gather on real arrays for p from 2 to 16. The result equals the true sum. Elapsed time equals the closed form 2(p−1)/p·n/β + 2(p−1)·α to machine precision. Each link carries 2(p−1)/p of the buffer, the bandwidth optimal amount.

**Broadcasting.** Serving, training and DLRM results evaluated over arrays of hardware and configurations equal plain loops of scalar calls to a relative error of 10⁻¹².

**Roofline properties.** No operator time is below either FLOPs over sustained compute or bytes over sustained bandwidth. Doubling compute, bandwidth, interconnect or SRAM never slows a serving configuration. Decode at batch one sits below the ridge point and prefill above it. Doubling interleaved stages halves the pipeline bubble, and one stage has none.

**PPA calibration.** The H100 reference reproduces 814 mm² and 700 W exactly, at the nominal priors and at 25 random draws of them. Area and power rise with compute, designs split onto two dies past the reticle, and operating power stays between static power and the board rating.

**The game.** Branch and bound and exhaustive search return the same design and value under SSE, WSE, TEAM and QSE at λ of 1, 10 and 100. On the fine space of 36,960 designs (19,537 within area and power limits), the strong equilibrium needs exact evaluation of 3,316 designs plus 391 box bounds. On this analytical model exhaustive vectorised search is still faster in wall clock time (about 3 s against 4 s), since a bound costs as much as a small batch of exact evaluations. The bound pays off when each evaluation is a simulator run or a hardware measurement. The monotonicity premise of the bound is tested on 40 random pairs of designs, and the bound itself is tested against the exact value of every design in a test space.

Equilibrium values are ordered TEAM ≥ SSE ≥ WSE for every design. QSE at λ = 10⁷ lies between WSE and SSE, QSE at λ = 0 equals the uniform average over feasible configurations, and every QSE policy sums to one with no mass on infeasible configurations.

**The sharding game.** LPT reaches Graham's bound 4/3 − 1/(3m) exactly on his 2m+1 job instance for m from 2 to 8. On {2, 2, 1, 1} with two devices the worst pure equilibrium is 4/3 of optimal, the bound 2 − 2/(m+1), and the best equilibrium is optimal. On 300 random instances, enumeration of every equilibrium never exceeds the price of anarchy bound and LPT never exceeds its bound. Best response dynamics reach an equilibrium in 100 out of 100 runs with Σ L_j² strictly decreasing at every move. The MILP and an independent branch and bound agree on 60 instances. The capacity constrained MILP respects memory on every device.

**Two implementations.** The website runs `site/js/model.js` and `site/js/games.js`, a scalar JavaScript port. `tests/js/export_golden.py` exports 372 cases from Python (150 serving, 80 training, 40 DLRM, 40 PPA, 30 leader objectives, 2 complete game solutions, 30 sharding optima from the MILP). `tests/js/parity.mjs` checks all 1,954 compared values to a relative error of 10⁻⁹ and finds no mismatch. The JavaScript sharding optimum comes from branch and bound, so it is also a cross check of two different exact algorithms. `tests/js/ui_smoke.mjs` drives every tab of the site in headless Chrome and checks for console errors and horizontal overflow on a phone width.

## Validation against measurement

**CPU.** The protocol in `codesign/validate/bench.py` calibrates three numbers on a two core Xeon VM, a 363 GFLOP/s sustained FP32 GEMM rate, 28.2 GB/s streaming bandwidth from a large GEMV and a 1.6 µs launch cost. It then predicts 30 GEMMs and 8 forward passes of a 4 layer, 1024 wide decoder without further fitting.

| Model | Held out GEMMs | Prefill | Decode |
|---|---|---|---|
| Pure roofline, 3 calibrated numbers | 28% | 26% | 56% |
| Plus 2 parameters fitted on the K = N = 1024 GEMMs | 17% | 19% | 46% |
| Plus measured eager dispatch cost | not applicable | 19% | 44% |

All errors are mean absolute percentage errors and the predictions are low, as a roofline should be. Decode is the weak case. GEMMs with 4 to 16 rows run at well under half the streaming bandwidth because OpenBLAS packs the weight panel, which roughly doubles weight traffic, and per operator dispatch explains only a small part of the gap. The VM is shared, so timings use the minimum over repetitions. `notebooks/gpu_validation.ipynb` runs the same protocol on a Colab GPU and was executed here end to end on CPU to make sure it runs.

**Llama 3 405B at scale.** Table 4 of the Llama 3 paper reports 43 percent BF16 MFU on 8,192 H100s (TP8, PP16, DP64, 32 sequences per data parallel group) and 41 percent on 16,384 (DP128, 16 sequences). Without recompute the model's memory accounting exceeds 80 GB, so the comparable prediction uses full recompute. With eight interleaved stages it predicts 41.4 and 39.1 percent, within two points of each reported value, and the same direction and size of drop between them. Interleaving depth is not given in the table, and the prediction ranges from 30.6 to 41.4 percent across depths of 1 to 8.

**PPA out of sample.** Calibrated to the H100 only, the model predicts 1,579 W for a B200 class design (2,250 TFLOP/s, eight stacks at 7.75 TB/s, 900 GB/s) against a 1,000 W rating, and 954 W for an MI300X class design against 750 W. Newer parts deliver more FLOPs per joule than the H100. Absolute power from this model should be read as H100 generation technology, and the conclusions that matter are relative ones.

## Uncertainty

`experiments/sensitivity.py` draws all fifteen PPA priors log uniformly within their bounds 120 times, recalibrates to the H100 each time and solves the game again on the 1,344 design space.

* Every draw beats the reference. The median gain is 1.43 times, with a 10th to 90th percentile range of 1.33 to 1.51.
* The nominal design is the most common answer (61 percent of draws). 87 percent of draws choose the largest number of HBM stacks, and every draw chooses 1,600 TFLOP/s, the largest compute that fits the power limit.
* In 90 percent of draws the quantal response design at λ = 2 differs from the perfect tuning design, and the median loss of ignoring bounded rationality is 3.5 percent (90th percentile 5.9 percent).

## Reproduce

```bash
pytest -q
python -m codesign.validate.bench --device cpu --out results
python experiments/llama3_check.py
python experiments/sensitivity.py
python experiments/codesign_game.py
python experiments/sharding_poa.py
python tests/js/export_golden.py && node tests/js/parity.mjs
```
