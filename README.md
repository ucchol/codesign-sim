# codesign-sim

**Live site** https://ucchol.github.io/codesign-sim/

Every accelerator is designed years before the software that will run on it is written. The architect has to guess how serving, training and ranking teams will deploy their models, and then choose compute, SRAM, HBM and interconnect so that those deployments run well. This repository treats that guess as a game. The architect is a Stackelberg leader who commits to a chip. Each workload owner is a follower who sees the chip and picks the parallelism, batch size and precision that suit them best. The leader's job is to anticipate those responses.

To make the game meaningful, the followers need an accurate picture of performance and the leader needs an accurate picture of silicon. So most of this repository is a performance model and a PPA (power, performance, area) model, and most of the effort went into checking them.

![Rooflines of the presets with Llama 3 70B operating points](figures/roofline.png)

## What is in it

| Part | What it does |
|---|---|
| `codesign/ops.py` | Operator level FLOP and byte accounting for dense and mixture of experts decoders, with tensor and expert parallelism, a GEMM tiling term tied to on chip SRAM, and a roofline timer |
| `codesign/inference.py` | Prefill, decode, KV cache, memory feasibility and serving throughput under pipeline parallelism |
| `codesign/training.py` | TP, PP and DP training with interleaved 1F1B, ZeRO-1 and three recompute policies |
| `codesign/dlrm.py` | DLRM DCNv2 inference with table wise sharding and Zipf caching of hot embedding rows in SRAM |
| `codesign/comm.py` | Alpha beta collectives plus a step by step ring all-reduce simulator |
| `codesign/ppa.py` | Die area, reticle splitting, yield, board power, operating power and total cost of ownership, calibrated to the H100 |
| `codesign/games/stackelberg.py` | The co-design game with strong, weak, team and quantal response followers, and two exact solvers |
| `codesign/games/sharding.py` | Embedding sharding as a load balancing game, with a MILP and a branch and bound optimum |
| `codesign/validate/` | An independent PyTorch decoder and a measurement protocol that runs on CPU or GPU |
| `site/` | The interactive website, a JavaScript port of the model checked against Python |

Everything in the performance model is written with NumPy broadcasting. A whole design space can be evaluated against a whole configuration space in one call, which is what makes the game cheap to solve. The fine design space has 36,960 chips and about 300 deployments per chip across three workloads, and exhaustive search over it takes about three seconds on a laptop.

## What the game finds

The fleet is an equal mix of Llama 3 70B serving under a 50 ms per token SLO, Llama 3 70B training on 1,024 devices and DLRM inference under a 5 ms latency SLO. The reference chip has H100 compute, SRAM and links with five HBM3e stacks.

Under perfectly tuned software the best chip in the fine space has 1,650 TFLOP/s, 128 MB of SRAM, seven HBM3e stacks and 600 GB/s of scale up bandwidth. It delivers 1.49 times more work per dollar of total cost of ownership than the reference. It takes 1,355 mm² on two dies and draws 1,195 W against a 1,200 W limit, so compute is capped by power rather than by area.

The workload mix decides the shape of the chip (these sweeps use the coarser 1,344 design space). Training alone pulls toward interconnect (1,800 GB/s links and only four stacks). Serving alone pulls toward HBM (eight stacks). DLRM alone pulls toward compute (1,800 TFLOP/s). SRAM is largest in mixes that include DLRM, because that is where hot embedding rows start to fit.

The more interesting result comes from the follower model. A real deployment stack does not always find the best configuration. Autotuners are noisy and engineering time is finite. Modelling the followers as quantal responders (the QSE of my dissertation work) changes the answer once rationality drops to about λ = 5. The robust chip gives up about 6 percent of compute for twice the scale up bandwidth, because a noisy deployer often lands on wide tensor parallel configurations. A chip designed for perfect tuning loses 3.0 percent of work per dollar at λ = 1, 1.4 percent at λ = 3, and nothing from λ = 10 up. Across 120 draws of the silicon cost priors the median loss at λ = 2 is 3.5 percent, and the quantal response design differs from the perfect tuning design in 90 percent of draws.

![Design versus rationality](figures/codesign_design_vs_lambda.png)

Strong, weak and team equilibria give the same chip here. The leader pays for energy and the followers do not, but the gap is too small to change any decision. The price of misaligned objectives in this model is zero. The price of imperfect software is not.

## How it is checked

The full report is in [docs/verification.md](docs/verification.md). In short, each layer is tested against something independent of it.

* Parameter counts equal the published counts of Llama 3 8B, Llama 3 70B and Mixtral 8x7B to the parameter.
* Analytical FLOPs equal `torch.utils.flop_counter` on a separately written PyTorch decoder, exactly, for dense, GQA, MQA and MoE layers in prefill and in decode with a KV cache.
* The ring all-reduce closed form equals a step by step execution of the algorithm on real arrays, which also returns the correct sum.
* Every vectorised result equals a plain loop of scalar calls.
* Branch and bound returns the same chip as exhaustive search under every follower model. It evaluates 3,316 of 19,537 feasible designs for the strong equilibrium. Its bound rests on throughput being monotone in every resource, and that property has its own test.
* Strong, weak and team values are ordered as theory requires. Quantal response tends to the strong equilibrium as λ grows and to the uniform average at λ = 0.
* The pure price of anarchy 2 − 2/(m+1) and Graham's LPT bound 4/3 − 1/(3m) hold on random sharding instances and are reached exactly on the classic worst cases.
* The JavaScript port behind the website agrees with Python on 372 golden cases (1,954 compared values) to a relative error below 10⁻⁹. A headless browser test drives every tab.
* The PPA model is calibrated on one chip and then checked on two others. Calibrated to the H100, it predicts 1,579 W for a B200 class configuration and 954 W for an MI300X class configuration against vendor ratings of 1,000 W and 750 W. Both newer parts are more efficient per FLOP than an H100 based model assumes, so absolute power here should be read as H100 generation technology.

Two measured checks round this out. On a CPU, three calibrated numbers predict held out GEMMs within 17 percent and prefill within 19 percent on average, while decode is underpredicted by 46 percent because OpenBLAS packs weight panels for small batches. The notebook `notebooks/gpu_validation.ipynb` runs the same protocol on a Colab GPU. At cluster scale, Meta reports 43 and 41 percent MFU for Llama 3 405B pre-training on 8,192 and 16,384 H100s. With full recompute and eight interleaved stages the model predicts 41.4 and 39.1 percent, and reproduces the drop between the two.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                                   # 111 tests
python experiments/codesign_game.py         # the game, figures/codesign_*.png
python experiments/sensitivity.py           # uncertainty in the PPA priors
python experiments/llama3_check.py          # Llama 3 405B MFU check
python experiments/whatif.py                # which resource matters
python experiments/sharding_poa.py          # sharding game against its bounds
python -m codesign.validate.bench --device cpu --out results
python tests/js/export_golden.py && node tests/js/parity.mjs
python experiments/build_site_data.py && python -m http.server -d site 8000
```

A minimal use of the library looks like this.

```python
from codesign import hardware, inference, models
r = inference.serve(models.get("llama3-70b"), hardware.get("H100-SXM"),
                    batch=64, prompt=2048, gen=512, tp=8, wq="fp8", kvq="fp8")
print(r["tpot_s"], r["throughput_per_device"], r["fits"])
```

## Limits

This is an analytical model. It assumes well fused kernels, uniform expert routing, perfect overlap of compute and memory traffic unless told otherwise, and a single collective algorithm per group. It does not model stragglers, failures, network congestion, thermal throttling or chunked prefill. The PPA coefficients are documented priors for an N4 class process rather than foundry data, which is why every co-design conclusion is reported together with its sensitivity to those priors. Hardware presets use dense datasheet peaks listed in [docs/sources.md](docs/sources.md).

## Documents

* [docs/model.md](docs/model.md) has the equations and every assumption
* [docs/verification.md](docs/verification.md) has every check and its result
* [docs/sources.md](docs/sources.md) has the datasheets and papers behind the numbers
