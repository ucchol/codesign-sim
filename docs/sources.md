# Sources

## Hardware presets

All peaks are dense, without structured sparsity. Values marked assumed are not published by the vendor.

| Preset | Dense BF16/FP16 | Memory | Bandwidth | Scale up per direction | Power | Source |
|---|---|---|---|---|---|---|
| A100 SXM 80GB | 312 TFLOP/s | 80 GB | 2.039 TB/s | 300 GB/s | 400 W | NVIDIA A100 datasheet |
| H100 SXM | 989.4 TFLOP/s | 80 GB | 3.35 TB/s | 450 GB/s | 700 W | NVIDIA H100 datasheet (sparse figures halved) |
| B200 | 2,250 TFLOP/s | 180 GB | 7.75 TB/s | 900 GB/s | 1,000 W | NVIDIA HGX B200 datasheet, per GPU share of 36 PFLOPS sparse, 62 TB/s and 14.4 TB/s |
| MI300X | 1,307.4 TFLOP/s | 192 GB | 5.3 TB/s | 448 GB/s | 750 W | AMD MI300X datasheet and MI325X datasheet table |
| L4 | 121 TFLOP/s | 24 GB | 300 GB/s | PCIe | 72 W | NVIDIA L4 datasheet (sparse figure halved) |
| T4 | 65 TFLOP/s | 16 GB | 320 GB/s | PCIe | 70 W | NVIDIA T4 datasheet and product brief |

On chip SRAM is the L2 or Infinity Cache size (A100 40 MB, H100 50 MB, MI300X 256 MB, L4 48 MB, T4 4 MB). The B200 value of 126 MB and every SRAM bandwidth are assumed. Scale out bandwidth assumes one 400 Gb/s NIC per accelerator on the large parts.

## Models

* Llama 3 8B and 70B and Llama 3.1 405B configurations and the 405B training table from Llama Team, AI at Meta, "The Llama 3 Herd of Models", arXiv:2407.21783, Table 4. The same parallelism configurations are discussed in the Llama 3 training infrastructure paper at ISCA 2025, https://aisystemcodesign.github.io/papers/Llama3-ISCA25.pdf.
* Mixtral 8x7B configuration from Jiang et al., "Mixtral of Experts", arXiv:2401.04088.
* DLRM from Naumov et al., "Deep Learning Recommendation Model for Personalization and Recommendation Systems", arXiv:1906.00091. Criteo Terabyte table sizes as listed for MLPerf DLRM. DCNv2 cross layers from Wang et al., WWW 2021. Power law pooling factors in production tables from Zha et al., "DreamShard", NeurIPS 2022.

## Methods

* Roofline from Williams, Waterman and Patterson, CACM 2009.
* Megatron tensor parallelism from Shoeybi et al., arXiv:1909.08053. Interleaved 1F1B from Narayanan et al., SC 2021. Activation memory and selective recompute from Korthikanti et al., MLSys 2023.
* FlashAttention backward recomputation from Dao et al., NeurIPS 2022.
* ZeRO from Rajbhandari et al., SC 2020.
* Model FLOPs utilisation from Chowdhery et al., "PaLM", JMLR 2023.
* Quantal response equilibrium from McKelvey and Palfrey, GEB 1995.
* Strong and weak Stackelberg equilibria from von Stengel and Zamir, GEB 2010.
* Load balancing game and price of anarchy from Koutsoupias and Papadimitriou, STACS 1999. Pure price of anarchy 2 − 2/(m+1) on identical machines from Finn and Horowitz 1979, Schuurman and Vredeveld 2007.
* LPT bound from Graham, SIAM J. Applied Math 1969.
* Negative binomial yield model with clustering parameter 3, following Stapper.
