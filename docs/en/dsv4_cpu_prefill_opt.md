# DeepSeek V4 CPU Prefill Optimization Description

This document describes the optimization patch collection for DeepSeek V4 pure-CPU Prefill inference on vLLM 0.28.0, covering the patch list, usage, and verification results. It is intended for users who deploy DeepSeek V4 pure-CPU inference on Kunpeng processor platforms.

## Overview

This patch collection targets 950 / 920B Pro servers and provides pure-CPU Prefill inference optimization for DeepSeek V4 (DeepSeek-V4-Flash / Pro) models on vLLM 0.28.0, covering both BF16 and W8A8 (INT8) precision paths. It includes:

- DeepSeek V4 CPU platform support and model execution paths (sparse attention Sparse MLA, attention-stage fusion, decoder execution, MTP integration, and mHC integration).
- MoE backend and quantization path integration (Plan V2 MoE backend, W8A8 weight loading, and FP8 weight quantization repacking).
- Affinity and scheduling optimization (NUMA worker binding/node groups, router splitting by token across TP ranks, and mixed decode/Prefill batches).
- Accompanying startup scripts, acceptance scripts, performance and accuracy test cases, tuning profiles, and model configurations.

## Applicable Versions

- Baseline: community vLLM official release tag `v0.28.0` (commit `2cf0a6915`). The patches have been verified to apply cleanly on both this tag and the pre-release baseline commit `1af5a386c`.
- Companion operator library: fused_cpp (DeepSeek V4 CPU kernels, BF16/W8A8, Linux AArch64, requiring SVE/i8mm), available in the boostkit/kdnn-pre repository.

## Patch List

| Patch | Description |
| ------------ | ------------ |
| 0008-vllm_0.28.0-dsv4-cpu-platform-and-model.patch | DeepSeek V4 CPU platform registration and model execution paths (attention fusion, decoder, MTP, mHC, fp8 requant) |
| 0009-vllm_0.28.0-dsv4-cpu-moe-integration.patch | MoE/quantization integration (Plan V2 backend control, weight prepacking cache, routing collection; the fused_cpp bridge file is submitted separately) |
| 0010-vllm_0.28.0-dsv4-cpu-tests.patch | Unit tests and Prefill workflow tests |
| 0011-vllm_0.28.0-dsv4-cpu-scripts-and-tools.patch | Startup/acceptance/performance scripts and tools (serve, accept, 2K benchmark, MMLU) |
| 0012-vllm_0.28.0-dsv4-cpu-benchmarks-profiles-configs.patch | Tuning profiles, benchmark dataset descriptions, and model configurations |
| 0013-vllm_0.28.0-dsv4-cpu-docs.patch | DeepSeek V4 CPU design and verification documents |

Note: `vllm/model_executor/layers/fused_moe/experts/fused_cpp_cpu_moe.py` (fused_cpp integration layer) and `vllm/models/deepseek_v4/cpu/sparse_mla.py` (Sparse MLA) are submitted as separate modules.

## Usage

```bash
git checkout v0.28.0      # vLLM 0.28.0 official release tag
git apply patch/0008-vllm_0.28.0-dsv4-cpu-platform-and-model.patch
git apply patch/0009-vllm_0.28.0-dsv4-cpu-moe-integration.patch
git apply patch/0010-vllm_0.28.0-dsv4-cpu-tests.patch
git apply patch/0011-vllm_0.28.0-dsv4-cpu-scripts-and-tools.patch
git apply patch/0012-vllm_0.28.0-dsv4-cpu-benchmarks-profiles-configs.patch
git apply patch/0013-vllm_0.28.0-dsv4-cpu-docs.patch
```

## Verification Results

- 920B Pro (W8A8, TP4, 80 cores per rank, 2048 tokens x 51 cases, 10s interval, 50 samples): average 3.043s, throughput 673.0 tok/s.
- 950 (W8A8, TP4, 44 physical cores per NUMA, same configuration): average 3.490s, throughput 586.8 tok/s.
- Accuracy acceptance (24 four-field extraction cases covering input lengths from 512 to 8192): 24/24 correct on both 920B Pro and 950, with no garbled text, truncation, or errors.

## Resolved Issues

None

## Known Issues

None

## Revision Record

|Document Version| Release Date | Description |
|----------| ---------- | ---------------- |
|01| 2026-11-18 | First official release. |
