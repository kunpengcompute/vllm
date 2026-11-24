# DeepSeek V4 CPU Prefill Optimization Introduction

This document describes the DeepSeek V4 pure-CPU Prefill optimization patch collection (vLLM 0.28.0), covering both BF16 and W8A8 (INT8) precision paths. It is intended for users who deploy DeepSeek V4 pure-CPU inference on 950 / 920B Pro servers.

## Latest Updates

- [2026-11-18]: Released the DeepSeek V4 pure-CPU Prefill optimization patch collection (vLLM 0.28.0). For details, see [Optimization Description](./docs/en/dsv4_cpu_prefill_opt.md).

## Project Introduction

This project provides pure-CPU Prefill inference optimization for DeepSeek V4 (DeepSeek-V4-Flash / Pro) models on 950 / 920B Pro servers, based on the community vLLM 0.28.0. The optimization covers platform and model execution paths, MoE quantization integration, and NUMA binding and routing scheduling, supporting both BF16 and W8A8 (INT8) precision paths to improve Prefill throughput. For the usage and verification of the patches, see [Optimization Description](./docs/en/dsv4_cpu_prefill_opt.md).

## Directory Structure

```text
vllm/
├── patch                                                                    # Patch file directory
│   ├── 0008-vllm_0.28.0-dsv4-cpu-platform-and-model.patch                 # DeepSeek V4 CPU platform and model paths
│   ├── 0009-vllm_0.28.0-dsv4-cpu-moe-integration.patch                    # DeepSeek V4 CPU MoE/quantization integration
│   ├── 0010-vllm_0.28.0-dsv4-cpu-tests.patch                              # DeepSeek V4 CPU tests
│   ├── 0011-vllm_0.28.0-dsv4-cpu-scripts-and-tools.patch                  # DeepSeek V4 CPU startup/acceptance/performance scripts
│   ├── 0012-vllm_0.28.0-dsv4-cpu-benchmarks-profiles-configs.patch        # DeepSeek V4 CPU profiles/configurations
│   └── 0013-vllm_0.28.0-dsv4-cpu-docs.patch                               # DeepSeek V4 CPU design and verification documents
├── docs
│   └── en                                                                   # English document directory
│       ├── dsv4_cpu_prefill_opt.md                                         # DeepSeek V4 CPU Prefill optimization description
│       ├── menu_vllm.md                                                     # Document guide
│       └── release_notes.md                                                # Basic information and feature updates of each release version
├── LICENSE                                                                  # Open-source license file
├── CC-BY                                                                    # Open-source document license file
└── README_en.md                                                             # Project introduction
```

## Release Notes

For the version description of this patch collection, see [Release Notes](./docs/en/release_notes.md).

## Documents

|  Document Name|Description  |
| ------------ | ------------ |
| [Release Notes](./docs/en/release_notes.md) | Provides basic information and feature updates of each version. |
|  [Optimization Description](./docs/en/dsv4_cpu_prefill_opt.md)|  Provides the usage and verification description of the DeepSeek V4 CPU Prefill optimization patches.|

## Contribution Statement

We welcome your contributions to the community. If you have any questions/suggestions or want to provide feedback on feature requirements and bug reports, you can submit issues. For details, see the [contribution guideline](https://gitcode.com/boostkit/community/blob/master/docs/contributor/contributing.md). You are also welcome to share insights in [Discussions](https://gitcode.com/boostkit/community/discussions). Thank you for your support.

## License

This project is released under the Apache License 2.0. For details, see [LICENSE](./LICENSE).
The documents of this project are licensed under CC-BY 4.0. For details, see [LICENSE](./docs/LICENSE).

## Revision Record

|Document Version| Release Date | Description |
|----------| ---------- | ---------------- |
|01| 2026-11-18 | First official release. |
