# Release Notes

## Version Mapping

### OS, Compiler, and CPU

|  OS| CPU | vLLM|
| ------------ | ------------ |------------ |
| openEuler 24.03 LTS SP1| 950 / 920B Pro processors|0.28.0 |

## V1.1.0

### Change Description

This patch collection provides DeepSeek V4 pure-CPU Prefill inference optimization on 950 / 920B Pro servers. It works with the community vLLM 0.28.0 and is compatible with openEuler 24.03 LTS SP1.

New: DeepSeek V4 pure-CPU Prefill optimization patch collection (vLLM 0.28.0), covering both BF16 and W8A8 (INT8) precision paths, including platform and model paths, MoE/quantization integration, NUMA binding and routing scheduling optimization, startup/acceptance scripts, tuning profiles, and test cases. For details, see [DeepSeek V4 CPU Prefill Optimization Description](./dsv4_cpu_prefill_opt.md).

### Resolved Issues

None

### Known Issues

None

## Related Documentation

### V1.1.0 Documentation

| Document| Description| Delivery Mode|
| ------------ | ------------ | ---|
| Release Notes| Provides basic information and feature updates of each version.| Open-source repository|
| Optimization Description| Provides the usage and verification description of the DeepSeek V4 CPU Prefill optimization patches.| Open-source repository|

### Obtaining Documentation

Visit the [open-source repository](https://gitcode.com/boostkit/vllm) to view or download related documents.

## Revision Record

|Document Version| Release Date | Description |
|----------| ---------- | ---------------- |
|01| 2026-11-18 | First official release. |
