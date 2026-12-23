# DSA KV offload patch release notes for vLLM Ascend v0.30.0rc2

[Documentation index](./menu_vllm.md) · [简体中文](../zh/release_notes.md)

DSA KV offload reduces device memory use during long-context inference. The target model writes complete KV pages to host DDR. During decoding, it fetches only the entries selected by Top-K that are missing from HBM. Before installing or upgrading, review the versions, changes and restrictions below to assess the impact on your deployment and plan how to apply and verify the patches.

## Change History

| Document Version | Date | Description |
| --- | --- | --- |
| 01 | 2026-12-22 | Initial release of the DSA KV offload patches and documentation. |

## Version Mapping

### Product version

| Product | Version | Required software |
| --- | --- | --- |
| vLLM Ascend | `v0.30.0rc2` (commit `8fde6d4e`) | vLLM `v0.30.0` |

These notes track changes by the vLLM Ascend version that the patches target. The target branch is `vllm-ascend-v0.30.0-DSA-offload`.

### Software versions

| Software | Version |
| --- | --- |
| KVIP operators | Commit `fa6bf1d10d41fdb9d383bc83b80523c2ed683d83` |
| [KVAF transport](https://gitcode.com/boostkit/kvaf.git) | Commit `6fb3d707aaa240b2cb0c969e330792ef132a5e10`, checked by the installer |
| Runtime image tag | `daily-releases-v0.30.0-a5-openeuler-cann9.2.0_20261016144033-20261020-r14` |
| Local image ID | `sha256:6aba788b878c674edd5f7c574eb7e8509460dfe25d510700061add5753a8cb05` |
| Registry digest | `sha256:bac325e0f53e1b2b6b9906fc2450b7351579753f5106e7f533607f1cca06feff` |
| CANN build | `9.2.0_20261016144033` |
| Python | `3.12.13` |
| vLLM | `0.30.0+empty` (`ced6857afa0ea7b2e3f0846a62e1394e90f15607`) |
| PyTorch / torch-npu | `2.10.0+cpu` / `2.10.0.post7` |
| Triton / triton-ascend | `3.6.0` / `3.6.0+dev20261013220622` |
| Transformers | `5.14.1` |
| Build tools | CMake 3.26 or later and a compiler with C++17 and OpenMP support |

Follow [Runtime image and container](./user_guide.md#runtime-image-and-container) to obtain the image and check its tag, ID and digest against the table. Other `v0.30.0rc2` images may contain different CANN operators. Apply the framework patches to `8fde6d4e` and replace the preinstalled vLLM Ascend with an editable installation.

### Hardware

The table lists the hardware configuration for the `GLM-5.3 W4A4C8` example.

| Device type | Model or specification |
| --- | --- |
| Inference devices | Eight Ascend 950 devices on one host, TP=1, DP=8 and EP=8 |
| Host memory | 112 GiB of DDR per worker for offloaded KV entries, 896 GiB for eight workers |
| Transport | UB devices with URMA support, matching drivers and device access permissions |

Before starting the KVAF CPU services, read `MemAvailable` (KiB) from `/proc/meminfo` on the host. Use `MemAvailable ÷ 1024 ÷ 1024 − 896` to estimate the remaining memory in GiB after reserving the KV budget. Allow for peak additional usage by model loading, runtime workspaces and other processes. Leave headroom for the operating system. If you change the worker count or `kvaf_ddr_size_gb`, replace 896 with the product of the two values.

### Operating system

| Operating system | Version | Scope |
| --- | --- | --- |
| openEuler | 24.03 LTS SP4 | Container OS for the eight-device example with 128 routed experts, fused fetching, next-layer prefetch and MTP3 |

## Usage Notes

- Different builds of the same CANN release may include different operator binaries. Use matching torch-npu and triton-ascend packages. Check short requests and long-context fetches before measuring performance.
- The default build requires an AICPU cross-compiler, device-side securec and write access to the CANN package and configuration directories.
- The eight KVIP patches supply the operator source. By default, the installer downloads KVAF and checks the Git revision. If the remote is unavailable, follow [Use local repositories](./user_guide.md#use-local-repositories) to specify a local KVAF checkout.
- Apply the framework and KVIP patches in different directories. If `KVIP/` already exists, use a new working directory to preserve local changes.
- Offload is disabled by default in the framework and enabled by default in the example launch script. Use Model Runner V1. Set pipeline parallelism, prefill context parallelism and decode context parallelism to 1.
- In `scripts/start_vllm_server.sh`, `kvaf_decode_backend` selects the decode fetch path. The example defaults to fused fetching with `li_fetch`. To check index computation and KV fetching separately, use `batch_get`. See [Requirements and limitations](./feature_introduction.md#requirements-and-limitations) for the index head count, batch size and hot cache limits for fused fetching.
- The example enables next-layer prefetch. With `kvaf_transport_backend=aiv_direct`, the first layer of each group reads missing KV entries directly by address over URMA. Subsequent layers use `aicpu_gather` for prefetching. With `li_fetch`, choose `aiv_direct` or `aiv_gather` for the first layer, or set `auto` to select between them. See [Configuration parameters](./user_guide.md#configuration-parameters).

## v0.30.0rc2

### Change Description

| Type | Feature | Change |
| --- | --- | --- |
| Added | Target model KV offload | Write complete KV pages to DDR during prefill and periodically write back new complete pages during decoding. |
| Added | Sequential fetching with `batch_get` | Use LIDU to map Top-K positions to HBM slots, deduplicate missing entries and call KVAF BatchGet. |
| Added | Fused fetching with `li_fetch` | Use LIFetchV2 to process requests in rounds and overlap fetching in one round with index scoring in the next. |
| Added | Service and verification scripts | Start the KVAF CPU services and the model service, check responses and measure KV fetches during decoding. |

### Resolved Issues

This is the first offload patch set for this version. There are no separate bug fixes to report.

## Related Documentation

| Document | Description | Format | Access |
| --- | --- | --- | --- |
| Release notes | Check runtime requirements, dependencies and scope | Markdown | [Version mapping](#version-mapping) |
| Installation and deployment guide | Apply patches, build operators and start services | Markdown | [Installation guide](./user_guide.md#environment-setup) |
| Development and debugging guide | Check operator inputs and outputs, fetch paths and parameter constraints | Markdown | [KVIP operator patches](./feature_introduction.md#kvip-operator-patches) and [Configuration parameters](./user_guide.md#configuration-parameters) |
| Verification guide | Check model responses and KV fetches, and revert patches if needed | Markdown | [Verification](./user_guide.md#verification) |
