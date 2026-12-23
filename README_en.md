# DSA KV offload for vLLM Ascend

[简体中文](./README.md) · [Feature introduction](./docs/en/feature_introduction.md) · [Installation](./docs/en/user_guide.md#environment-setup) · [User guide](./docs/en/user_guide.md) · [Release notes](./docs/en/release_notes.md)

This branch provides DeepSeek Sparse Attention (DSA) KV offload patches for vLLM Ascend `v0.30.0rc2` to reduce the device memory needed for KV history during long-context inference. The eight-device example uses a reduced `GLM-5.3 W4A4C8` checkpoint with 128 routed experts. It enables fused fetching, [next-layer prefetch](./docs/en/feature_introduction.md#how-it-works) and multi-token prediction with three speculative tokens (MTP3).

## Latest Updates

- 2026-12-22 — Added framework and KV Intelligence Plane (KVIP) operator patches, with [deployment and verification steps](./docs/en/user_guide.md) for sequential and fused fetching.

## Project Introduction

The target model's KV cache grows with the context length. Sparse attention reads only the positions selected by Top-K at each decoding step. Keeping the entire history on the device ties up memory even when the current step uses only a small portion of it.

With offload enabled, prefill writes complete KV pages to host memory (DDR). Frequently used and recent KV entries stay in device high-bandwidth memory (HBM). During decoding, the model reuses entries already on the device. KV Access Fabric (KVAF) fetches missing entries from DDR.

Layers in a group can share Top-K positions, but each layer needs its own KV entries. Prefetching those entries while the current layer computes attention can shorten the wait for the next layer. The reduced checkpoint retains the MTP layer to propose three tokens per round. When the target model accepts more of these tokens, it can generate the same output length in fewer decoding rounds.

### KVIP operator patches

Top-K returns positions in the token sequence. With KV offload enabled, attention also needs the device slot for each position. KV Intelligence Plane (KVIP) provides operators that map positions to slots. For example, two queries in the same request and layer may both select position 42. If that entry is missing, KVIP plans a single fetch and both queries reuse the result.

| Decode path | How the framework and operators work together |
| --- | --- |
| Sequential fetching with `batch_get` | The framework computes Top-K. LIDU looks up slots, deduplicates misses and allocates slots. The framework then calls KVAF BatchGet to fill them. |
| Fused fetching with `li_fetch` | LIFetchV2 divides a batch into rounds. Index scoring for the next round can proceed while KVAF fetches entries from the previous round. |

For the first deployment, keep `kvaf_decode_backend=li_fetch` at the top of `scripts/start_vllm_server.sh`. To check indexing, slot mapping and fetching separately, stop the model and KVAF CPU services, change the setting to `batch_get`, then restart the CPU services followed by the model service. See [Tuning recommendations](./docs/en/user_guide.md#tuning-recommendations) to compare the two paths.

### Installation

The example was verified on one host with 8 Ascend 950 devices. The 128-expert checkpoint matches the routed expert count per device in a full DP16 and EP16 deployment. Each MoE layer assigns 16 routed experts per device in both cases (128 ÷ 8 and 256 ÷ 16). See [Select the expert checkpoint](./docs/en/user_guide.md#select-the-expert-checkpoint) for checkpoint selection and two-host settings. Before installation, check the [runtime image and software versions](./docs/en/release_notes.md#software-versions) and the [model and parallelism requirements](./docs/en/feature_introduction.md#requirements-and-limitations).

Before startup, check `MemAvailable` in `/proc/meminfo` on the host. Reserve 896 GiB of host memory for KVAF alone (112 GiB per worker across eight workers). The remaining memory must cover peak additional usage during model loading and execution, including workspaces and other processes, with headroom for the operating system.

1. Use the [container command](./docs/en/user_guide.md#runtime-image-and-container) to mount the drivers, weights and dependencies. The default [online installation](./docs/en/user_guide.md#online-installation) downloads [BoostKit KVAF](https://gitcode.com/boostkit/kvaf.git) at `6fb3d707`. You can also [use local repositories](./docs/en/user_guide.md#use-local-repositories).
2. Apply the five [framework patches](./patch/vllm-ascend/) from the vLLM Ascend source root. Then apply the eight [KVIP operator patches](./patch/KVIP/) from its parent directory to create `KVIP/` alongside `vllm-ascend/`. Both sets are required.
3. After [building the framework and operators](./docs/en/user_guide.md#build-the-framework-and-operators), look for `CHECK_OK` and `KVIP and KVAF imports OK`. Once the services are running, follow the [verification steps](./docs/en/user_guide.md#verification) to check model responses, actual KV fetches on all eight workers and MTP3 token acceptance.

## Directory Structure

```text
vllm/
├── patch/
│   ├── vllm-ascend/                                      # Framework patches
│   │   ├── 0001-kvaf-config-layout-and-admission.patch   # Configuration, layout and admission
│   │   ├── 0002-kvaf-transfer-and-prefill.patch          # KV transfers and prefill writeback
│   │   ├── 0003-decode-hot-cache-and-prefetch.patch      # Hot cache and layer prefetch
│   │   ├── 0004-runner-sfa-and-graph.patch               # Model runner, attention and graphs
│   │   └── 0005-service-and-validation.patch             # Service startup and verification
│   └── KVIP/                                             # KVIP operator patches
│       ├── 0001-common-runtime.patch                     # Shared runtime and build scripts
│       ├── 0002-lidu.patch                               # Slot mapping and deduplication
│       ├── 0003-update-abc.patch                         # Tail ring buffer updates
│       ├── 0004-publish-pages.patch                      # DDR page address publication
│       ├── 0005-slot-lru.patch                           # CPU slot eviction policy
│       ├── 0006-lifetch-urma.patch                       # LIFetch URMA
│       ├── 0007-lifetch-ubmem.patch                      # LIFetch UBmem
│       └── 0008-lifetch-v2.patch                         # LIFetchV2 fused fetching
├── docs/
│   ├── zh/                                               # Chinese documentation
│   ├── en/                                               # English documentation
│   │   ├── feature_introduction.md                       # DSA KV offload overview
│   │   ├── user_guide.md                                 # Installation, startup and verification
│   │   ├── menu_vllm.md                                  # Documentation index
│   │   └── release_notes.md                              # Release notes
│   └── LICENSE                                           # Documentation license
├── LICENSE                                               # Code license
├── CC-BY                                                 # Documentation license terms
├── README.md                                             # Chinese overview
└── README_en.md                                          # English overview
```

## Release Notes

The framework patches target vLLM Ascend `v0.30.0rc2` with vLLM `v0.30.0`. Apply each patch set in numerical order, starting at `0001` in each directory. Check the [release notes](./docs/en/release_notes.md) for software and hardware requirements before installation.

## Documents

| Document Name | Description |
| --- | --- |
| [Feature introduction](./docs/en/feature_introduction.md) | Learn how KV writeback and fetching work, which operators are involved and when to use offload. |
| [Installation guide](./docs/en/user_guide.md#environment-setup) | Check dependencies, apply both patch sets, build and verify the installation. |
| [Documentation index](./docs/en/menu_vllm.md) | Find installation, configuration, verification and troubleshooting steps by task. |
| [Release notes](./docs/en/release_notes.md) | Check framework, operator and transport versions and usage restrictions. |
| [DSA KV offload user guide](./docs/en/user_guide.md) | Select the checkpoint, start services, verify KV fetches during decoding and troubleshoot problems. |

## Contribution Statement

Report problems or request features in [Issues](https://gitcode.com/boostkit/vllm/issues). For runtime issues, include the framework version, patch numbers, fetch path and steps to reproduce. See the [BoostKit contribution guide](https://gitcode.com/boostkit/community/blob/master/docs/contributor/contributing.md) before submitting code. Use [Discussions](https://gitcode.com/boostkit/community/discussions) for technical questions.

## License

The code uses the [Apache License 2.0](./LICENSE) and the documentation uses [CC BY 4.0](./docs/LICENSE). The KVIP patches retain the applicable notices in `KVIP/LICENSE` and `KVIP/LICENSE-CANN`.

## Change History

| Document Version | Date | Description |
| --- | --- | --- |
| 01 | 2026-12-22 | Initial release of the DSA KV offload patches and documentation. |
