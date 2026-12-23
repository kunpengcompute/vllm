# DSA KV offload for vLLM Ascend

DSA KV offload reduces device memory use during long-context inference. The target model stores complete historical KV pages in host memory. During decoding, the device fetches only the entries selected by Top-K that are missing from its cache. This guide describes how the framework writes and fetches KV data, how KVIP operators work together and where the feature applies.

[User guide](./user_guide.md) · [Documentation index](./menu_vllm.md) · [Change history](./release_notes.md#change-history) · [简体中文](../zh/feature_introduction.md)

## Overview

DeepSeek Sparse Attention (DSA) uses a bounded number of historical positions per decoding step even as the full KV cache grows with the context. With offload enabled, host DDR holds complete pages. High-bandwidth memory (HBM) on the device holds recent entries and a hot cache for each offloaded request.

Consider one layer of a single request. At 656 bytes per token, 131072 positions occupy 82 MiB. A hot cache of 11264 positions occupies about 7.05 MiB, freeing HBM for other requests. These figures cover only historical KV data. The tail buffer, index, page tables and workspaces also consume memory.

These patches target vLLM Ascend `v0.30.0rc2` with vLLM `v0.30.0`. The framework disables offload by default. The launch script for the eight-device example enables offload, fused fetching, next-layer prefetch and multi-token prediction with 3 draft tokens per step (MTP3). It uses a reduced 128-expert `GLM-5.3 W4A4C8` checkpoint.

## How it works

Without offload, the target model keeps its entire KV cache in HBM. Once the Lightning Indexer (LI) selects the Top-K positions, the sparse attention operator (SFA) reads the corresponding KV entries through the page table. With offload enabled, some positions remain in HBM and others reside only in DDR. Before SFA can read the entries, the framework must map every selected position to an available HBM slot.

1. **Write back during prefill.** The framework allocates DDR pages to the request and passes each layer's complete KV pages to KVAF (KV Access Fabric) for writeback. It publishes the DDR addresses once the writes finish. The last partial page stays in the on-device ABC ring buffer for the sequence tail.
2. **Fetch during decoding.** At each step, the framework writes new KV entries to ABC. It reads selected positions directly from the hot cache or ABC on a hit. For misses, it removes duplicates and allocates hot cache slots, then KVAF fetches the missing entries. A least recently used (LRU) policy determines the eviction order.
3. **Compute attention layer by layer.** Layers in the same group can share Top-K positions. Each layer has its own KV data and must fetch it separately. With next-layer prefetch enabled, the framework can fetch the next layer's KV data while SFA runs on the current layer.
4. **Continue writing back.** The framework periodically writes complete pages from ABC to DDR once their contents are stable. It keeps the corresponding HBM mappings until the transfer finishes so that subsequent writes cannot overwrite data in flight.

### KVIP operator patches

KVIP (KV Intelligence Plane) provides specialized operators for decode offload. LI returns token positions within a sequence. SFA needs the device slots that hold the corresponding KV entries. KVIP maps the positions to slots and generates a fetch plan.

Two queries in the same request and layer both select position 42. Positions 7 and 91 are already in HBM, so both queries reuse slots 3 and 8. KVAF fetches position 42 from DDR once and writes it to slot 5. Both queries then read that slot.

![Both queries select position 42 and share HBM slot 5 after a single fetch](../images/kvip-decode.png)

| Operator | Inputs | Role in offload | Outputs or usage |
| --- | --- | --- | --- |
| LIDU | Top-K positions selected by LI and cache mappings | Looks up positions, removes duplicates and allocates slots | Returns slots, miss counts and descriptors. The framework calls KVAF BatchGet to fetch missing entries |
| LIFetch | Queries, index cache and cache mappings | Computes Top-K in segments, prefetches candidates and fetches any remaining misses once the selection is final | URMA and UBmem implementations are available for operator-level testing |
| LIFetchV2 | Queries, the model's paged index cache and cache mappings | Processes a batch in rounds, scoring the next round while fetching KV entries for the previous one | Returns usable slots for the current layer. The framework uses this operator on the `li_fetch` path |

Sequential fetching waits for Top-K selection across the batch before reading KV entries. LIFetchV2 processes the batch in rounds. In each round, Score computes relevance scores, Post selects the Top-K positions and queues misses, and Fetch reads the missing entries into their target slots.

The Fetch stage supports two transport backends. With `aiv_direct` (Direct), the device reads individual KV entries by address. With `aiv_gather` (AIV Gather), the CPU first gathers scattered entries into a contiguous buffer for the device to read in batches. The example uses `aiv_direct`.

The framework also maintains cache state around each fetch. UpdateABC updates position-to-slot mappings as new tokens enter the tail ring buffer. PublishPages publishes DDR page addresses after writeback. SlotLRU maintains the eviction order on the CPU when the hot cache fills. Install these components together with the fetch operators listed in the [KVIP patch list](./user_guide.md#kvip-patch-list).

## Use cases

| Scenario | Recommended path | Considerations |
| --- | --- | --- |
| Check Top-K selection, slot mapping and DDR fetching separately | Use `batch_get` to inspect LI, LIDU and BatchGet in sequence | Use this path for comparison. Start with the fused configuration below |
| Requests in a batch spend considerable time waiting for KV data | Use `li_fetch` to overlap scoring and fetching with LIFetchV2 | Small batches or few misses leave little room for overlap. Compare both paths with the same inputs and parallelism settings |

The example sets both `kvaf_resident_threshold` and `kvaf_logical_history_to_target_ratio` to 0. It reserves 11264 fixed historical slots per request per layer. A selected entry requires a DDR fetch only if both the hot cache and the tail buffer miss.

## Requirements and limitations

| Item | Requirements |
| --- | --- |
| Hardware and deployment | This guide covers eight Ascend 950 devices on a single host. Transfers between host DDR and the devices use URMA. The host needs working UB devices, drivers and access permissions |
| Model | The example uses a reduced `GLM-5.3 W4A4C8` checkpoint with 128 routed experts and one MTP layer. The implementation requires a DSA Top-K of 2048, 128 tokens per page and packed C8 KV entries of 656 bytes per token for the target model |
| Inference and parallelism | Only Model Runner V1 supports this integration. Set the pipeline, prefill context and decode context parallel sizes to 1. The example uses tensor parallelism TP=1 and data parallelism DP=8 with expert parallelism EP=8 |
| Multi-token prediction (MTP) | Each request supports 1–4 queries per step, including the target model's current query. The example uses 3 speculative tokens. The indexer and draft model caches stay in HBM |
| Feature combinations | Choose one decode path per launch. `li_fetch` uses URMA Direct or AIV Gather. The UBmem implementation of LIFetch has not been tested end to end in this example |
| Fused fetching | `li_fetch` requires 32 index heads. Each worker supports `max_num_seqs` of 1–32, `max_model_len` of 1–524288 and a hot cache of up to 65536 tokens. The indexer's keys and scales must each be contiguous, using FP8 E4M3FN and FP32 respectively |
| Memory | The 8 workers reserve 112 GiB of host DDR each for KV data, or 896 GiB in total. Estimate additional memory as described below. Automatic ratio-based HBM allocation cannot be combined with an explicit `kv_cache_memory_bytes` value |
| Network | The example uses HTTP port 8080, DP RPC port 13389 and KVAF CPU ports 28880–28887. Check port availability, the network interface address and the UB device order before startup |

**Host memory estimate.** Before starting the KVAF CPU services, read `MemAvailable` in KiB from `/proc/meminfo` on the host. Estimate the remaining capacity in GiB as `MemAvailable / 1024 / 1024 − 896`. It must cover additional peak memory use during model loading and inference, including workspaces and other processes, plus a system reserve. Check free memory on each NUMA node against the CPU service placement. The 896 GiB figure covers KV data alone.
