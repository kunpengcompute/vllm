# vLLM Ascend DSA KV 卸载特性介绍

DSA KV 卸载用于降低长上下文推理的显存占用。主模型把完整的历史 KV 页保存在主机内存中，解码时只回取 Top-K 选中且卡上缺失的 KV。本文介绍 KV 的写回与回取流程、KVIP 算子的分工和使用限制。

[使用指南](./user_guide.md) · [文档导航](./menu_vllm.md) · [修改记录](./release_notes.md#修改记录) · [English](../en/feature_introduction.md)

## 特性概述

DSA（DeepSeek Sparse Attention）每步只用 Top-K 选中的历史位置计算注意力。随着上下文变长，完整 KV 所占的空间持续增长，单步用到的位置数却有上限。启用卸载后，主机 DDR 保存完整页，卡上 HBM 为卸载请求保留近期生成的 KV 和经常访问的历史 KV。

以一个请求的一层为例，按每个 token 的 KV 占 656 字节计算，131072 个位置需要 82 MiB。热区保留 11264 个位置约需 7.05 MiB，腾出的 HBM 可以用于其他请求。这里比较的是历史 KV 的数据量，实际占用还包括尾部缓存、索引、页表和工作区。

本特性基于 vLLM Ascend `v0.30.0rc2` 和 vLLM `v0.30.0`。框架默认关闭卸载。8 卡示例使用 `GLM-5.3 W4A4C8` 的 128 专家裁剪权重，启动脚本默认开启卸载、融合取数、拆层预取和多 token 预测（MTP3，每轮预测 3 个 token）。

## 工作原理

原有流程把主模型的完整 KV 保存在 HBM。Lightning Indexer（LI）选出 Top-K 后，稀疏注意力算子（SFA）通过页表读取对应的 KV。开启卸载后，同一段历史中有些位置还在 HBM，有些只有 DDR 里有。框架要在 SFA 读取之前，把选中的位置对应到可用的 HBM 槽位。

1. **Prefill 写回。** 框架给请求分配 DDR 页，把各层算出的完整 KV 页交给 KVAF（KV Access Fabric）写回。写回完成后发布 DDR 地址。未满一页的数据留在卡上的尾部环形缓存（ABC）。
2. **Decode 取数。** 框架每轮把新增 KV 写进 ABC。对于选中的历史位置，命中热区或 ABC 时直接读取。缺失时先去重，分配热区槽位，再由 KVAF 回取数据。旧槽位的替换顺序由最近最少使用策略（LRU）维护。
3. **逐层计算。** 同一组的层可以共享 Top-K 位置。每层的 KV 内容不同，仍需分别取数。打开拆层预取后，当前层计算 SFA 时可以提前读取下一层需要的 KV。
4. **继续写回。** 框架定期把 ABC 中已经稳定的完整页写回 DDR。写回尚未完成时，继续保留对应的 HBM 映射，避免后续写入覆盖仍在传输的数据。

### KVIP 算子补丁

KVIP（KV Intelligence Plane）为解码卸载提供了一组专用算子。LI 给出 token 在序列里的位置，SFA 需要知道对应的 KV 在卡上哪个槽位。KVIP 把这两者对应起来，并生成回取计划。

同一请求、同一层的2 条查询都选中了位置 42。位置 7 和 91 已在 HBM 中，直接复用槽位 3 和 8。位置 42 只需从 DDR 读回一次，写入槽位 5 后，2 条查询都用这个槽位。

![2 条查询都选中位置 42，回取一次后共用 HBM 槽位 5](../images/kvip-decode.png)

| 算子 | 输入 | 在卸载流程中做的事 | 输出或使用位置 |
| --- | --- | --- | --- |
| LIDU | LI 已选出的 Top-K 位置及缓存映射 | 查表、去重、分配槽位 | 输出槽位、缺失数量和描述符，框架调用 KVAF BatchGet 回取 |
| LIFetch | 查询、索引缓存和缓存映射 | 分段算 Top-K，提前读取候选 KV，结果确定后补齐缺失项 | 提供 URMA 和 UBmem 两种实现，用于算子级验证 |
| LIFetchV2 | 查询、模型的分页索引缓存和缓存映射 | 把一批请求分轮处理，前一轮回取 KV 时，下一轮继续打分 | 返回本层可用的槽位，框架的 `li_fetch` 路径使用此算子 |

分步取数要等整批请求算完 Top-K，才开始回取。LIFetchV2 把一批请求分成多轮，每轮依次执行 Score、Post 和 Fetch。Score 计算相关性，Post 选出 Top-K 并将缺失项写入队列，Fetch 执行回取计划，把 KV 写到目标槽位。

Fetch 阶段可以选择两种传输方式。`aiv_direct`（Direct）按地址逐项读取 KV。`aiv_gather`（AIV Gather）先由 CPU 把分散的 KV 整理到连续缓冲区，再由设备分批读取。示例使用 `aiv_direct`。

框架还要在前后两步维护缓存。新 token 写入尾部环形缓存时，UpdateABC 更新位置和槽位的对应关系。完整页写回结束后，PublishPages 发布 DDR 页地址。热区满时，CPU 端的 SlotLRU 维护可替换槽位的顺序。这些功能和取数算子一起安装，见 [KVIP 补丁清单](./user_guide.md#kvip-补丁清单)。

## 使用场景

| 场景 | 选择依据 | 使用边界 |
| --- | --- | --- |
| 逐步排查 Top-K 选择、槽位映射和 DDR 回取 | 用 `batch_get` 分别检查 LI、LIDU 和 BatchGet | 作为分步对照，首次部署沿用下文的融合配置 |
| 一批请求中，等待回取的时间较长 | 使用 `li_fetch`，让 LIFetchV2 重叠打分和取数 | 小批量或缺失很少时，重叠空间有限。用相同输入和并行配置比较两条路径 |

示例把 `kvaf_resident_threshold` 和 `kvaf_logical_history_to_target_ratio` 都设为 0，按固定槽位管理热区。每个请求每层预留 11264 个历史槽位。只有 Top-K 选中的 KV 在热区和尾部缓存中都找不到时，才需要从 DDR 回取。

## 约束与限制

| 项目 | 要求 |
| --- | --- |
| 硬件和部署 | 本文覆盖单机 8 张昇腾 950 的部署，主机 DDR 与设备之间使用 URMA。需要可用的 UB 设备、驱动和对应的访问权限 |
| 模型 | 示例使用 `GLM-5.3 W4A4C8` 的 128 专家裁剪权重，保留 1 层 MTP。当前实现要求 DSA Top-K 为 2048，每页 128 个 token，主模型使用 packed C8 KV，每个 token 656 字节 |
| 推理与并行 | 仅接入 Model Runner V1。流水线并行、预填充上下文并行和解码上下文并行的大小均须为 1。示例使用张量并行 TP=1、数据并行 DP=8、专家并行 EP=8 |
| 多 token 预测（MTP） | 每轮每个请求支持 1～4 个查询，包含主模型当前查询。示例使用 3 个推测 token。Indexer 和草稿模型的缓存留在 HBM |
| 功能组合 | 两种 Decode 路径每次启动选一种。`li_fetch` 使用 URMA Direct 或 AIV Gather。UBmem 版本的 LIFetch 未在本例中做整网验证 |
| 融合取数 | `li_fetch` 要求 32 个索引头。每个 worker 的 `max_num_seqs` 为 1～32，`max_model_len` 为 1～524288，热区上限为 65536 个 token。Indexer 的键和缩放系数须连续存储，类型分别为 FP8 E4M3FN 和 FP32 |
| 内存 | 8 个工作进程各用 112 GiB 主机 DDR 存放 KV，合计 896 GiB。按下文方法核算额外内存。启用自动 HBM 比例分配时不能同时指定 `kv_cache_memory_bytes` |
| 网络 | 示例使用 HTTP 端口 8080、DP RPC 端口 13389、KVAF CPU 端口 28880～28887。先检查端口占用、网卡地址和 UB 设备顺序 |

**主机内存估算。** 启动 KVAF CPU 服务前，读取宿主机 `/proc/meminfo` 中的 `MemAvailable`（KiB）。按 `MemAvailable ÷ 1024 ÷ 1024 − 896` 估算分配 KV 后的可用内存（GiB）。剩余内存需覆盖模型加载、运行时工作区和其他进程的新增峰值，并留出系统余量。还需按 CPU 服务与 NUMA 节点的绑定关系检查各节点的可用内存。896 GiB 仅为本例的 KV 预算。
