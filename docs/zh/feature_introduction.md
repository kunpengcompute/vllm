# 特性介绍

本文档介绍鲲鹏 BoostKit vLLM-ops 面向 vLLM 0.23.0 及天数 CoreX 5.0.0 vLLM 0.23 的 CPU 侧优化特性，包括主机侧路径优化、ILU Attention 元数据主机侧快路径、Compact Greedy 与独立输出头小图、鲲鹏 GPU 亲和性插件、CPython 特定工作负载 PGO + LTO、mimalloc 内存分配器调优和代码段透明大页（hugetext），说明各特性的基本概念、软件架构、规格、应用场景和原理描述，适用于需要了解和使用 vLLM 推理性能优化的用户。

| 特性 | 主要作用 | 默认状态 |
| --- | --- | --- |
| 主机侧路径优化 | 减少 `GPUModelRunner` 每步前后的主机侧 Python 和 NumPy 开销 | 关闭 |
| ILU Attention 元数据主机侧快路径 | 在主机侧推导 ILU Attention 元数据，消除阻塞的设备到主机读取 | 继承 `VLLM_HOST_OPT`，默认关闭 |
| Compact Greedy 与独立输出头小图 | 减少 TP 汇聚通信量，并用独立小图捕获输出头计算 | 关闭 |
| 鲲鹏 GPU 亲和性插件 | 自动发现设备到 NUMA 节点的映射并交给 vLLM 绑定 | `KPAFFINITY_MODE` 默认 `auto`，仅在传入 `--numa-bind` 时介入 |
| CPython 特定工作负载 PGO + LTO | 基于真实 vLLM 推理负载优化 CPython 解释器 | 构建阶段生效 |
| mimalloc 内存分配器调优 | 替换 CPU 侧默认内存分配器，降低多线程分配开销 | 运行时通过 `LD_PRELOAD` 使能 |
| 代码段透明大页（hugetext） | 把共享库代码段迁移到匿名 2 MiB 大页映射 | 运行时通过环境变量使能 |

## 主机侧路径优化

### 简介

使用 CUDA Graph 时，一个 decode 步是一次 Graph launch，前后是 Python 和 NumPy 代码：准备输入、上传逐请求的元数据、记录采样得到的 token。在 ARM64 主机驱动加速卡的场景下，这部分工作在每一步中占有可测量的比例。

主机侧路径优化针对 `GPUModelRunner` 每步前后的主机侧工作提供四项优化，减少这部分开销。设备侧计算的值与原来相同，每项功能要么产出与原代码完全一致的结果，要么把这一步交给原代码执行。四项功能默认关闭，开关和验证方法见[安装指南](./installation_guide.md)和[快速入门](./quick_start.md)。

### 软件架构

`GPUModelRunner` 在初始化末尾、预热和 Graph 捕获之前创建一个 `HostOpt`。模式通过 `vllm.envs` 解析。缓存的 decode 模板、arena 和诊断计数器归属于该 runner。导入模块没有副作用：配置解析、原生代码加载和状态创建都发生在 runner 构造时。日志使用 `vllm.logger.init_logger`。

准入分两级：

- arena 绑定之后检查一次：模型级输入布局、bookkeeping 的容器类型、runner 的 position 缓冲区。
- 每一步检查：请求 embedding、当前数组视图、设备填充条件、采样 token 数据。

`bookkeeping` 还会检查当前的 `InputBatch` 是否是准入时的对象。KV cache 初始化可能替换这个对象，此时执行原提交逻辑，`status()["reasons"]` 报告 `input batch replaced after admission`。

`positions` 在第一次见到正在使用的 `InputBatch` 时绑定它的 block table，batch 被替换后重新绑定。如果 batch 的布局未知，或缓冲区分配失败，该功能对这个 runner 关闭。此后执行设备侧计算，`status()` 报告 `positions` 未激活及原因，并记录一条 warning 日志。

`RequestMetadataArena` 继承 `CpuGpuBuffer`，复用它的存储分配和拷贝。四个字段及其提交点仍属于 worker 输入准备的约定。

未支持的 runner 子类保持原路径。`CPUModelRunner` 和 `XPUModelRunner` 在 `VLLM_HOST_OPT=on` 时四项功能仍然关闭，没有报错。`runner.host_opt.status()["reasons"]` 对每个被请求的功能报告 `unsupported model runner`，启动日志中有同样的原因。

`bookkeeping` 需要 `vllm._host_opt_native` 扩展。它由 `CMakeLists.txt` 从 `csrc/host_opt_native.cpp` 构建，是 limited API 扩展，最低版本 3.11，一个二进制可用于 CPython 3.11 及之后的版本。`Py_buffer` 和 `PyObject_GetBuffer` 从 3.11 起进入 limited API，数组通过 buffer 协议传入。构建目标使用共享的 `define_extension_target` 辅助函数，并带 `NO_TORCH` 选项，保留 Python ABI 命名和安装方式，去掉隐式的 Torch 链接。没有扩展的构建可以正常使用，此时 `bookkeeping` 报告自己不可用并保持关闭，其余三项功能不需要扩展。

### 规格

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `VLLM_HOST_OPT` | `off` | 总开关，取值为 `off`、`on` 或 `verify` |
| `VLLM_HOST_OPT_INPUTS` | 继承 `VLLM_HOST_OPT` | 控制 inputs 功能 |
| `VLLM_HOST_OPT_ARENA` | 继承 `VLLM_HOST_OPT` | 控制 arena 功能 |
| `VLLM_HOST_OPT_BOOKKEEPING` | 继承 `VLLM_HOST_OPT` | 控制 bookkeeping 功能 |
| `VLLM_HOST_OPT_POSITIONS` | 继承 `VLLM_HOST_OPT` | 控制 positions 功能，依赖 arena |
| `VLLM_HOST_OPT_ARENA_MAX_REQS` | `2048` | arena 支持的请求数上限 |
| `VLLM_HOST_OPT_DIAGNOSTICS` | `0` | 设为 1 或 on 时开启诊断计数 |

单项开关优先于 `VLLM_HOST_OPT`，模式名不区分大小写，非法值或空值在 runner 解析配置时报错。

四项功能及其作用如下：

| 功能 | 作用 |
| --- | --- |
| `inputs` | 在结果未被使用的 decode 步上跳过一次 token gather。 |
| `arena` | 把四个逐请求元数据数组合并为一次上传。 |
| `bookkeeping` | 用一次原生调用记录整个 batch 的采样 token。 |
| `positions` | 在主机侧计算 position、序列长度和 slot mapping。 |

### 应用场景

适用于使用 GPU model runner 运行 vLLM V1 推理服务、且主机侧 Python 和 NumPy 准备开销占比较高的场景，特别是使用 CUDA Graph、异步调度和 tensor parallel 的 decode 推理。`CPUModelRunner` 和 `XPUModelRunner` 不适用。

### 原理描述

#### inputs 跳过结果未被使用的 gather

`GPUModelRunner._prepare_inputs` 末尾有一段 CPU 代码：用 `np.repeat` 展开请求索引，推导累计边界和请求内位置，构造读取索引，再用 `torch.index_select` 把 token 收集到 `input_ids.cpu`。

在异步调度下，如果某一步的所有请求都延续自上一轮，这次 gather 的结果没有被使用：`_bookkeeping_sync` 为延续的请求在主机 token 表中写入占位值 `-1`，采样得到的 token 留在设备上的 `prev_sampled_token_ids` 中；`_prepare_input_ids` 在设备上把它拷入 `input_ids.gpu`，当所有请求都能在上一轮的索引中找到时，它跳过 `input_ids.cpu` 的上传。

在这些步上，本功能跳过 gather。两个只依赖 batch 形状的数组取自缓存，`query_pos` 填零，因为每个请求只有一个 token 时请求内位置都是 0。实现只用 Python 和 NumPy，不需要扩展。准入要求同时满足：异步调度已生效、这一步每个请求恰好调度一个 token、没有 speculative token、每个请求都在上一轮的请求索引中。准入判断在这段 CPU 代码之前执行，未通过的步执行原代码。

#### arena 四次元数据上传合并为一次

同一个方法分别上传四个逐请求的小数组：`query_start_loc`、`discard_request_mask`、`num_computed_tokens` 和 `num_scheduled_tokens`。每次 `copy_to_gpu` 的开销是两次 `slice`、两次 `as_strided`、一次 `copy_` 和一次 `cudaMemcpyAsync`，与数据量无关。

本功能在 worker 启动时分配一个缓冲区。每个字段在其中保有自己的连续、自然对齐的类型化视图，现有的读写方（`.np`、`.cpu`、`.gpu`）无需改动。每一步按原顺序计算各字段，然后上传一次，顺序为：主机侧的值全部写完，执行一次合并上传，设备侧首次读取。绑定发生在预热和 Graph 捕获之前。

speculative decoding、异步 speculative decoding 和 elastic expert parallelism 下本功能保持关闭。请求数超过 `VLLM_HOST_OPT_ARENA_MAX_REQS` 时也保持关闭，因为每步上传的是整个缓冲区，而节省固定为三次 API 调用。arena 未绑定时，四个调用点执行原来的上传；分配失败时它们的缓冲区保持不变。

#### bookkeeping 一次调用提交整个 batch

`GPUModelRunner._bookkeeping_sync` 逐请求循环。每个请求要选出待记录的 token，根据 `num_tokens_no_spec` 确定写入位置，检查模型长度上限，写 `token_ids_cpu`，置 `is_token_ids`，递增计数，再追加到该请求的 `output_token_ids`。

本功能用一次对 `vllm._host_opt_native` 的调用取代这个循环。调用先校验全部输入，再写三个 CPU 数组，最后返回每个请求需要追加的 token。追加操作保留在 Python 中。校验在第一次写入之前完成，被拒绝的调用不会改动任何缓冲区。写入是 `memcpy`，目标缓冲区的 dtype、形状、连续性、别名和边界都已检查。追加放在最后，与原循环的顺序一致。同步结果中每个请求多于一个 token 时，执行原循环。

#### positions 用主机镜像计算输入布局

上传完成后，`GPUModelRunner._prepare_inputs` 每一步都用几个小的设备算子构造三个设备缓冲区，这些算子在已捕获的 Graph 之外：

```text
positions = num_computed_tokens[req_indices].to(int64) + query_pos
seq_lens  = num_computed_tokens[:n] + num_scheduled_tokens ; 尾部清零
slot_mapping: 每个 KV cache group 一个 kernel，同时填充未使用的尾部
```

`req_indices` 和 `query_pos` 两次上传只服务于第一行。这些计算的输入在主机上都有：设备上的 `num_computed_tokens` 由 arena 从 `InputBatch.num_computed_tokens_cpu` 上传，本路径读取同一个数组；`optimistic_seq_lens_cpu` 在同一函数的前面已经算出，等于 `seq_lens` 的结果，包括尾部的零；每个 block table 及其 slot mapping 都是带 NumPy 镜像的 `CpuGpuBuffer`。

本功能用 NumPy 算出三个结果并上传：前 `total` 个 position、整个 `seq_lens`、每个 group 的前若干个 slot。两次辅助上传和设备算子被跳过。三次上传是独立的调用，arena 的合并上传不变。

context-parallel world size 为 1 时，slot-mapping kernel 的本地性判断恒为真，本地偏移就是块内偏移。slot 等于 `block_number * block_size + offset`，block 号是 `int32`，乘积用 `int64` 计算。原 kernel 每一步都用填充值重写整个尾部，主机路径在绑定时把设备缓冲区整体填充一次，之后记录前面有多少个 slot 存有真实值。稳定的 decode 步每个请求上传一个 slot；token 数比上一步少时，只在差出来的区间写填充值。

本功能依赖 arena。block table 使用 context parallelism，或 block table 的布局与 `CpuGpuBuffer` 不同时，保留设备侧计算。设备 kernel 读取 block table 时没有边界检查，超出表宽的 position 会读到下一个请求的行。主机路径在任何设备写入之前检查范围，越界时抛出契约错误，因为越界的 position 属于调度器不变量被破坏。`verify` 在执行原 kernel 之前做同样的检查。

#### verify 模式

`verify` 在运行时把快路径与原路径对照，发现差异即抛出异常。`arena` 和 `bookkeeping` 执行原计算，比较它产生的 CPU 状态；`inputs` 没有可供比较的 `input_ids`，它检查跳过 gather 所依赖的不变量，即跳过了 gather 的步上没有发生主机上传；`positions` 保留设备侧计算，把主机结果写入影子设备缓冲区，每步之后比较 position、`seq_lens` 和每个 group 的完整 slot mapping，比较范围包含增量维护的填充区。

### 性能

测试环境为 ARM64 主机、4 张加速卡、tensor parallel 4、Qwen3-32B-W8A8、async 开启、prefix caching 关闭、仅 decode 捕获 Graph、输入 128 token、输出 128 token、100 个请求、并发 8。指标是正式测量窗口内主机侧代码的耗时，四个 rank 取均值，同步等待时间不计入。

| 配置 | Host CPU 开销（s） | 开销变化 | 输出吞吐（token/s） | 吞吐变化 | 平均 TPOT（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全关 | 4.078 | 0.00% | 330.28 | 0.00% | 21.833 |
| `inputs` | 3.980 | −2.40% | 330.31 | +0.01% | 21.835 |
| `arena` | 4.004 | −1.82% | 330.71 | +0.13% | 21.803 |
| `arena` + `positions` | 3.800 | −6.81% | 330.99 | +0.22% | 21.785 |
| `bookkeeping` | 3.989 | −2.18% | 330.02 | −0.08% | 21.856 |
| 四项全开 | 3.668 | −10.04% | 331.06 | +0.24% | 21.780 |

四项全开时，Host CPU 开销减少 409.6 ms，降幅 10.04%，输出吞吐提高 0.24%。每个数字都是单次观测，吞吐和时延的变化需要重复运行确认。

## ILU Attention 元数据主机侧快路径

### 简介

`IluFlashAttentionMetadataBuilder.build` 中的派生量改在主机侧计算，数据来自 model runner 已经维护的 CPU 镜像。原实现用设备算子推导这些量，再用两次 `.item()` 把两个最大值读回主机。本特性默认关闭，继承 `VLLM_HOST_OPT` 的取值。

### 软件架构

本特性适用于分发版 `vllm 0.23.0+corex.5.0.0`，目标文件为 `vllm/v1/attention/backends/ilu_flash_attn.py`。`ilu_flash_attn.py` 是厂商为该后端新增的文件，共 1399 行，上游没有对应 commit，因此用文件摘要标识基线。补丁为 `patches/0001-corex-host-opt-metadata-ilu.patch`，原生扩展为 `vllm._host_opt_meta_native`，源码在 `native/` 目录。

快路径在准入时使用 runner 已有的精确镜像 `query_start_loc_cpu` 和 `_seq_lens_cpu`，在 CPU 上算出累计 key 边界、prefill 相对边界、decode 累计长度和两个最大值，去掉对 `.item()` 的数据依赖，再把设备需要的数组合并成一次主机到设备上传。打包由 `native/native.c` 完成：对镜像做一次遍历，写入一个打包的 `int32` 缓冲区。调用方用一次拷贝取代原来的十二次 kernel launch 和两次设备读取。该文件只用 CPython C API 和 buffer 协议，无 torch、NumPy 或厂商头文件依赖，无设备访问。prefill 的 query 边界张量保持原 query 张量的 dtype，int64 的 query 边界需要在设备侧对打包的 int32 视图做一次 cast，int32 路径无此步骤。

### 规格

| 项目 | 值 |
| --- | --- |
| 分发版 | `vllm 0.23.0+corex.5.0.0` |
| 目标文件 | `vllm/v1/attention/backends/ilu_flash_attn.py` |
| 补丁前 SHA256 | `469e7198cfeb81135a7e043fa7ad885d8433571c7a629f30bd3057eff16e36cd` |
| 补丁后 SHA256 | `04049f511f8b2f3d0986d3494f70f5d596a409edc0ad3329aa48acd6e1b6a945` |
| 补丁 | `patches/0001-corex-host-opt-metadata-ilu.patch` |
| 原生扩展 | `vllm._host_opt_meta_native`，源码在 `native/` |
| 环境变量 `VLLM_HOST_OPT_METADATA` | `off`、`on` 或 `verify`，默认继承 `VLLM_HOST_OPT`，后者默认 `off` |
| 环境变量 `VLLM_HOST_OPT_DIAGNOSTICS` | `0` 或 `off` 关闭，`1` 或 `on` 开启，默认 `0` |

### 应用场景

适用于使用 CoreX 5.0.0 分发版 vLLM 和 ILU Attention 后端的推理服务，特别是 decode 步占比高、主机侧元数据组装存在阻塞设备到主机读取的场景。

### 原理描述

原来的 `build()` 拿到 `CommonAttentionMetadata` 之后，在设备上推导累计 key 边界、decode/prefill 切分、prefill 的零基 query/key 边界、decode 的累计长度和两个最大值。两个最大值各用一次 `.item()` 取回主机，这是阻塞的设备到主机读取，位于主机侧元数据组装的中间。

快路径的处理顺序为：保持原有的 decode/prefill 切分规则；在 CPU 上算出累计 key 边界、prefill 相对边界、decode 累计长度和两个最大值，去掉对 `.item()` 的数据依赖；把设备需要的数组合并成一次主机到设备上传；组装与原来语义相同的后端元数据，交回原执行流程。

出现下列任一情况时，`build()` 按原路径执行，额外开销为一次模块全局变量读取：

- 功能关闭，或扩展缺失，或扩展与构建器的打包布局约定不一致（导入时检查一次）。
- 构建器是本改动未审阅过的子类。
- 启用了 decode context parallelism 且并行度大于 1。
- 存在 cascade attention 公共前缀。
- runner 的 CPU 镜像缺失，或 dtype 不在接受的整数类型内。
- 某个派生值超出 `int32` 范围。

准入按步判断，某一步回退后，后续步骤条件满足时仍走快路径。

### 性能

测试环境为 `vllm 0.23.0+corex.5.0.0`、torch `2.10.0+corex.5.0.0`、NumPy 1.26.4、CPython 3.11.6、ARM64 主机、tensor parallel 4、Qwen3-32B-W8A8、async 开启、prefix caching 关闭、仅 decode 捕获 Graph、P2P 开启、驱动多流 `itr_multi_compute_engine=1`、`UMD_MAXCOMMANDBUFFERNUMBER=256`、`UMD_MAXCOMMANDBUFFERSIZE=16384`。

| 配置 | CPU 开销（s） | CPU 开销变化 | 输出吞吐（token/s） | 吞吐变化 | 平均 TPOT（ms） | 平均 TTFT（ms） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全关 | 4.067 | 0.00% | 330.28 | 0.00% | 21.835 | 214.946 |
| 仅开启 ILU 元数据 | 3.888 | −4.40% | 331.18 | +0.27% | 21.767 | 215.610 |

以上为单对观测，吞吐和时延变化的重复性尚待验证。实卡 `verify` 结果为四个 rank 一致、`fallback=0`，请求全部完成（100/100）；原始周期快照记录为 `calls=1536`、`fast=1535`、`fallback=0`，其中 `calls` 与 `fast` 的 1 次差异来自快照边界，未发生回退。CPU 测试覆盖 decode、prefill 和混合形状、int32/int64 镜像、Graph 选择标志、打包布局、溢出拒绝、镜像准入和开关配置。

## Compact Greedy 与独立输出头小图

### 简介

Compact Greedy 与独立输出头小图在模型前向后运行，默认关闭。compact greedy 在各 TP rank 先选本地候选，再汇集候选分数与 token ID。小图在冷阶段捕获从 hidden states 到 token ID 的输出头计算，运行时按实际行数回放。使用 `all_admitted` 时，小图在满足准入条件的步骤上可独立于主干图回放。

### 软件架构

| 优化点 | AS-IS | TO-BE |
| --- | --- | --- |
| compact greedy | 每 rank 计算本地 logits，TP 汇集完整词表，裁去 padding，执行原 soft-cap/scale 和通用 Sampler。 | 复用现有 `LogitsProcessor.get_top_tokens`，在本地应用必要处理并求候选，只汇集各 rank 的候选分数和 token ID，再选全局 token。严格限制请求和输出头能力，保持最终 greedy 结果。 |
| 独立输出头小图 | 主干图之后，输出头的 GEMM、局部选择和 TP 操作仍逐步下发；主干 mixed 步可能没有图。 | 冷阶段捕获完整 hidden-to-token callable；按精确行数复制输入、回放、克隆输出。`all_admitted` 在合同通过时可独立于本步主干是否命中图。 |

核心处理流程为：原路径准备输入与主干输出 sample hidden；冷绑定判断是否支持 compact，不支持则执行原完整 logits 和 Sampler；支持时由共享 SchedulerOutput 与生命周期缓存决定请求准入，请求不满足则执行原路径；本地 hidden 与 metadata 合同不满足则抛错，由 worker 或 executor 终止，不回退重算；小图合同、scope 和精确 key 均满足时执行输入 copy、graph replay 和输出 clone，否则直接调用完整 compact 输出头；最终输出一维 int64 token IDs，交给原有异步消费、discard 和记账流程。

compact 可单独启用。图不支持或未命中时仍可直接执行 compact，不会把任意请求改成 greedy。

### 规格

| 配置 | 默认值 |
| --- | --- |
| `compact_greedy` | `false` |
| `sample_logits_cudagraph` | `false` |
| `sample_logits_cudagraph_scope` | `"decode"`，可显式选 `"all_admitted"` |
| `sample_logits_cudagraph_capture_sizes` | `null`，继承主干捕获行数集合，实际使用精确 key |
| `sample_logits_cudagraph_max_bytes` | 每 rank 64 MiB |

公共接口如下：

| 公共接口 | 含义 |
| --- | --- |
| `compute_logits(hidden)` | 保留模型完整最终 logits 或 None 语义，作为参照。 |
| `supports_compact_greedy()` | 声明当前输出头及存储是否支持 compact。 |
| `output_head_contract()` | 非空、有限 JSON tuple，用于冷阶段 TP 合同协商。 |
| `compute_greedy_token_ids(hidden)` | 完整 hidden-to-token 计算，包括该头必要的 norm、bias、映射和平局顺序。 |
| `get_compact_greedy_cudagraph_input(hidden)` | 单 Tensor 图输入模板，返回 None 只拒绝图。 |
| 可选 `compact_greedy_cudagraph_contract()` | 声明 sample hidden 加冻结的 head、TP 状态构成跨阶段完整输入。 |

### 应用场景

适用于使用 greedy 采样、输出头结构已知且需要降低 TP 汇聚通信量或减少输出头逐步下发开销的推理场景。请求使用 logprobs、penalty、grammar、自定义 token 修改等不支持特性时仍走原路径。

### 原理描述

`resolve_output_head` 在初始化或安全重载时完成两层检查，热路径使用已绑定的 callable。第一层证明完整调用，检查实际 `compute_logits` 的受限源码与当前活动 code，识别静态 processor、head、bias 属性路径，支持原样继承和有限纯委托；字段不要求叫 `lm_head`，也不检查模型名称；无法取到源码、动态属性、未知分支、装饰器或额外变换时拒绝自动接入。第二层检查公共算子能力，`StandardOutputHeadAdapter` 检查真实 `LogitsProcessor`、输出头 GEMM 实现、Tensor 派发和 TP 分片元数据；方法、code、defaults 替换、活动 hooks 或未知实现均保守回退。模型主体量化不等于量化输出头自动支持。

新模型若完整输出头符合已知公共能力，可直接自动准入，但不承诺所有架构自动支持。norm、mask、ID 重映射等特殊完整头可以通过公共 `register_output_head_adapter` 显式接入，adapter 必须保留全部语义，无须修改模型类。自动证明及实现检查属于冷阶段，不在每 token 上重新解析源码；运行中仍复核请求 metadata 和普通 Tensor 类型，模型原 `compute_logits` 的返回接口不变。

### 约束与限制

- 请求准入：仅严格 greedy；请求 logprobs、penalty、grammar、自定义 token 修改等不支持特性时执行原路径。LoRA、spec、pooling、ubatching、weight transfer 等组合不扩大支持范围。
- 数学：复用原 helper，不新增 kernel；标准头检查 padding、连续 TP 分片、有限正 scale 或 soft-cap 和已知 unquantized GEMM。FP16、BF16、FP32 按实际能力检查；沿用 helper 的最小全局 token ID 平局顺序；float32 ID 打包要求词表小于 `2**24`。
- TP 分支一致：冷态一次协商输出头、执行配置和 processor 合同；只接受已知 `LogitsProcessors` 容器及三个内置 processor 的确切类型和字段结构，自定义、子类、未知 schema 或 thinking-budget holder 保守关闭 compact。请求准入由广播的 `scheduled_new_reqs` 缓存，`finished_req_ids` 清理；streaming 替换及同 ID 重用重新判定，暂停和恢复保留同一请求合同。每步只按共享 `num_scheduled_tokens` 中所有请求的缓存和 grammar 标志选择 compact 或 full，无额外 CPU 队列、准入 all-reduce 或设备同步。
- 参数更新边界：SamplingParams 的修改必须通过广播的新请求或 streaming 事件，绕过该生命周期原地修改参数不受支持。热路径不重新执行完整参数 gate，仍检查实际 metadata 和内置 processor 活动，不符时抛错。
- 小图：默认 `decode` 保留原 uniform 和 query-length=1 条件；`all_admitted` 另需阶段无关合同，不能依赖可变 ForwardContext。全局 enforce_eager 或 body Graph NONE 仍不开图。使用精确行数 key、冷捕获及每 rank 内存预算，不在热路径捕获或按 padding 行数猜测命中。
- 生命周期：约束同一 producer thread 和 stream；返回独立 clone，后续回放不能覆盖待消费输出。权重更新前失效，待消费 typed 输出阻止更新；稀疏 patch 后回原路径直到安全重初始化。捕获失败或 rank 合同不一致不得公布部分可用状态。

## 鲲鹏 GPU 亲和性插件

### 简介

vLLM 0.23.0 自身具备 CPU 与内存的 NUMA 绑定执行能力，但 GPU 到 NUMA 节点的自动查询依赖平台插件或厂商 Runtime。在无法通过 vLLM 原生接口得到有效查询结果的平台上，自动绑核无法触发。本插件用一条通用发现路径补足这一环：从框架可见的逻辑设备出发，经可信 PCI BDF 与 Linux sysfs（内核导出设备与驱动信息的虚拟文件系统），沿 PCIe 父链推导 NUMA 节点，再把节点交给 vLLM 自身的 `numactl` 绑定路径。

插件不新增绑核执行器，不修改 vLLM 核心文件。`KPAFFINITY_MODE` 默认 `auto`，仅在启动参数含 `--numa-bind` 且未给出 `--numa-bind-nodes` 时介入。用户价值在于：在框架原生无法查询的平台上获得与设备拓扑一致的 CPU 和内存亲和性，无需手工填写 NUMA 节点列表。

### 软件架构

处理流程为：逻辑设备经 Provider 得到可信 PCI BDF，通过 sysfs PCIe 父链解析 NUMA 节点和 CPU 集合，经全量批次一致性校验后交给框架 `numactl` 绑定。

| 层 | 职责 |
| --- | --- |
| 适配层 `adapters/` | Hook 安装与签名校验、决策编排（explicit > native > generic）、节点事务提交与回滚、继承事务校验。 |
| 身份层 `providers/` | 逻辑设备到 PCI BDF 的映射，不执行绑核。 |
| 拓扑层 `topology/` | BDF 规范化、PCIe 父链遍历、NUMA 节点与 CPU 集合解析。 |
| 共用 `core/` 和 `policy/` | 不可变模型、错误码、身份规范化、批次策略。 |

多卡设备按批次整体校验，任一设备映射或拓扑失败则不提交部分结果；节点写入走带状态的事务，子进程启动失败时回滚，且只回滚仍由插件写入的值。

### 规格

| 优先级 | 决策路径 | 启动参数 | 行为 |
| --- | --- | --- | --- |
| 1 | explicit | `--numa-bind --numa-bind-nodes x` | 显式委托 vLLM 原路径。 |
| 2 | native | `--numa-bind` | 框架原生查询，`get_auto_numa_nodes()` 返回有效列表时原样委托；返回空则进入 generic；非法结果不降级为 generic。 |
| 3 | generic | `--numa-bind` | 插件整批解析并提交节点，交回 vLLM 的 `configure_subprocess` 执行绑定。 |

`--numa-bind` 是所有路径的共同前提；`--numa-bind-nodes` 后需按每个可见设备各给出一个节点值。未给出 `--numa-bind-nodes` 时，插件先尝试 native，native 不可用再走 generic，不会与 vLLM 自身的自动模式竞争。

| Provider 名称 | 映射方式 |
| --- | --- |
| `vllm-platform-pci`（优先） | 使用 platform 的 `get_all_gpu_pci_bus_ids()` 与 `device_id_to_physical_device_id()`。 |
| `iluvatar-runtime-pci` | platform 无法直接给出 BDF 时，用 `get_device_uuid()` 与 `ixsmi` 的 UUID 到 BDF 清单关联。 |

`auto` 先检查 `vllm-platform-pci` 能否为全部可见设备给出完整 BDF 映射，完整时采用它，否则回退到 `iluvatar-runtime-pci`。

### 应用场景

适用于 vLLM 0.23.0 运行在有多 NUMA 节点的 ARM64 服务器，且框架原生无法自动查询设备 NUMA 节点的场景，例如使用厂商 Runtime 提供设备身份而非 PCI BDF 的加速卡。使用时以 `--numa-bind` 启动服务，由插件完成节点解析后交框架 `numactl` 绑定。

### 原理描述

BDF 规范化后沿 `/sys/bus/pci/devices/<bdf>` 的父链向上遍历，经过 PCIe Root Port 或一层或多层 PCIe Switch，取第一个带有效 `numa_node` 的节点；节点的 CPU 集合由 `/sys/devices/system/node/nodeN/cpulist` 给出，并限定在当前进程允许的 CPU 集合内。

### 约束与限制

- 仅支持 vLLM 0.23.0；需 `numactl`，使用 `iluvatar-runtime-pci` 时还需 `ixsmi`。
- 仅在 `--numa-bind` 且未给出 `--numa-bind-nodes` 时介入；显式节点和有效 native 结果原样委托。
- 依赖可见设备到可信 BDF 的完整映射；映射或拓扑不完整时不提交部分结果。
- 只作用于 worker 与 EngineCore 进程，不修改 APIServer 主进程。

## CPython 特定工作负载 PGO + LTO

### 简介

CPython 默认的 PGO（Profile-Guided Optimization，反馈引导优化）使用解释器自带测试集作为训练负载，生成的 Profile 主要反映通用 Python 代码的执行特征，与 vLLM 推理场景的实际执行路径存在差异。本特性给出基于实际 vLLM 推理负载的 CPython PGO + LTO 构建与安装方法：先用插桩版 CPython 运行真实推理服务采集多进程 Profile，合并后再进行反馈优化编译，生成面向目标业务的解释器。优化在 CPython 编译阶段完成，不修改 vLLM 代码，也不需要额外的运行时开关。

### 软件架构

采用两阶段编译方式：首先构建启用 PGO 插桩和 LTO 的 CPython，使用该版本运行实际 vLLM 推理负载，采集 API、Engine 和 Worker 多进程的 GCC Profile；随后合并各进程的 Profile 数据，将其用于 CPython 二次编译，生成面向目标业务工作负载的 PGO + LTO 优化版本。

| 阶段 | 构建产物 | 关键编译参数 | 用途 |
| --- | --- | --- | --- |
| 1 | 插桩版 CPython | `-fprofile-generate`、LTO | 运行实际业务负载，记录代码执行信息。 |
| 2 | 业务反馈优化版 CPython | `-fprofile-use`、LTO | 读取业务 Profile，重新编译解释器。 |

具体步骤为：使用 `-fprofile-generate` 构建插桩版本并在运行时记录代码执行信息；使用插桩版 CPython 启动 vLLM 推理服务，执行实际业务负载，采集 API、Engine 和 Worker 进程产生的 GCC Profile；使用 GCC 工具链的 `gcov-tool` 合并多进程 Profile；使用 `-fprofile-use` 读取业务 Profile 重新编译 CPython。两个阶段均启用 LTO，结合运行时反馈与跨编译单元优化。

### 规格

| 项目 | 值 |
| --- | --- |
| 解释器版本 | CPython 3.11.6 |
| 架构 | ARM64（aarch64） |
| 编译器 | GCC 13.3.0 |
| 优化等级 | `-O3` |
| 构建方式 | 插桩编译、业务 Profile 采集、反馈优化编译 |
| 目标负载 | vLLM V1 推理引擎，Qwen3-32B-W8A8，TP=4 |

### 应用场景

适用于对 CPython 解释器执行效率敏感、且希望以真实业务 Profile 替代默认测试集 Profile 的 vLLM 推理部署场景。本次优化重点在于改善 CPython HOST 执行效率，端到端吞吐量不作为主要验收指标。

### 原理描述

核心设计包括：使用真实 vLLM 推理任务代替 CPython 默认测试集进行特定工作负载训练；覆盖 API、Engine 和 Worker 进程进行多进程 Profile 采集；通过 Profile Reset 和 Dump 控制正式采集窗口，尽量排除模型初始化和预热阶段的干扰；使用 GCC 工具链合并各进程 Profile 并映射到后续编译对象目录；在反馈编译阶段同时启用 PGO 和 LTO。选型原因是 CPython 默认测试集与 vLLM 实际推理场景的执行路径存在差异，默认 PGO 生成的 Profile 不一定能够充分反映目标业务的执行特征。

### 性能

对比默认 PGO + LTO（使用 CPython 默认测试负载生成 Profile）与业务 PGO + LTO（使用实际 vLLM 推理负载生成 Profile）。采用 LiteHost H 作为 HOST 侧主要评价指标，H = T − S，T 为完整 worker span 的 wall 时间，S 为其中已截获的同步 API 时间，H 为扣除同步等待后的 HOST 侧残差。该 H 与 Compact Greedy 文档中的 H+G 口径不同，数值不可直接比较。

| 指标 | 结果 |
| --- | ---: |
| 独立配对 | 4 组 |
| Fresh Server | 8/8 |
| H 几何平均改善 | 2.262% |
| 平均节省 H | 88.31 ms |
| 正向配对 | 4/4 |
| 近似 95% 区间 | [1.562%, 2.957%] |

四组独立配对均取得 HOST H 正向改善，表现出较好的重复一致性。

## mimalloc 内存分配器调优

### 简介

mimalloc 是微软开源的高性能通用内存分配器，主要通过分层内存管理、空闲链表分片（Free List Sharding）和内存复用机制，降低动态内存分配与释放开销。mimalloc v3 进一步优化了线程间内存共享和页面复用机制，兼顾多线程并发性能与内存利用率。本文使用 mimalloc v3.6.1，用于替换 vLLM 进程的 CPU 侧默认内存分配器。

### 软件架构

mimalloc 采用 Heap、Theap、Page、Block 和 Arena 等层次组织内存。Heap 管理逻辑堆，Theap 维护所属 Heap 的线程本地分配状态，按照对象大小类别（Size Class）管理 Page。每个 Page 管理同一大小类别的 Block，Arena 则为 Page 提供底层内存空间。内存分配时，根据申请大小选择对应的 Page，并从空闲链表中快速获取 Block；内存释放时，通过 Page Map 定位所属 Page，分别处理本线程释放和跨线程释放操作。

### 规格

| 项目 | 值 |
| --- | --- |
| mimalloc 版本 | v3.6.1 |
| 源码包 | `mimalloc-v3.6.1-linux-arm64.tar.gz` |
| 解释器版本 | CPython 3.11.6 |
| 架构 | ARM64（aarch64） |
| 编译器 | GCC 13.3.0 |
| 优化等级 | `-O3` |
| 目标负载 | vLLM V1 推理引擎，Qwen3-32B-W8A8，TP=4 |

### 应用场景

适用于 vLLM 进程存在高频内存分配与释放、多线程并发较高的推理场景，通过 `LD_PRELOAD` 替换默认内存分配器。构建与使能步骤见[安装指南](./installation_guide.md)。

### 原理描述

核心设计包括：空闲链表分片，每个 Page 独立维护 `free`、`local_free` 和 `xthread_free` 三个空闲链表，分离内存分配、本地释放和跨线程释放操作，缩短常见操作路径，降低多线程同步开销；线程间页面复用，支持线程接管符合条件的 Page，提高线程间内存共享与复用效率，减少因线程独占页面产生的内存浪费；内存局部性优化，将相同大小类别的对象集中在 Page 中管理，使分配时间相近的对象更可能位于相近的内存区域，改善空间局部性和缓存利用率；内存回收优化，通过延迟 Purge 机制提高空闲内存的复用效率，减少频繁回收和重新提交内存带来的开销；NUMA 局部性优化，支持 NUMA-local Arena 分配策略，通过 Arena 与 NUMA 节点的关联，改善内存访问局部性，降低远端内存访问概率。

### 性能

对比基线（不使用 mimalloc）与使能 mimalloc（`LD_PRELOAD` 并设置 `MIMALLOC_PURGE_DELAY=5000`、`MIMALLOC_ARENA_IS_NUMA_LOCAL=1`），采用 Compact Greedy 文档中的 H+G 口径，H+G 为完整 worker span 扣除已截获同步 API 时间 S 的 wall 残差，包含间隙，不等于纯 CPU 时间或设备 kernel 时间。在相同业务脚本与环境变量下对比，mimalloc 使 H+G 平均提升 2%。

## 代码段透明大页（hugetext）

### 简介

Python 服务（如 vLLM）启动后，`libpython3.11`、`libtorch_cpu`、`libtorch_python`、numpy 的 `_multiarray_umath` 等共享库的只读可执行代码段（`.text`）会被映射进进程地址空间。普通映射按 4 KiB 页管理，`libtorch_cpu` 这类库的代码段可达数十至数百 MB，使取指路径上的 iTLB 压力和页表开销增大。

hugetext 把代码段复制到匿名映射，使其享受 2 MiB 透明大页（THP），再通过一次 `mremap` 移回原虚拟地址，做到地址不变、字节不变、只改变页的后端。

### 软件架构

| 组件 | 作用 |
| --- | --- |
| `hugetext.py`（Python 控制层） | 读环境变量、调用原生扩展、维护记录、生成报告、注册 `HUGETEXT_AFTER` 二次补齐钩子。 |
| `_hugetext.c` 编译生成的 `_hugetext<SOABI>.so`（原生扩展） | 读 `/proc/self/maps`、复制映射、`madvise`、`mprotect`、`mremap`。 |
| `sitecustomize.py`（启动钩子） | Python 启动初始化时自动导入；仅当 `HUGETEXT_LIBS` 非空时导入 `hugetext` 并调用 `hugetext.install()`。 |

单次 remap 流程为：解析 `/proc/self/maps`，筛选权限为 `r-xp`、带文件路径且路径包含 `HUGETEXT_LIBS` 任一子串的映射；对每个映射计算 2 MiB 对齐的内部区间，区间为空则标记为 `too small or unaligned`；申请匿名区域并对齐到 2 MiB 边界；调用 `madvise` 提示内核使用 THP；复制原代码段字节；用 `mprotect` 恢复只读可执行；用 `mremap` 把匿名映射移回原虚拟地址；同步指令缓存；返回每个匹配映射的记录。

启动时序为：Python 启动初始化阶段，`sitecustomize.py` 检测到 `HUGETEXT_LIBS` 非空，调用 `hugetext.install()`；`install()` 先执行一遍 `remap()`，此时通常只能覆盖已加载的 `libpython3.11`；默认 `HUGETEXT_AFTER="torch,numpy"`，向 `sys.meta_path` 插入 `_AfterImport` 查找器，在 `torch`、`numpy` 各自 `exec_module` 结束后再调用一次 `remap()`，覆盖这两个模块导入后才加载的 `libtorch_cpu`、`libtorch_python`、`_multiarray_umath`；`remap()` 的异常被吞掉，保证优化不会把正常的 import 变成失败；`report()` 读取 `/proc/self/smaps`，按地址关联 `AnonHugePages` 字段，给出每个已处理区间当前的大页量 `anon_huge_kb`；若设置了 `HUGETEXT_REPORT`，每个进程写出以 PID 命名的 JSON 报告。

### 规格

| 项目 | 值 |
| --- | --- |
| 解释器版本 | CPython 3.11.6 |
| 架构 | ARM64（aarch64） |
| 编译器 | GCC 13.3.0 |
| 优化等级 | `-O3` |
| 目标负载 | vLLM V1 推理引擎，Qwen3-32B-W8A8，TP=4 |
| 内核要求 | 支持 THP，`transparent_hugepage/enabled` 不能为 `never`，`hpage_pmd_size` 为 2097152。 |

环境变量如下：

| 变量 | 含义 |
| --- | --- |
| `HUGETEXT_LIBS` | 逗号分隔的路径子串列表，非空才启用，例如 `libpython3.11,libtorch_cpu,libtorch_python,_multiarray_umath`。 |
| `HUGETEXT_AFTER` | 这些模块导入完成后再执行一遍 remap，默认 `torch,numpy`。 |
| `HUGETEXT_REPORT` | 输出每进程 JSON 报告的目录，可选。 |

### 应用场景

适用于代码段较大、取指路径存在 iTLB 压力的 Python 推理服务，需要在目标镜像和代表性负载下先完成功能与稳定性验证后再用于生产。构建与使能步骤见[安装指南](./installation_guide.md)。

### 原理描述

不能直接使用系统 THP 或静态 HugeTLB 的原因在于：普通 `.so` 的文件映射通常不会被内核分配 THP，`MADV_HUGEPAGE` 直接对文件映射也基本无效；静态 HugeTLB 需要预先预留 `nr_hugepages`、占用固定内存并修改启动配置，对已有服务不友好。因此 hugetext 把代码段复制到匿名映射，让匿名映射享受 THP，再一次性移回原虚拟地址。

关键点如下：

- 替换后映射的虚拟地址和代码字节完全不变，只有页的后端从文件页变成匿名页，内核可在后续缺页或合并时把它变成 2 MiB THP。
- `mremap` 是单次系统调用，执行流看到的是旧页或内容相同的新页。
- `madvise` 只是提示，`status=ok` 只表示映射替换成功，不代表所有页已经成为大页，需要看 `/proc/<pid>/smaps` 的 `AnonHugePages` 或 `hugetext.report()` 的 `anon_huge_kb`。
- 已替换的区间变成匿名映射，不再具有文件路径，后续再次 `remap()` 不会重复匹配，天然幂等。

### 性能

对比基线（不启用 hugetext）与 hugetext（服务启动时设置 `PYTHONPATH` 与 `HUGETEXT_LIBS`），采用 Compact Greedy 文档中的 H+G 口径，在相同业务脚本与环境变量下对比，启用 hugetext 使 H+G 平均提升 4%。

### 约束与限制

- 仅支持 Linux，依赖 `/proc/self/maps`、`/proc/self/smaps`、`madvise`、`mremap`。
- 只处理私有只读可执行的文件映射 `r-xp`；代码段不足一个 2 MiB 对齐区间的库返回 `too small or unaligned`。
- `HUGETEXT_LIBS` 是路径子串匹配，应从目标进程 `/proc/<pid>/maps` 确认库名，避免过宽子串。
- 目标库必须是私有只读可执行映射，非共享、非可写、非匿名。
- 替换进程地址空间映射属于运行时技巧，必须先在目标镜像和代表性负载下做功能与稳定性验证，再用于生产。
- 源码没有架构专属分支；`HUGE_SIZE` 固定为 2 MiB，与基线 ARM64 的 PMD 大小一致；`__builtin___clear_cache` 用于在替换代码段后同步指令缓存。

## 修订记录

| 文档版本 | 发布日期 | 修改说明 |
| --- | --- | --- |
| 01 | 2026-12-22 | 第一次正式发布：合并主机侧路径优化、ILU Attention 元数据主机侧快路径、Compact Greedy 与独立输出头小图、鲲鹏 GPU 亲和性插件、CPython PGO + LTO、mimalloc 与代码段透明大页特性介绍。 |
