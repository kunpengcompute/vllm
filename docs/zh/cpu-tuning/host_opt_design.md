# 主机侧优化设计


`GPUModelRunner` 每一步都要在主机侧做一些工作，本文介绍针对这些工作的四项
优化。四项默认关闭，开启方法见[使用说明](host_opt_usage.md)。

## 动机

使用 CUDA Graph 时，一个 decode 步是一次 Graph launch，前后是 Python 和 NumPy
代码：准备输入、上传逐请求的元数据、记录采样得到的 token。在 ARM64 主机驱动
加速卡的场景下，这部分工作在每一步中占有可测量的比例。

四项功能减少这部分工作。设备侧计算的值与原来相同。每项功能要么产出与原代码
完全一致的结果，要么把这一步交给原代码执行。

## 与 model runner 的集成

`GPUModelRunner` 在初始化末尾、预热和 Graph 捕获之前创建一个 `HostOpt`。模式
通过 `vllm.envs` 解析。缓存的 decode 模板、arena 和诊断计数器归属于该 runner。
导入模块没有副作用：配置解析、原生代码加载和状态创建都发生在 runner 构造时。
日志使用 `vllm.logger.init_logger`。

准入分两级。

- arena 绑定之后检查一次：模型级输入布局、bookkeeping 的容器类型、runner 的
  position 缓冲区。
- 每一步检查：请求 embedding、当前数组视图、设备填充条件、采样 token 数据。

`bookkeeping` 还会检查当前的 `InputBatch` 是否是准入时的对象。KV cache 初始化
可能替换这个对象，此时执行原提交逻辑，`status()["reasons"]` 报告
`input batch replaced after admission`。

`positions` 在第一次见到正在使用的 `InputBatch` 时绑定它的 block table，batch
被替换后重新绑定。如果 batch 的布局未知，或缓冲区分配失败，该功能对这个
runner 关闭。此后执行设备侧计算，`status()` 报告 `positions` 未激活及原因，
并记录一条 warning 日志。

`RequestMetadataArena` 继承 `CpuGpuBuffer`，复用它的存储分配和拷贝。四个字段
及其提交点仍属于 worker 输入准备的约定。

未支持的 runner 子类保持原路径。`CPUModelRunner` 和 `XPUModelRunner` 在
`VLLM_HOST_OPT=on` 时四项功能仍然关闭，没有报错。
`runner.host_opt.status()["reasons"]` 对每个被请求的功能报告
`unsupported model runner`，启动日志中有同样的原因。

`bookkeeping` 在 runner 上保留了一个具名的参考方法 `_commit_sampled_tokens`。
回退和校验都调用它。校验在隔离的 CPU 状态上进行，没有重跑采样器，也没有额外
的设备到主机传输。

## 四项功能

### inputs：跳过结果未被使用的 gather

`GPUModelRunner._prepare_inputs` 末尾有一段 CPU 代码：用 `np.repeat` 展开请求
索引，推导累计边界和请求内位置，构造读取索引，再用 `torch.index_select` 把
token 收集到 `input_ids.cpu`。

在异步调度下，如果某一步的所有请求都延续自上一轮，这次 gather 的结果没有被
使用：

- `_bookkeeping_sync` 为延续的请求在主机 token 表中写入占位值 `-1`。采样得到
  的 token 留在设备上的 `prev_sampled_token_ids` 中。
- `_prepare_input_ids` 在设备上把它拷入 `input_ids.gpu`。当所有请求都能在
  上一轮的索引中找到时，它跳过 `input_ids.cpu` 的上传。

在这些步上，本功能跳过 gather。两个只依赖 batch 形状的数组取自缓存，
`query_pos` 填零，因为每个请求只有一个 token 时请求内位置都是 0。实现只用
Python 和 NumPy，不需要扩展。

准入条件必须足以推出 `_prepare_input_ids` 跳过上传的条件。如果跳过了 gather
而上传仍然发生，`input_ids.gpu` 中会是上一步的 token，请求仍会正常完成。准入
要求同时满足：

- 异步调度已生效（存在 `prev_sampled_token_ids`）；
- 这一步每个请求恰好调度一个 token；
- 没有 speculative token；
- 每个请求都在上一轮的请求索引中。

准入判断在这段 CPU 代码之前执行。未通过的步执行原代码。

### arena：四次元数据上传合并为一次

同一个方法分别上传四个逐请求的小数组：`query_start_loc`、
`discard_request_mask`、`num_computed_tokens` 和 `num_scheduled_tokens`。每次
`copy_to_gpu` 的开销是两次 `slice`、两次 `as_strided`、一次 `copy_` 和一次
`cudaMemcpyAsync`，与数据量无关。

本功能在 worker 启动时分配一个缓冲区。每个字段在其中保有自己的连续、自然对齐
的类型化视图，现有的读写方（`.np`、`.cpu`、`.gpu`）无需改动。每一步按原顺序
计算各字段，然后上传一次：

```text
主机侧的值全部写完 -> 一次合并上传 -> 设备侧首次读取
```

绑定发生在预热和 Graph 捕获之前。speculative decoding、异步 speculative
decoding 和 elastic expert parallelism 下本功能保持关闭。请求数超过
`VLLM_HOST_OPT_ARENA_MAX_REQS` 时也保持关闭，因为每步上传的是整个缓冲区，而
节省固定为三次 API 调用。arena 未绑定时，四个调用点执行原来的上传。分配失败
时它们的缓冲区保持不变。

### bookkeeping：一次调用提交整个 batch

`GPUModelRunner._bookkeeping_sync` 逐请求循环。每个请求要选出待记录的 token，
根据 `num_tokens_no_spec` 确定写入位置，检查模型长度上限，写 `token_ids_cpu`，
置 `is_token_ids`，递增计数，再追加到该请求的 `output_token_ids`。

本功能用一次对 [`vllm._host_opt_native`](../../../patch/0001-vllm_0.23.0-optimize-host-paths.patch) 的
调用取代这个循环。调用先校验全部输入，再写三个 CPU 数组，最后返回每个请求
需要追加的 token。追加操作保留在 Python 中。

校验在第一次写入之前完成，被拒绝的调用不会改动任何缓冲区。写入是 `memcpy`，
目标缓冲区的 dtype、形状、连续性、别名和边界都已检查。追加放在最后，与原循环
的顺序一致。

同步结果中每个请求多于一个 token 时，执行原循环。

### positions：用主机镜像计算输入布局

上传完成后，`GPUModelRunner._prepare_inputs` 每一步都用几个小的设备算子构造
三个设备缓冲区，这些算子在已捕获的 Graph 之外：

```text
positions = num_computed_tokens[req_indices].to(int64) + query_pos
seq_lens  = num_computed_tokens[:n] + num_scheduled_tokens ; 尾部清零
slot_mapping: 每个 KV cache group 一个 kernel，同时填充未使用的尾部
```

`req_indices` 和 `query_pos` 两次上传只服务于第一行。

这些计算的输入在主机上都有：

- 设备上的 `num_computed_tokens` 由 arena 从
  `InputBatch.num_computed_tokens_cpu` 上传。本路径读取同一个数组。
- `optimistic_seq_lens_cpu` 在同一函数的前面已经算出，等于 `seq_lens` 的
  结果，包括尾部的零。
- 每个 block table 及其 slot mapping 都是带 NumPy 镜像的 `CpuGpuBuffer`。

本功能用 NumPy 算出三个结果并上传：前 `total` 个 position、整个 `seq_lens`、
每个 group 的前若干个 slot。两次辅助上传和设备算子被跳过。三次上传是独立的
调用，arena 的合并上传不变。

context-parallel world size 为 1 时，slot-mapping kernel 的本地性判断恒为真，
本地偏移就是块内偏移。slot 等于 `block_number * block_size + offset`。block
号是 `int32`，乘积用 `int64` 计算。

原 kernel 每一步都用填充值重写整个尾部。主机路径在绑定时把设备缓冲区整体填充
一次，之后记录前面有多少个 slot 存有真实值。稳定的 decode 步每个请求上传一个
slot。token 数比上一步少时，只在差出来的区间写填充值。

本功能依赖 arena。block table 使用 context parallelism，或 block table 的
布局与 `CpuGpuBuffer` 不同时，保留设备侧计算。

设备 kernel 读取 block table 时没有边界检查。超出表宽的 position 会读到下一个
请求的行。主机路径在任何设备写入之前检查范围，越界时抛出契约错误，因为越界的
position 属于调度器不变量被破坏。`verify` 在执行原 kernel 之前做同样的检查。

## 原生扩展

`bookkeeping` 需要 `vllm._host_opt_native`。它由 `CMakeLists.txt` 从
`csrc/host_opt_native.cpp` 构建，是 limited API 扩展，最低版本 3.11，一个
二进制可用于 CPython 3.11 及之后的版本。`Py_buffer` 和 `PyObject_GetBuffer`
从 3.11 起进入 limited API，数组通过 buffer 协议传入。`vllm.spinloop` 声明了
相同的最低版本。

构建目标使用共享的 `define_extension_target` 辅助函数，并带 `NO_TORCH` 选项。
该选项保留 Python ABI 命名和安装方式，去掉隐式的 Torch 链接。其他扩展目标的
默认行为不变。

没有扩展的构建可以正常使用。此时 `bookkeeping` 报告自己不可用并保持关闭。
其余三项功能不需要扩展。

## verify 模式

`verify` 在运行时把快路径与原路径对照，发现差异即抛出异常。

- `arena` 和 `bookkeeping` 执行原计算，比较它产生的 CPU 状态。
- `inputs` 没有可供比较的 `input_ids`。它检查跳过 gather 所依赖的不变量：
  跳过了 gather 的步上没有发生主机上传。
- `positions` 保留设备侧计算，把主机结果写入影子设备缓冲区，每步之后比较
  position、`seq_lens` 和每个 group 的完整 slot mapping。比较范围包含增量
  维护的填充区。

## 验证

### 环境

| | |
| --- | --- |
| vLLM | `0.23.0+corex.5.0.0`，应用本改动 |
| 解释器 | CPython 3.11.6 |
| 主机 | 鲲鹏 ARM64，4 张加速卡，tensor parallel 4 |
| 模型 | Qwen3-32B-W8A8 |
| 调度 | async 开启，prefix caching 关闭 |
| Graph 模式 | 仅 decode 捕获 |
| 工作量 | 输入 128 / 输出 128 token，100 个请求，并发 8 |

一次运行中，每个 rank 的正式窗口有 1,692 步，其中 1,664 步是走已捕获 Graph 的
decode 步。

### 正确性

`tests/v1/worker/test_host_opt.py` 共 91 项 CPU 测试，其中 23 项针对
`positions`，在 CPython 3.11.6 上全部通过。覆盖范围：开关配置、runner 实例
之间的隔离、各功能的准入和回退、arena 视图和合并拷贝、原生提交的等价性、
拒绝时不写入、`verify` 与实际 runner 和 batch 类的集成。`positions` 的测试把
主机结果与设备代码的逐行参考实现比较，batch 在测试中增长、缩小和改变形状。
前三项功能的 68 项测试和同一个 abi3 二进制在 CPython 3.12.11 上也通过。
`positions` 的测试只在 3.11.6 上运行过。

开启 `verify` 的实卡运行完成 100/100 请求。四个 rank 的计数一致：

| 功能 | 调用 | 快路径 | 回退 | 已校验 | 不一致 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `inputs` | 1950 | 1920 | 30 | 1920 | 0 |
| `arena` | 1950 | 1950 | 0 | 1950 | 0 |
| `bookkeeping` | 1950 | 1950 | 0 | 1950 | 0 |
| `positions` | 1536 | — | 0 | 1535 | 0 |

计数覆盖进程生命周期，包含预热。`positions` 一行是最后一次周期快照，快照每
512 次调用记录一次。`positions` 的这次运行早于评审对三条失败路径的修改，成功
的步不执行这三条路径。

### 性能

指标是 Host CPU 开销：正式测量窗口内主机侧代码的耗时，四个 rank 取均值，
同步等待的时间不计入。

每个配置在 2026-11-11 用原业务脚本运行一次，每次重启服务，P2P 开启，
profiler、诊断计数和 `verify` 关闭。每次运行均完成 100/100 请求。变化量以
全关为参照。

| 配置 | Host CPU 开销（s） | 开销变化 | 输出吞吐（token/s） | 吞吐变化 | 平均 TPOT（ms） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全关 | 4.078 | 0.00% | 330.28 | 0.00% | 21.833 |
| `inputs` | 3.980 | −2.40% | 330.31 | +0.01% | 21.835 |
| `arena` | 4.004 | −1.82% | 330.71 | +0.13% | 21.803 |
| `arena` + `positions` | 3.800 | −6.81% | 330.99 | +0.22% | 21.785 |
| `bookkeeping` | 3.989 | −2.18% | 330.02 | −0.08% | 21.856 |
| 四项全开 | 3.668 | −10.04% | 331.06 | +0.24% | 21.780 |

四项全开时，Host CPU 开销减少 409.6 ms，降幅 10.04%。输出吞吐提高 0.24%。

每个数字都是单次观测。吞吐和时延的变化需要重复运行确认。

## 修订记录

| 日期 | 修订内容 |
| --- | --- |
| 2026-12-09 | 统一主机侧术语与功能小节标题。 |
