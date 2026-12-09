# ILU Attention 元数据主机侧快路径

`IluFlashAttentionMetadataBuilder.build` 中的派生量改在主机侧计算，数据来自
model runner 已经维护的 CPU 镜像。原实现用设备算子推导这些量，再用两次
`.item()` 把两个最大值读回主机。

默认关闭。构建、安装和卸载步骤见[CoreX 5.0.0 适配](ilu_metadata_usage.md)。

## 适用基线

| | |
| --- | --- |
| 分发版 | `vllm 0.23.0+corex.5.0.0` |
| 目标文件 | `vllm/v1/attention/backends/ilu_flash_attn.py` |
| 补丁前 SHA256 | `469e7198cfeb81135a7e043fa7ad885d8433571c7a629f30bd3057eff16e36cd` |
| 补丁后 SHA256 | `04049f511f8b2f3d0986d3494f70f5d596a409edc0ad3329aa48acd6e1b6a945` |
| 补丁 | `patches/0001-corex-host-opt-metadata-ilu.patch` |
| 原生扩展 | `vllm._host_opt_meta_native`，源码在 `native/` |

`ilu_flash_attn.py` 是厂商为该后端新增的文件，共 1399 行，上游没有对应
commit，因此用文件摘要标识基线。

## 设计

### 修改

原来的 `build()` 拿到 `CommonAttentionMetadata` 之后，在设备上推导累计 key
边界、decode/prefill 切分、prefill 的零基 query/key 边界、decode 的累计长度
和两个最大值。两个最大值各用一次 `.item()` 取回主机，这是阻塞的设备到主机
读取，位于主机侧元数据组装的中间。

快路径在准入时使用 runner 已有的精确镜像 `query_start_loc_cpu` 和
`_seq_lens_cpu`：

1. 保持原有的 decode/prefill 切分规则；
2. 在 CPU 上算出累计 key 边界、prefill 相对边界、decode 累计长度和两个
   最大值，去掉对 `.item()` 的数据依赖；
3. 把设备需要的数组合并成一次主机到设备上传；
4. 组装与原来语义相同的后端元数据，交回原执行流程。

第 2、3 步的打包由 `native/native.c` 完成：对镜像做一次遍历，写入一个打包的
`int32` 缓冲区。调用方用一次拷贝取代原来的十二次 kernel launch 和两次设备
读取。该文件只用 CPython C API 和 buffer 协议，无 torch、NumPy 或厂商头文件
依赖，无设备访问。

prefill 的 query 边界张量保持原 query 张量的 dtype。int64 的 query 边界需要
在设备侧对打包的 int32 视图做一次 cast，int32 路径无此步骤。

### 准入

出现下列任一情况时，`build()` 按原路径执行，额外开销为一次模块全局变量读取：

- 功能关闭，或扩展缺失，或扩展与构建器的打包布局约定不一致（导入时检查
  一次）；
- 构建器是本改动未审阅过的子类；
- 启用了 decode context parallelism 且并行度大于 1；
- 存在 cascade attention 公共前缀；
- runner 的 CPU 镜像缺失，或 dtype 不在接受的整数类型内；
- 某个派生值超出 `int32` 范围。

准入按步判断。某一步回退后，后续步骤条件满足时仍走快路径。

## 使用方式

| 变量 | 取值 | 默认值 |
| --- | --- | --- |
| `VLLM_HOST_OPT_METADATA` | `off` / `on` / `verify` | 继承 `VLLM_HOST_OPT`，后者默认 `off` |
| `VLLM_HOST_OPT_DIAGNOSTICS` | `0` / `off` 关闭，`1` / `on` 开启 | `0`（关闭） |

开启：

```bash
VLLM_HOST_OPT_METADATA=on vllm serve <model>
```

元数据功能开关的非法值在导入时报错。显式开启诊断计数或进入 `verify` 模式时，`COREX_METADATA_STATS` 会记录逐次调用。性能测量使用 `on` 模式并关闭诊断计数。

运行时 `verify` 核对三件事：布局握手、准入、快路径确实被执行。它没有逐次
调用的数值比较，数值比较由 CPU 测试承担。

本补丁自带开关、扩展句柄和计数器，可单独应用。

## 自测结果

### 环境

| | |
| --- | --- |
| 分发版 | `vllm 0.23.0+corex.5.0.0`（已安装的包） |
| torch | `2.10.0+corex.5.0.0` |
| NumPy | `1.26.4` |
| 解释器 | CPython 3.11.6 |
| 主机 | ARM64，2 张物理加速卡，tensor parallel 4 |
| 模型 | Qwen3-32B-W8A8 |
| 后端 | `vllm.v1.attention.backends.ilu_flash_attn` |
| 调度 | async 开启，prefix caching 关闭 |
| Graph 模式 | 仅 decode 捕获 |
| 设备间通信 | P2P 开启（`NCCL_P2P_DISABLE=0`） |
| 驱动多流 | `itr_multi_compute_engine=1` |
| UMD | `UMD_MAXCOMMANDBUFFERNUMBER=256`，`UMD_MAXCOMMANDBUFFERSIZE=16384` |

工作量：输入 `128` token，输出 `128` token，batch size `8`，`100` 个请求，
`16` 个预热请求，并发 `8`。每次运行每个 rank 的正式窗口有 1,692 步，其中
1,664 步 decode 走已捕获的 Graph，其余 `28` 步走非 Graph 路径。

P2P 和多流开关会改变测量条件。不同条件下的数字不可比。

### CPU 测试

CPython 3.11.6 和 3.12.11 在 ARM64 上各自完成扩展的独立 CMake 构建、安装和
导入，并通过全部 37 项元数据 CPU 测试（`tests/test_metadata.py`）。

测试把快路径的结果与补丁保留的原始 `build()` 逐字段比较，包括值和张量
dtype。覆盖范围：decode、prefill 和混合形状，int32/int64 镜像，Graph 选择
标志，打包布局，溢出拒绝，镜像准入，开关配置。int64 prefill 用例覆盖一个
已修复的 dtype 回归：打包的 int32 query 边界须转换回原 query 的 dtype。

CPU 测试没有覆盖加速卡上的 stream。

### 实卡 verify

与计时分开运行，使用 `VLLM_HOST_OPT_METADATA=verify`：

- 四个 rank 结果一致，`calls=1536 fast=1535 fallback=0`；
- 构建器与扩展的布局握手在导入时通过，握手用一个算例核对构建器的偏移量和
  扩展的打包结果；
- 请求全部完成（`100/100`）。

### 实卡命中计数（2026-11-05）

用原 `vllmBench_lite.sh` 跑四 Worker，完成 100/100 请求。每个 rank 最后一个
formal-cleanup 快照为 元数据构建调用 2,024 次、快路径命中 2,024 次、回退 0 次。
计数包含预热和 Graph 准备。

### 性能（2026-11-11）

指标是 CPU 开销：正式测量窗口内主机侧代码的耗时，四个 rank 取均值，同步等待
的时间不计入。

测量方法：

- 业务入口为原 `vllmBench_lite.sh`，沿用脚本默认工作量。
- 全关与候选各一臂，每臂独立重启服务并运行一轮。
- 候选臂只设置 `VLLM_HOST_OPT_METADATA=on`，其余优化开关均关闭。
- 计时期间 profiler、诊断计数和 `verify` 均关闭。
- 本次为单对观测，无重复运行，无置信区间。

两臂均完成 100/100 请求，四个 rank 各有 1,664 个 Graph 轮次、1,692 个正式
轮次。

| 配置 | CPU 开销（s） | CPU 开销变化 | 输出吞吐（token/s） | 吞吐变化 | 平均 TPOT（ms） | 平均 TTFT（ms） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全关 | 4.067 | 0.00% | 330.28 | 0.00% | 21.835 | 214.946 |
| 仅开启 ILU 元数据 | 3.888 | −4.40% | 331.18 | +0.27% | 21.767 | 215.610 |

以上为单对观测，吞吐和时延变化的重复性尚待验证。

## 修订记录

| 日期 | 修订内容 |
| --- | --- |
| 2026-12-09 | 统一元数据术语、轮次数值格式和诊断开关说明。 |
