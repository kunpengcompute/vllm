# 版本说明书

## 修改记录

| 文档版本 | 发布日期 | 修改说明 |
| --- | --- | --- |
| 02 | 2026-12-25 | 新增《常见问题》配套文档说明。 |
| 01 | 2026-12-22 | 第一次正式发布。 |

## 版本配套说明

### 产品版本信息

| 项目 | 内容 |
| --- | --- |
| 产品名称 | Kunpeng BoostKit |
| 产品版本 | 26.3.0 |
| 软件名称 | vLLM-ops（vLLM 0.23.0 CoreX CPU 优化） |
| 软件版本 | V1.0.0 |

### 软件版本配套说明

**表 1 软件版本配套表**

| 软件类型 | 版本 |
| --- | --- |
| vLLM（社区版） | 0.23.0 |
| vLLM（CoreX 5.0.0 分发版） | 0.23.0+corex.5.0.0 |
| 天数 CoreX | 5.0.0 |
| PyTorch | 2.10.0+corex.5.0.0 |
| CPython | 3.11.6（构建与性能基线）；ILU 元数据扩展支持 CPython 3.11 和 3.12 |
| NumPy | 1.26.4 |
| GCC | 13.3.0 |
| mimalloc | v3.6.1 |

### 硬件版本配套说明

**表 2 硬件版本配套表**

| 设备类型 | 设备型号/规格 |
| --- | --- |
| 处理器 | 鲲鹏920新型号处理器（ARM64，aarch64） |
| 加速卡 | 天数天垓150 GPU（转测环境使用 4 张加速卡，tensor parallel 4） |
| 服务器 | 支持 NUMA 绑定的 ARM64 服务器（鲲鹏 GPU 亲和性插件场景要求至少 2 个 NUMA 节点） |

### 操作系统配套说明

**表 3 操作系统配套表**

| 操作系统 | 版本要求 |
| --- | --- |
| openEuler | 22.03 LTS、24.03 LTS（aarch64） |

### 病毒扫描结果

不涉及软件包发布，不涉及病毒扫描。

## 版本兼容性说明

本版本适用于 vLLM 0.23.0 社区版及 vLLM 0.23.0+corex.5.0.0 分发版，不适用于其他 vLLM 版本。补丁 0001 至 0003 应用于 vLLM 0.23.0 源码树；其中补丁 0002 生成的 CoreX 5.0.0 适配补丁 `adaptations/CoreX-5.0.0/patches/0001-corex-host-opt-metadata-ilu.patch` 依赖 `0.23.0+corex.5.0.0` 分发版中的厂商文件（如 `ilu_flash_attn.py`），仅适用于带有 ILU 后端的 CoreX 5.0.0 安装环境，不适用于纯上游 vLLM 0.23.0 源码树。补丁 0004 至 0006 适用于 vLLM 0.23.0 及 0.23.0+corex.5.0.0 正式构建；0.23.0.devN 等开发版本不支持鲲鹏 GPU 亲和性插件。

## 版本使用注意事项

- 七项优化默认关闭，按需开启。主机侧路径优化与 ILU Attention 元数据主机侧快路径支持 `verify` 模式，更换模型或配置时建议先用 `verify` 跑通，再切换到 `on`。
- 补丁按 0001 至 0006 的顺序应用，每份补丁先执行 `git apply --check`，检查通过后再执行 `git apply`。
- `compact_greedy`、`sample_logits_cudagraph` 默认关闭，需要写入 `compilation-config` 后重启服务生效。
- 鲲鹏 GPU 亲和性插件仅在启动参数包含 `--numa-bind` 且未给出 `--numa-bind-nodes` 时介入，`KPAFFINITY_MODE` 默认值为 `auto`；未传入 `--numa-bind` 时插件不会执行节点提交。
- 性能测量时需关闭 `verify` 和 `VLLM_HOST_OPT_DIAGNOSTICS` 诊断计数；不同测量条件下得到的性能数字不可直接比较。
- 设置 `VLLM_PLUGINS` 时必须同时保留厂商 platform 插件，例如 `VLLM_PLUGINS=iluvatar,kpaffinity`，否则 vLLM 会回退到 CUDA 平台查找编译扩展并报 `No module named 'vllm._C'`。
- CPython PGO + LTO、mimalloc 和代码段透明大页在构建或运行时阶段使能，不修改 vLLM 代码；部署前需在目标镜像和代表性负载下完成功能与稳定性验证。

## V1.0.0

### 更新说明

本版本面向鲲鹏920新型号处理器及天数 CoreX 5.0.0 vLLM 0.23.0，首次发布 CPU 侧优化补丁合集，覆盖主机侧执行路径、ILU Attention 元数据、输出头采样、NUMA 亲和性、CPython 解释器、内存分配器和代码段大页七个方向。

#### 新增特性

**表 4 新增特性表**

| 编号/特性ID | 描述 | 目的 |
| --- | --- | --- |
| 1 | 主机侧路径优化：在 `GPUModelRunner` 中提供 inputs、arena、bookkeeping 和 positions 四项主机侧优化，默认关闭，支持单项开关、`verify` 对照和诊断计数。 | 减少每步前后的 Python 和 NumPy 工作，降低 Host CPU 开销。转测中四项全开使 Host CPU 开销降低 10.04%。 |
| 2 | ILU Attention 元数据主机侧快路径：在主机侧推导 ILU Attention 元数据，使用打包的 int32 缓冲区完成一次上传，消除两次阻塞的 `.item()` 设备到主机读取。 | 降低 CoreX 5.0.0 分发版 ILU Attention 后端的元数据组装开销。转测中 CPU 开销降低 4.40%。 |
| 3 | Compact Greedy 与独立输出头小图：各 TP rank 先选本地候选再汇集，冷阶段捕获完整 hidden 到 token 的输出头计算并按精确行数回放。 | 降低 TP 汇聚通信量和输出头逐步下发开销，保持 greedy 结果一致。 |
| 4 | 鲲鹏 GPU 亲和性插件：通过 Provider、可信 PCI BDF 与 sysfs PCIe 父链推导设备所在 NUMA 节点，交回 vLLM 的 `numactl` 绑定路径。 | 在框架原生无法查询设备 NUMA 节点的平台上自动完成绑核，无需手工填写节点列表。 |
| 5 | CPython 特定工作负载 PGO + LTO：基于实际 vLLM 推理负载采集多进程 Profile，合并后进行 CPython 反馈优化编译。 | 使 CPython 编译优化更贴近 vLLM 业务执行路径。独立配对实验中 H 几何平均改善 2.262%。 |
| 6 | mimalloc 内存分配器调优：使用 mimalloc v3.6.1 替换 vLLM 进程 CPU 侧默认内存分配器，配合 `MIMALLOC_PURGE_DELAY` 和 `MIMALLOC_ARENA_IS_NUMA_LOCAL` 参数。 | 降低多线程内存分配与释放开销，改善内存局部性。对比中 H+G 平均提升 2%。 |
| 7 | 代码段透明大页（hugetext）：把共享库只读可执行代码段复制到匿名映射并享受 2 MiB THP，再通过 `mremap` 移回原虚拟地址。 | 降低代码段取指路径的 iTLB 压力和页表开销。对比中 H+G 平均提升 4%。 |

#### 修改特性

无

#### 删除特性

无

### 已解决的问题

无

### 遗留问题

无

## 版本配套文档

### V1.0.0版本配套文档

| 文档名称 | 内容简介 | 交付形式 |
| --- | --- | --- |
| 《特性介绍》 | 提供各优化特性的基本概念、软件架构、规格、应用场景和原理描述。 | 开源仓 |
| 《版本说明书》 | 提供版本配套信息、兼容性说明、使用注意事项和特性变更信息。 | 开源仓 |
| 《快速入门》 | 提供补丁应用、服务启动和特性验证的快速操作指导。 | 开源仓 |
| 《安装指南》 | 提供环境准备、补丁安装、组件构建和卸载的完整操作指导。 | 开源仓 |
| 《常见问题》 | 汇总安装、部署和使用过程中的高频问题与解答。 | 开源仓 |

### 获取文档的方法

您可以通过访问[开源仓](https://gitcode.com/boostkit/vllm/tree/vllm-corex-v0.23.0-CPU-tuning)浏览和获取相关文档。文档入口见[菜单](./menu.md)。
