# vLLM Ascend v0.30.0rc2 DSA KV 卸载补丁版本说明书

[文档导航](./menu_vllm.md) · [English](../en/release_notes.md)

DSA KV 卸载用于长上下文推理。主模型将完整的 KV 页写入主机 DDR，解码时按 Top-K 位置回取卡上缺少的 KV，减少历史数据对 HBM 的占用。安装或升级前，请核对配套版本、功能变更和使用限制，评估对现有部署的影响，再安排补丁应用和验证。

## 修改记录

| 文档版本号 | 修订日期 | 修改说明 |
| --- | --- | --- |
| 01 | 2026-12-22 | 首次发布 DSA KV 卸载补丁及配套文档。 |

## 版本配套说明

### 产品版本信息

| 产品名称 | 产品版本 | 配套软件 |
| --- | --- | --- |
| vLLM Ascend | `v0.30.0rc2`（提交 `8fde6d4e`） | vLLM `v0.30.0` |

本文按补丁适配的 vLLM Ascend 版本记录变更。目标分支为 `vllm-ascend-v0.30.0-DSA-offload`。

### 软件版本配套说明

| 软件类型 | 版本 |
| --- | --- |
| KVIP 专用算子 | 提交 `fa6bf1d10d41fdb9d383bc83b80523c2ed683d83` |
| [KVAF 传输依赖](https://gitcode.com/boostkit/kvaf.git) | 提交 `6fb3d707aaa240b2cb0c969e330792ef132a5e10`，安装脚本校验该版本 |
| 运行镜像标签 | `daily-releases-v0.30.0-a5-openeuler-cann9.2.0_20261016144033-20261020-r14` |
| 本地镜像 ID | `sha256:6aba788b878c674edd5f7c574eb7e8509460dfe25d510700061add5753a8cb05` |
| 镜像仓库摘要 | `sha256:bac325e0f53e1b2b6b9906fc2450b7351579753f5106e7f533607f1cca06feff` |
| CANN 构建 | `9.2.0_20261016144033` |
| Python | `3.12.13` |
| vLLM | `0.30.0+empty` (`ced6857afa0ea7b2e3f0846a62e1394e90f15607`) |
| PyTorch / torch-npu | `2.10.0+cpu` / `2.10.0.post7` |
| Triton / triton-ascend | `3.6.0` / `3.6.0+dev20261013220622` |
| Transformers | `5.14.1` |
| 构建工具 | CMake 3.26 及以上，支持 C++17 和 OpenMP 的编译器 |

按[运行镜像和容器](./user_guide.md#运行镜像和容器)中的步骤准备镜像，核对表中的标签、ID 和摘要。其他 `v0.30.0rc2` 镜像可能包含不同的 CANN 算子。安装时在 `8fde6d4e` 基线上应用主框架补丁，再用可编辑安装替换镜像预装的 vLLM Ascend。

### 硬件版本配套说明

下表列出 `GLM-5.3 W4A4C8` 示例的硬件配置。

| 设备类型 | 设备型号或规格 |
| --- | --- |
| 推理设备 | 单机 8 张昇腾 950，TP=1、DP=8、EP=8 |
| 主机内存 | 每个工作进程为卸载的 KV 预留 112 GiB DDR，8 个进程共 896 GiB |
| 传输设备 | 支持 URMA 的 UB 设备，运行环境需有对应驱动和设备访问权限 |

启动 KVAF CPU 服务前，读取宿主机 `/proc/meminfo` 中的 `MemAvailable`（KiB）。按 `MemAvailable ÷ 1024 ÷ 1024 − 896` 估算扣除 KV 预算后的可用内存（GiB）。这部分内存需覆盖模型加载、运行时工作区和其他进程的新增峰值，并留出系统余量。调整工作进程数或 `kvaf_ddr_size_gb` 时，用两者的乘积替换 896。

### 操作系统配套说明

| 操作系统 | 版本 | 使用范围 |
| --- | --- | --- |
| openEuler | 24.03 LTS SP4 | 八卡示例的容器系统，使用 128 专家权重、融合取数、拆层预取和 MTP3 |

## 版本使用注意事项

- 同一 CANN 版本的不同构建可能带有不同的内置算子。请保留配套的 torch-npu 和 triton-ascend，完成短请求和长上下文回取验证后再进行性能测试。
- 默认构建需要 AICPU 交叉编译器、设备侧 securec 和 CANN 包及配置目录写权限。
- KVIP 源码由 8 份补丁生成。安装脚本默认下载 KVAF 并校验 Git 提交。无法访问远端时，按[使用本地仓库](./user_guide.md#使用本地仓库)中的步骤指定已下载的 KVAF 源码。
- 在不同目录分别应用主框架和 KVIP 补丁。工作目录中已有 `KVIP/` 时，请新建工作目录，避免覆盖本地修改。
- 框架默认关闭卸载，示例启动脚本默认开启。使用 Model Runner V1，流水线并行、预填充上下文并行和解码上下文并行均设为 1。
- 在 `scripts/start_vllm_server.sh` 中，`kvaf_decode_backend` 选择解码取数路径。示例默认用 `li_fetch` 融合取数。需要分步检查索引计算和 KV 回取时，改用 `batch_get`。融合取数对索引头数、批量和热区容量的要求见[约束与限制](./feature_introduction.md#约束与限制)。
- 示例开启拆层预取。`kvaf_transport_backend=aiv_direct` 表示每组首层通过 URMA 按地址直接读取缺失的 KV，组内后续层使用 `aicpu_gather` 预取。使用 `li_fetch` 时，首层可指定 `aiv_direct` 或 `aiv_gather`，也可设为 `auto` 在两者中自动选择。详见[配置参数](./user_guide.md#配置参数)。

## v0.30.0rc2

### 更新说明

| 变更类型 | 变更项 | 变更说明 |
| --- | --- | --- |
| 新增 | 主模型 KV 卸载 | 将预填充生成的完整 KV 页写入 DDR，按周期写回解码阶段新增的完整页。 |
| 新增 | 分步取数 `batch_get` | 使用 LIDU 将 Top-K 位置映射到 HBM 槽位，对缺失项去重后调用 KVAF BatchGet。 |
| 新增 | 融合取数 `li_fetch` | 使用 LIFetchV2 分轮处理请求，让前一轮的 KV 回取与下一轮的索引计算重叠执行。 |
| 新增 | 服务与验证脚本 | 启动 KVAF CPU 服务和模型服务，检查模型响应并统计解码时的回取量。 |

### 已解决的问题

首版补丁无单独的问题修复记录。

## 版本配套文档

| 文档名称 | 内容简介 | 交付形式 | 获取方式 |
| --- | --- | --- | --- |
| 版本说明书 | 核对运行环境、依赖版本和适用范围 | Markdown | [版本配套说明](#版本配套说明) |
| 安装与部署指南 | 应用补丁、构建算子并启动服务 | Markdown | [安装指南](./user_guide.md#环境准备) |
| 开发与调试指南 | 了解算子输入输出、回取路径和参数约束 | Markdown | [KVIP 算子补丁](./feature_introduction.md#kvip-算子补丁)和[配置参数](./user_guide.md#配置参数) |
| 验证指南 | 验证模型输出和解码回取，按需撤回补丁 | Markdown | [验证特性](./user_guide.md#验证特性) |
