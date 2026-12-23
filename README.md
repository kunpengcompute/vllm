# vLLM Ascend DSA KV 卸载

[English](./README_en.md) · [特性介绍](./docs/zh/feature_introduction.md) · [安装指南](./docs/zh/user_guide.md#环境准备) · [使用指南](./docs/zh/user_guide.md) · [版本说明书](./docs/zh/release_notes.md)

本分支提供 vLLM Ascend `v0.30.0rc2` 的 DSA（DeepSeek Sparse Attention）KV 卸载补丁，用于减少长上下文推理时历史 KV 占用的显存。8 卡示例使用 `GLM-5.3 W4A4C8` 的 128 专家裁剪权重，默认启用融合取数、[拆层预取](./docs/zh/feature_introduction.md#工作原理)和多 token 预测（MTP3）。

## 最新消息

- 2026-12-22 新增主框架补丁和 KVIP（KV Intelligence Plane）算子补丁，提供分步取数与融合取数的[部署和验证方法](./docs/zh/user_guide.md)。

## 项目介绍

上下文越长，主模型需要保存的历史 KV 越多。稀疏注意力在每一步解码时只读取 Top-K 选中的位置。如果把全部历史 KV 放在卡上，很多数据在当前步用不到，却一直占用显存。

开启卸载后，预填充阶段把完整的 KV 页写入主机内存（DDR），卡上显存（HBM）保留常用的 KV 和最近生成的 KV。解码时，选中的位置如果还在卡上，就直接复用。缺失的部分由 KVAF（KV Access Fabric）从 DDR 读回。

同组的层可以共享 Top-K 位置，但每层都要读取自己的 KV。开启拆层预取后，框架在当前层计算注意力时就开始读取下一层的 KV，减少下一层等待数据的时间。示例保留了模型的 MTP 层，每轮提出 3 个候选 token。主模型接受的候选越多，生成相同长度的输出所需的解码轮数就越少。

### KVIP 算子补丁

Top-K 选出的是 token 在序列中的位置。KV 卸载后，注意力算子还需要知道每个位置的数据在卡上的哪个槽位。KVIP（KV Intelligence Plane）提供了完成这一步的专用算子。比如同一请求、同一层的 2 条查询都选中位置 42，卡上又没有这份 KV，KVIP 只安排 1 次回取，2 条查询共用取回的结果。

| 解码路径 | 框架和算子的分工 |
| --- | --- |
| 分步取数 `batch_get` | 框架先算 Top-K，LIDU 查表、去重并分配槽位。框架再调用 KVAF BatchGet 把缺失的 KV 读入对应槽位 |
| 融合取数 `li_fetch` | LIFetchV2 把一批请求分成多轮。借助 KVAF 回取上一轮的 KV 时，下一轮可以继续计算索引分数 |

首次部署沿用 `scripts/start_vllm_server.sh` 顶部的 `kvaf_decode_backend=li_fetch`。需要分步排查索引、槽位映射和回取时，先停止模型和 KVAF CPU 服务，将该项改为 `batch_get`，再依次启动 CPU 服务和模型服务。两条路径的对比方法见[调优建议](./docs/zh/user_guide.md#调优建议)。

### 安装入口

本例已在单机 8 张昇腾 950 上验证。8 卡保留 128 个路由专家，用于模拟 16 卡运行完整模型时的单卡专家数。每个 MoE 层在 DP8、EP8 下每卡加载 16 个路由专家（128 ÷ 8），与 DP16、EP16 下的全量配置（256 ÷ 16）相同。权重选择和两机参数见[选择专家权重](./docs/zh/user_guide.md#选择专家权重)。安装前请核对[运行镜像与软件版本](./docs/zh/release_notes.md#软件版本配套说明)及[模型和并行配置要求](./docs/zh/feature_introduction.md#约束与限制)。

启动前检查宿主机 `/proc/meminfo` 中的 `MemAvailable`。仅 KVAF 服务就需要预留 896 GiB 主机内存（每个工作进程 112 GiB，共 8 个）。扣除这部分后，剩余可用内存还要覆盖模型加载、运行时工作区及其他进程的新增峰值，并留出系统余量。

1. 按[容器启动命令](./docs/zh/user_guide.md#运行镜像和容器)挂载驱动、权重和依赖。默认[联网安装](./docs/zh/user_guide.md#联网安装)，脚本会下载 [BoostKit KVAF](https://gitcode.com/boostkit/kvaf.git) 并检出 `6fb3d707`。已有源码时可[使用本地仓库](./docs/zh/user_guide.md#使用本地仓库)。
2. 在 vLLM Ascend 源码根目录应用 5 份[主框架补丁](./patch/vllm-ascend/)，再到上一级工作目录应用 8 份[KVIP 算子补丁](./patch/KVIP/)，生成与 `vllm-ascend/` 同级的 `KVIP/`。两组补丁都要应用。
3. [构建框架和算子](./docs/zh/user_guide.md#构建框架和算子)后，确认输出包含 `CHECK_OK` 和 `KVIP and KVAF imports OK`。启动服务后按[验证步骤](./docs/zh/user_guide.md#验证特性)检查模型响应、8 个工作进程的实际 KV 回取量和主模型接受的 MTP3 候选 token 数。

## 目录结构

```text
vllm/
├── patch/
│   ├── vllm-ascend/                                      # 主框架补丁
│   │   ├── 0001-kvaf-config-layout-and-admission.patch   # 配置、缓存布局和请求调度
│   │   ├── 0002-kvaf-transfer-and-prefill.patch          # KV 传输和预填充写回
│   │   ├── 0003-decode-hot-cache-and-prefetch.patch      # 解码热区和逐层预取
│   │   ├── 0004-runner-sfa-and-graph.patch               # 模型执行、稀疏注意力和图模式
│   │   └── 0005-service-and-validation.patch             # 服务启动和验证
│   └── KVIP/                                             # KVIP 算子补丁
│       ├── 0001-common-runtime.patch                     # 公共运行时和构建脚本
│       ├── 0002-lidu.patch                               # 槽位映射和缺失项去重
│       ├── 0003-update-abc.patch                         # 尾部环形缓存更新
│       ├── 0004-publish-pages.patch                      # DDR 页地址发布
│       ├── 0005-slot-lru.patch                           # CPU 端槽位替换
│       ├── 0006-lifetch-urma.patch                       # LIFetch URMA
│       ├── 0007-lifetch-ubmem.patch                      # LIFetch UBmem
│       └── 0008-lifetch-v2.patch                         # LIFetchV2 分轮融合取数
├── docs/
│   ├── zh/                                               # 中文文档
│   │   ├── feature_introduction.md                       # DSA KV 卸载特性介绍
│   │   ├── user_guide.md                                 # 安装、启动和验证
│   │   ├── menu_vllm.md                                  # 文档导航
│   │   └── release_notes.md                              # 版本说明书
│   ├── en/                                               # 英文文档
│   └── LICENSE                                           # 文档许可证
├── LICENSE                                               # 代码许可证
├── CC-BY                                                 # 文档许可条款
├── README.md                                             # 中文项目介绍
└── README_en.md                                          # 英文项目介绍
```

## 版本说明

主框架补丁基于 vLLM Ascend `v0.30.0rc2`，配套 vLLM `v0.30.0`。两组补丁各自从 `0001` 开始，按组内编号依次应用。安装前请核对[版本说明书](./docs/zh/release_notes.md)中的软件和硬件要求。

## 学习文档

| 资源名称 | 资源简介 |
| --- | --- |
| [特性介绍](./docs/zh/feature_introduction.md) | 了解 KV 写回与回取流程、算子分工和适用场景 |
| [安装指南](./docs/zh/user_guide.md#环境准备) | 检查依赖、应用两组补丁、构建并验证安装 |
| [文档导航](./docs/zh/menu_vllm.md) | 按任务查找安装、配置、验证和排查步骤 |
| [版本说明书](./docs/zh/release_notes.md) | 核对框架、算子和传输依赖版本，了解使用限制 |
| [DSA KV 卸载使用指南](./docs/zh/user_guide.md) | 选择专家权重、启动服务、验证解码回取和排查问题 |

## 贡献声明

问题和功能建议可提交到 [Issues](https://gitcode.com/boostkit/vllm/issues)。反馈运行问题时，请附上框架版本、补丁编号、取数路径和复现步骤。提交代码前请阅读 [BoostKit 贡献指南](https://gitcode.com/boostkit/community/blob/master/docs/contributor/contributing.md)，技术交流可前往[讨论专区](https://gitcode.com/boostkit/community/discussions)。

## 许可证书

项目代码采用 [Apache License 2.0](./LICENSE)，文档采用 [CC BY 4.0](./docs/LICENSE)。KVIP 补丁保留相关许可声明，应用后见 `KVIP/LICENSE` 和 `KVIP/LICENSE-CANN`。

## 修订记录

| 文档版本 | 修订日期 | 修订记录 |
| --- | --- | --- |
| 01 | 2026-12-22 | 首次发布 DSA KV 卸载补丁及配套文档。 |
