# DeepSeek V4 CPU Prefill优化说明

本文档介绍DeepSeek V4模型在vLLM 0.28.0上的纯CPU Prefill推理优化补丁合集，覆盖补丁清单、使用方法与验证结果，适用于需要在950 / 920B Pro服务器上部署DeepSeek V4纯CPU推理的用户。

## 概述

本补丁集面向 950 / 920B Pro 服务器，提供 DeepSeek V4（DeepSeek-V4-Flash / Pro）模型在 vLLM 0.28.0 上的纯 CPU Prefill 推理优化，覆盖 BF16 与 W8A8（INT8）两条精度路径。主要内容包括：

- DeepSeek V4 CPU 平台支持与模型执行路径（稀疏注意力 Sparse MLA、注意力阶段融合、Decoder 执行、MTP 集成、mHC 集成）。
- MoE 后端与量化路径集成（Plan V2 MoE backend、W8A8 权重加载、FP8 权重量化重排）。
- 亲和性与调度优化（NUMA worker 绑定/节点组、Router 按 token 跨 TP rank 拆分、混合 decode/Prefill 批次）。
- 配套的启动脚本、验收脚本、性能与精度测试用例、调优 profile 与模型配置。

## 适用版本

- 基线：社区版 vLLM 官方 release tag `v0.28.0`（提交 `2cf0a6915`）。补丁在该 tag 及其发布前基线提交 `1af5a386c` 上均已验证可干净应用。
- 配套算子库：fused_cpp（DeepSeek V4 CPU 内核，BF16/W8A8，Linux AArch64，依赖 SVE/i8mm），见 boostkit/kdnn-pre 仓库。

## 补丁清单

| 补丁 | 内容 |
| ------------ | ------------ |
| 0008-vllm_0.28.0-dsv4-cpu-platform-and-model.patch | DeepSeek V4 CPU 平台注册、模型执行路径（attention 融合、decoder、MTP、mHC、fp8 requant）等 |
| 0009-vllm_0.28.0-dsv4-cpu-moe-integration.patch | MoE/量化集成（Plan V2 后端控制、权重预打包缓存、路由采集等，fused_cpp 桥接文件单独提交） |
| 0010-vllm_0.28.0-dsv4-cpu-tests.patch | 单元测试与 Prefill 工作流测试 |
| 0011-vllm_0.28.0-dsv4-cpu-scripts-and-tools.patch | 启动/验收/性能脚本与工具（serve、accept、2K benchmark、MMLU 等） |
| 0012-vllm_0.28.0-dsv4-cpu-benchmarks-profiles-configs.patch | 调优 profile、benchmark 数据集说明与模型配置 |
| 0013-vllm_0.28.0-dsv4-cpu-docs.patch | DeepSeek V4 CPU 设计与验证文档 |

注：`vllm/model_executor/layers/fused_moe/experts/fused_cpp_cpu_moe.py`（fused_cpp 集成层）与 `vllm/models/deepseek_v4/cpu/sparse_mla.py`（Sparse MLA）两个模块单独提交。

## 使用方法

```bash
git checkout v0.28.0      # vLLM 0.28.0 官方 release tag
git apply patch/0008-vllm_0.28.0-dsv4-cpu-platform-and-model.patch
git apply patch/0009-vllm_0.28.0-dsv4-cpu-moe-integration.patch
git apply patch/0010-vllm_0.28.0-dsv4-cpu-tests.patch
git apply patch/0011-vllm_0.28.0-dsv4-cpu-scripts-and-tools.patch
git apply patch/0012-vllm_0.28.0-dsv4-cpu-benchmarks-profiles-configs.patch
git apply patch/0013-vllm_0.28.0-dsv4-cpu-docs.patch
```

## 验证结果

- 920B Pro（W8A8，TP4，每 rank 80 核，2048 token×51 cases，10s 间隔，50 样本）：平均 3.043s，吞吐 673.0 tok/s。
- 950（W8A8，TP4，每 NUMA 44 物理核，同口径）：平均 3.490s，吞吐 586.8 tok/s。
- 精度验收（四字段提取用例 24 例，覆盖 512~8192 输入长度）：920B Pro 与 950 均 24/24 正确，无乱码、无截断、无错误。

## 已解决的问题

无

## 遗留问题

无

## 修订记录

|文档版本| 发布日期   | 修改说明         |
|----------| ---------- | ---------------- |
|01| 2026-11-18 | 第一次正式发布。 |
