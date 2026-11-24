# DeepSeek V4 CPU Prefill优化说明

本文档介绍DeepSeek V4模型在vLLM 0.28.0上的纯CPU Prefill推理优化补丁合集，覆盖补丁清单、使用方法与验证结果，适用于需要在950 / 920B Pro服务器上部署DeepSeek V4纯CPU推理的用户。

## 概述

本补丁集面向950 / 920B Pro服务器，提供DeepSeek V4（DeepSeek-V4-Flash / Pro）模型在vLLM 0.28.0上的纯CPU Prefill推理优化，覆盖BF16与W8A8（INT8）两条精度路径。主要内容包括：

- DeepSeek V4 CPU平台支持与模型执行路径（稀疏注意力Sparse MLA、注意力阶段融合、Decoder执行、MTP集成、mHC集成）。
- MoE后端与量化路径集成（Plan V2 MoE backend、W8A8权重加载、FP8权重量化重排）。
- 亲和性与调度优化（NUMA worker绑定/节点组、Router按token跨TP rank拆分、混合decode/Prefill批次）。
- 配套的启动脚本、验收脚本、性能与精度测试用例、调优profile与模型配置。

## 适用版本

- 基线：社区版vLLM官方release tag `v0.28.0`（提交`2cf0a6915`）。补丁在该tag及其发布前基线提交`1af5a386c`上均已验证可干净应用。
- 配套算子库：fused_cpp（DeepSeek V4 CPU内核，BF16/W8A8，Linux AArch64，依赖SVE/i8mm），见boostkit/kdnn-pre仓库。

## 补丁清单

| 补丁 | 内容 |
| ------------ | ------------ |
| 0008-vllm_0.28.0-dsv4-cpu-platform-and-model.patch | DeepSeek V4 CPU平台注册、模型执行路径（attention融合、decoder、MTP、mHC、fp8 requant）等 |
| 0009-vllm_0.28.0-dsv4-cpu-moe-integration.patch | MoE/量化集成（Plan V2后端控制、权重预打包缓存、路由采集等，fused_cpp桥接文件单独提交） |
| 0010-vllm_0.28.0-dsv4-cpu-tests.patch | 单元测试与Prefill工作流测试 |
| 0011-vllm_0.28.0-dsv4-cpu-scripts-and-tools.patch | 启动/验收/性能脚本与工具（serve、accept、2K benchmark、MMLU等） |
| 0012-vllm_0.28.0-dsv4-cpu-benchmarks-profiles-configs.patch | 调优profile、benchmark数据集说明与模型配置 |
| 0013-vllm_0.28.0-dsv4-cpu-docs.patch | DeepSeek V4 CPU设计与验证文档 |

注：`vllm/model_executor/layers/fused_moe/experts/fused_cpp_cpu_moe.py`（fused_cpp集成层）与`vllm/models/deepseek_v4/cpu/sparse_mla.py`（Sparse MLA）两个模块单独提交。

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

- 920B Pro（W8A8，TP4，每rank 80核，2048 token×51 cases，10s间隔，50样本）：平均3.043s，吞吐673.0 tok/s。
- 950（W8A8，TP4，每NUMA 44物理核，同口径）：平均3.490s，吞吐586.8 tok/s。
- 精度验收（四字段提取用例24例，覆盖512~8192输入长度）：920B Pro与950均24/24正确，无乱码、无截断、无错误。

## 已解决的问题

无

## 遗留问题

无

## 修订记录

|文档版本| 发布日期   | 修改说明         |
|----------| ---------- | ---------------- |
|01| 2026-11-18 | 第一次正式发布。 |
