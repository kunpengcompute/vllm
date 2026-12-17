# vLLM 0.23.0 CoreX CPU 优化转测指南

适用于鲲鹏平台上的天数天垓 150、CoreX 5.0.0、CPython 3.11 和配套的 PyTorch 2.10.0。转测模型为 Qwen3-32B-W8A8。七项优化默认关闭。

## 补丁与文档

| 顺序 | 补丁 | 内容 | 文档 |
| --- | --- | --- | --- |
| 1 | [0001](../../../patch/0001-vllm_0.23.0-optimize-host-paths.patch) | 输入准备、arena、positions、bookkeeping | [主机侧优化设计](host_opt_design.md) · [主机侧优化使用说明](host_opt_usage.md) |
| 2 | [0002](../../../patch/0002-vllm_0.23.0-optimize-corex-ilu-metadata.patch) | CoreX ILU Attention 元数据 | [ILU Attention 元数据主机侧快路径](ilu_metadata.md) · [CoreX 5.0.0 适配](ilu_metadata_usage.md) |
| 3 | [0003](../../../patch/0003-vllm_0.23.0-optimize-compact-greedy-head-graph.patch) | compact greedy、独立输出头小图 | [Compact Greedy 与独立输出头小图](compact_greedy_token_graph.md) |

## 应用补丁

在与补丁匹配的 vLLM 0.23.0 源码工作树中执行，先把 PATCH_DIR 改成交付仓库中 patch 目录的绝对路径。每份补丁检查通过后再应用。

```bash
PATCH_DIR=/path/to/boostkit-vllm/patch

git apply --check "$PATCH_DIR/0001-vllm_0.23.0-optimize-host-paths.patch"
git apply         "$PATCH_DIR/0001-vllm_0.23.0-optimize-host-paths.patch"

git apply --check "$PATCH_DIR/0002-vllm_0.23.0-optimize-corex-ilu-metadata.patch"
git apply         "$PATCH_DIR/0002-vllm_0.23.0-optimize-corex-ilu-metadata.patch"

git apply --check "$PATCH_DIR/0003-vllm_0.23.0-optimize-compact-greedy-head-graph.patch"
git apply         "$PATCH_DIR/0003-vllm_0.23.0-optimize-compact-greedy-head-graph.patch"
```

按目标环境现有的源码构建流程构建 vLLM，确认运行环境可以导入 `vllm._host_opt_native`。第 2 份外层补丁会生成 `adaptations/CoreX-5.0.0/`。该目录内的补丁应用到带有 ILU 后端的 CoreX 安装环境，元数据原生扩展也在该环境单独构建。具体命令见 [CoreX 5.0.0 适配](ilu_metadata_usage.md)。

## 配置与验证

- 在现有服务配置中设置 `VLLM_HOST_OPT=on` 可开启四项 Host 路径优化。ILU 元数据 未单独设置时也继承该值。单项开关和 `verify` 模式见 [Host 使用说明](host_opt_usage.md) 与 [ILU 元数据 说明](ilu_metadata.md)。
- 将 `"compact_greedy": true` 和 `"sample_logits_cudagraph": true` 合并进现有 `compilation-config`。scope、捕获行数和显存预算见 [采样配置](compact_greedy_token_graph.md#配置与代码位置)。
- 启动后检查 Worker 日志中的 `Host opt modes`、`active` 和 `fallback reasons`。开启小图时，确认 `Compact token graph status` 及实际捕获的 `keys`。先按各文档执行功能验证，再关闭 `verify` 和诊断计数，用同一业务脚本做性能对照。
- 停用时设置 `VLLM_HOST_OPT=off`，将已单独开启的子项设为 `off`，同时将两个采样布尔开关设为 `false`，然后重启服务。

转测需求见 [Issue #12](https://gitcode.com/boostkit/vllm/issues/12)。

## 构建与运行时优化

以下优化在构建或运行时阶段使能，不修改 vLLM 代码，也不需要 vLLM 补丁：

| 优化 | 内容 | 文档 |
| --- | --- | --- |
| CPython PGO + LTO | 基于实际 vLLM 推理负载采集 Profile 的 CPython PGO + LTO 构建 | [CPython 特定工作负载 PGO + LTO](pgo_lto.md) |
| mimalloc | 使用 mimalloc 替换 CPU 侧默认内存分配器 | [mimalloc 内存分配器调优](mimalloc.md) |
| 代码段透明大页 | 将 libpython、libtorch 等共享库代码段迁移到匿名 2 MiB 大页映射 | [代码段透明大页（hugetext）](hugetext.md) |

## 修订记录

| 日期 | 修订内容 |
| --- | --- |
| 2026-12-09 | 统一补丁索引与文档标题。 |
| 2026-12-17 | 新增 CPython 特定工作负载 PGO + LTO、mimalloc 与代码段透明大页文档索引。 |
