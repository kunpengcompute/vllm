# 快速入门

本文档介绍鲲鹏 BoostKit vLLM-ops 在鲲鹏平台上的快速安装与调用方法，适用于需要在鲲鹏920新型号处理器和天数天垓150 GPU 环境上快速部署并验证 vLLM 0.23.0 CoreX CPU 优化特性的环境搭建人员。

## 介绍

vLLM-ops 提供面向 vLLM 0.23.0 的 CPU 侧优化补丁与配套文档，覆盖主机侧路径优化、ILU Attention 元数据主机侧快路径、Compact Greedy 与独立输出头小图、鲲鹏 GPU 亲和性插件、CPython 特定工作负载 PGO + LTO、mimalloc 内存分配器调优和代码段透明大页（hugetext）。

本文以 vLLM 0.23.0 源码树应用补丁、运行 Qwen3-32B-W8A8 模型（tensor parallel 4）为例，指导用户快速完成补丁应用、服务启动和优化特性验证。各特性的原理和规格见[特性介绍](./feature_introduction.md)，完整安装与构建步骤见[安装指南](./installation_guide.md)。

## 快速安装

### 环境检查

在执行安装前，确认以下环境满足要求：

- 处理器为鲲鹏920新型号处理器（ARM64，aarch64），加速卡为天数天垓150 GPU。
- 操作系统为 openEuler 22.03 LTS 或 24.03 LTS（aarch64）。
- 已安装与目标运行环境匹配的 vLLM 0.23.0 源码工作树，或已安装 CoreX 5.0.0 分发版的 vLLM 0.23.0+corex.5.0.0。
- 已安装 CPython 3.11.6、GCC 13.3.0 和配套的 PyTorch 2.10.0+corex.5.0.0。
- 使用鲲鹏 GPU 亲和性插件时，已安装 `numactl`，宿主机至少包含 2 个 NUMA 节点，且 sysfs 可读。

执行以下命令检查基础环境：

```bash
uname -m
python3 -V
python3 -c "import vllm, torch, numpy; print(vllm.__version__, torch.__version__, numpy.__version__)"
numactl -H | head
```

### 获取软件包

1. 获取补丁仓代码。

   ```bash
   git clone -b vllm-corex-v0.23.0-CPU-tuning https://gitcode.com/boostkit/vllm.git boostkit-vllm
   cd boostkit-vllm
   ```

2. 准备与补丁匹配的 vLLM 0.23.0 源码工作树，本文以 `/path/to/vllm-0.23.0` 为例。社区版使用该源码树完成后续构建；CoreX 5.0.0 分发版以已安装的 Python 包形式提供 vLLM，仍需通过该源码树应用补丁 0002 以获取 `adaptations/CoreX-5.0.0/` 适配目录，但不要用该源码树覆盖已安装的 vLLM 包。

3. 设置补丁目录变量，后续步骤均使用该变量。

   ```bash
   export PATCH_DIR=/path/to/boostkit-vllm/patch
   ```

## 快速开始

### 应用补丁并安装

1. 在 vLLM 0.23.0 源码工作树中按顺序检查并应用补丁 0001 至 0006。

   ```bash
   cd /path/to/vllm-0.23.0

   for p in \
     0001-vllm_0.23.0-optimize-host-paths.patch \
     0002-vllm_0.23.0-optimize-corex-ilu-metadata.patch \
     0003-vllm_0.23.0-optimize-compact-greedy-head-graph.patch \
     0004-vllm_0.23.0-add-kpaffinity-foundation.patch \
     0005-vllm_0.23.0-add-kpaffinity-integration.patch \
     0006-vllm_0.23.0-add-kpaffinity-tests.patch; do
     git apply --check "$PATCH_DIR/$p" && git apply "$PATCH_DIR/$p" \
       || { echo "FAILED: $p"; exit 1; }
   done
   ```

    应用补丁 0002 后会生成 `adaptations/CoreX-5.0.0/` 目录，社区版与 CoreX 5.0.0 分发版均通过该目录获取适配补丁与原生扩展源码。

2. 社区版源码树路径：安装已打补丁的 vLLM 源码树，并确认原生扩展可以导入。

   ```bash
   cd /path/to/vllm-0.23.0
   python3 -m pip install --no-deps --no-build-isolation -e .
   python3 -c "import vllm, vllm._host_opt_native; print(vllm.__version__)"
   ```

3. CoreX 5.0.0 分发版路径：不重装 vLLM 源码树，使用实际运行 vLLM 的解释器在 `adaptations/CoreX-5.0.0/` 目录下构建并安装 ILU 元数据原生扩展，并向已安装的 vLLM 包应用适配补丁。

   ```bash
   PY=$(python3 -c 'import sys; print(sys.executable)')
   cd /path/to/vllm-0.23.0/adaptations/CoreX-5.0.0
   cmake -S native -B native/build -DPython_EXECUTABLE="$PY"
   cmake --build native/build
   cmake --install native/build

   SP=$("$PY" -c "import os, vllm; print(os.path.dirname(vllm.__file__))")
   patch -p1 -d "$SP" < patches/0001-corex-host-opt-metadata-ilu.patch
   ```

   其中 `PY` 为实际运行 vLLM 的解释器路径，例如目标 venv 中的 `python3`。

### 启动推理服务

以下命令以 Qwen3-32B-W8A8 模型为例，模型路径和工作目录按实际环境替换。

1. 设置优化开关和环境变量。

   ```bash
   export CUDA_VISIBLE_DEVICES=0,1,2,3
   export VLLM_WORKER_MULTIPROC_METHOD=spawn
   export VLLM_HOST_OPT=on
   export KPAFFINITY_MODE=auto
   export KPAFFINITY_PROVIDER=auto
   ```

   若设置了 `VLLM_PLUGINS`，必须同时保留厂商 platform 插件，例如 `export VLLM_PLUGINS=iluvatar,kpaffinity`。

2. 启动服务。

   ```bash
   python3 -m vllm.entrypoints.openai.api_server \
     --model /path/to/Qwen3-32B-W8A8 \
     --tensor-parallel-size 4 \
     --numa-bind \
     --distributed-executor-backend mp \
     --compilation-config '{"compact_greedy":true,"sample_logits_cudagraph":true,"sample_logits_cudagraph_scope":"all_admitted"}' \
     --host 127.0.0.1 --port 8000
   ```

   若模型需要加载仓库中的自定义模型代码，再按需添加 `--trust-remote-code`；该选项会执行模型仓库中的代码，仅可用于可信模型。

3. 确认服务可用。

   ```bash
   curl http://127.0.0.1:8000/health
   curl http://127.0.0.1:8000/v1/models
   ```

4. 发送推理请求。

   ```bash
   curl http://127.0.0.1:8000/v1/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"<模型名称>","prompt":"Hello","max_tokens":16}'
   ```

### 验证优化特性

1. 在服务启动日志中检查主机侧优化状态，预期可以看到 `Host opt modes`、`active` 和 `fallback reasons`。

   ```bash
   grep -E 'Host opt modes|Compact token graph status' <服务日志文件>
   ```

2. 检查鲲鹏 GPU 亲和性插件日志，确认插件已加载并提交节点。

   ```bash
   grep '\[kpaffinity\]' <服务日志文件>
   ```

   预期包含 `installed vLLM subprocess hook`、`selected NUMA nodes=... source=generic` 和 `decision=commit` 等日志。

3. 检查 EngineCore 与 Worker 进程的实际 CPU 绑定。

   ```bash
   pgrep -af 'EngineCore'
   ps -eo pid,comm | grep -E 'VLLM::(EngineCore|Worker)'
   grep Cpus_allowed_list /proc/<EngineCore PID>/status
   ```

4. 对长驻服务逐进程确认 hugetext 和 mimalloc 是否生效。

   ```bash
   for pid in $(pgrep -f '[V]LLM::Worker_TP'); do
     grep -q '/_hugetext\./' "/proc/$pid/maps" && echo "$pid hugetext=loaded" || echo "$pid hugetext=missing"
     grep -q 'libmimalloc' "/proc/$pid/maps" && echo "$pid mimalloc=loaded" || echo "$pid mimalloc=missing"
   done
   ```

更多验证方法见[安装指南](./installation_guide.md)和各特性说明。

### 停用优化

将 `VLLM_HOST_OPT` 设为 `off`，将已单独开启的子项设为 `off`，将 `compact_greedy` 和 `sample_logits_cudagraph` 设为 `false`，将 `KPAFFINITY_MODE` 设为 `off` 或启动时不传 `--numa-bind`，然后重启服务。

## 更多功能

| 功能 | 说明 | 参考文档 |
| --- | --- | --- |
| 主机侧路径优化 | 通过 `VLLM_HOST_OPT` 及单项开关控制 inputs、arena、bookkeeping 和 positions。 | [特性介绍](./feature_introduction.md) |
| ILU Attention 元数据主机侧快路径 | 通过 `VLLM_HOST_OPT_METADATA` 控制，支持 `off`、`on` 和 `verify`。 | [特性介绍](./feature_introduction.md) |
| Compact Greedy 与独立输出头小图 | 通过 `compilation-config` 中的 `compact_greedy` 和 `sample_logits_cudagraph` 控制。 | [特性介绍](./feature_introduction.md) |
| 鲲鹏 GPU 亲和性插件 | 通过 `KPAFFINITY_MODE`、`KPAFFINITY_PROVIDER` 等环境变量配置，配合 `--numa-bind` 使用。 | [特性介绍](./feature_introduction.md) |
| CPython 特定工作负载 PGO + LTO | 按安装指南完成插桩编译、Profile 采集和反馈优化编译，使用优化后的解释器启动服务。 | [安装指南](./installation_guide.md) |
| mimalloc 内存分配器调优 | 构建 mimalloc 后通过 `LD_PRELOAD` 使能，并设置 `MIMALLOC_PURGE_DELAY=5000`、`MIMALLOC_ARENA_IS_NUMA_LOCAL=1`。 | [安装指南](./installation_guide.md) |
| 代码段透明大页（hugetext） | 构建并部署 hugetext 运行时后，通过 `PYTHONPATH` 和 `HUGETEXT_LIBS` 使能。 | [安装指南](./installation_guide.md) |
| 版本配套信息 | 查看产品版本、软件配套、硬件配套和兼容性说明。 | [版本说明书](./release_notes.md) |

## 常见问题

### Q1 启动后没有任何 kpaffinity 日志是什么原因

按以下顺序检查：入口点是否安装；`VLLM_PLUGINS` 白名单是否包含 `kpaffinity`；`PYTHONPATH` 是否包含插件入口点目录；vLLM 版本是否满足 0.23.0 正式版本门禁。

### Q2 启动时报 No module named vllm._C 怎么办

`VLLM_PLUGINS` 只写了 `kpaffinity`，需要把厂商 platform 插件也加上，例如 `VLLM_PLUGINS=iluvatar,kpaffinity`。

### Q3 日志出现 unvalidated vLLM version 是什么意思

框架版本不是 0.23.0 正式版本或带本地标识的 `0.23.0+<本地标识>` 构建，auto 模式下插件不会安装 Hook，请改用正式构建。

### Q4 日志显示 numa_bind=False 插件没有生效

启动参数未传 `--numa-bind`。插件不代为启用该开关，加上后重启服务。

### Q5 主机侧优化没有生效怎么办

确认使用 GPU model runner，且未使用 `CPUModelRunner` 或 `XPUModelRunner`；检查启动日志中的 `Host opt modes` 和 `fallback reasons`；确认 `bookkeeping` 所需的 `vllm._host_opt_native` 扩展已构建并可导入。`positions` 依赖 `arena`，且要求 context-parallel world size 为 1。

### Q6 compact greedy 或小图没有生效怎么办

确认启动参数中已设置 `compact_greedy` 和 `sample_logits_cudagraph`，并检查日志中的 `Compact token graph status`。仅严格 greedy 请求走 compact 路径，带 logprobs、penalty、grammar 或自定义 token 修改的请求会执行原路径。

### Q7 启动报找不到 libmimalloc.so.3.6 怎么办

确认 `LD_PRELOAD` 中 mimalloc 路径和版本号正确，并确认 `HOST_TOOLKIT` 指向包含 `liblitehost.so` 的目录，且变量在启动服务前已导出。

### Q8 hugetext 状态不是 ok 怎么办

检查内核 THP 状态，`transparent_hugepage/enabled` 不能为 `never`，`hpage_pmd_size` 必须为 2097152；`status` 为 `mprotect` 或 `mremap` 且 errno 为 1 或 13 时，检查 SELinux、seccomp 或 LSM 是否禁止匿名 `PROT_EXEC` 或 `mremap`；`status` 为 `too small or unaligned` 表示该库代码段不足一个 2 MiB 对齐区间，可忽略或从 `HUGETEXT_LIBS` 中移除。

### Q9 PGO 反馈编译提示找不到 Profile 怎么办

确认合并后的 `.gcda` 文件已放入对应的构建对象目录，且与插桩版的对象路径一致；反馈编译时启用 `-fprofile-correction` 处理计数不一致；确认使用的是构建目录中的 `./python` 或安装后的解释器检查编译配置。

## 修订记录

| 文档版本 | 发布日期 | 修改说明 |
| --- | --- | --- |
| 01 | 2026-12-22 | 第一次正式发布。 |
