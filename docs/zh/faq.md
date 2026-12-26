# 常见问题

本文档汇总鲲鹏 BoostKit vLLM-ops 在安装、部署和使用过程中的高频问题与解答，适用于 vLLM 0.23.0 及 CoreX 5.0.0 分发版 vLLM 0.23.0+corex.5.0.0 的环境搭建与运维人员快速自查与解决。各特性的原理和规格见[特性介绍](./feature_introduction.md)，安装步骤见[安装指南](./installation_guide.md)，快速上手见[快速入门](./quick_start.md)。

## Q1：启动后没有任何 kpaffinity 日志是什么原因？

### 问题 Question

启动服务后日志中没有任何 `[kpaffinity]` 相关输出。

### 回答 Answer

按以下顺序检查：

1. 确认插件入口点已安装。
2. 确认 `VLLM_PLUGINS` 白名单包含 `kpaffinity`。
3. 确认 `PYTHONPATH` 包含插件入口点目录。
4. 确认 vLLM 版本为 0.23.0 正式版本或带本地标识的厂商构建，满足插件版本门禁。

## Q2：启动时报 No module named vllm._C 怎么办？

### 问题 Question

启动服务时报错：

```text
ModuleNotFoundError: No module named 'vllm._C'
```

### 回答 Answer

`VLLM_PLUGINS` 中只写了 `kpaffinity`。需要同时保留厂商 platform 插件，例如：

```bash
export VLLM_PLUGINS=iluvatar,kpaffinity
```

## Q3：日志出现 unvalidated vLLM version 是什么意思？

### 问题 Question

启动日志中出现 `unvalidated vLLM version`。

### 回答 Answer

当前 vLLM 版本不是 0.23.0 正式版本或带本地标识的 `0.23.0+<本地标识>` 构建，auto 模式下插件不会安装 Hook。请改用正式构建，例如 `0.23.0+corex.5.0.0`。

## Q4：日志显示 numa_bind=False，插件没有生效？

### 问题 Question

启动日志中显示 `numa_bind=False`，插件没有执行节点提交。

### 回答 Answer

启动参数未传 `--numa-bind`。插件不代为启用该开关，在启动命令中加上 `--numa-bind` 后重启服务。

## Q5：方式 B 安装脚本找不到 vLLM 包或写入根目录怎么办？

### 问题 Question

执行鲲鹏 GPU 亲和性插件方式 B 安装脚本时，提示找不到 vLLM 包，或插件被错误写入根目录。

### 回答 Answer

确认使用目标 vLLM 环境的 `python3` 执行，且对 `site-packages` 有写权限。安装脚本已使用 `set -euo pipefail`，并校验 `SRC` 与 `SP` 非空且目录存在；若仍失败，检查 `SRC` 是否指向已打补丁源码树中的 `vllm/plugins/kpaffinity`，以及 `SP` 是否为目标 vLLM 包目录。

## Q6：主机侧优化没有生效怎么办？

### 问题 Question

设置 `VLLM_HOST_OPT=on` 后，主机侧优化没有生效，或日志中报告部分功能未激活。

### 回答 Answer

按以下顺序检查：

- 确认使用 GPU model runner，且未使用 `CPUModelRunner` 或 `XPUModelRunner`；使用这两种 runner 时日志会显示 `unsupported model runner`。
- 查看启动日志中的 `Host opt modes`、`active` 和 `fallback reasons`，或检查 `runner.host_opt.status()`。
- `bookkeeping` 报告不可用时，确认 `vllm._host_opt_native` 扩展已通过源码构建并可导入。
- `positions` 未激活时，确认已启用 `arena`，且 context-parallel world size 为 1；查看 `status()["reasons"]` 和 warning 日志。
- `arena` 未激活时，确认未启用 speculative decoding、异步 speculative decoding 或 elastic expert parallelism，且请求数未超过 `VLLM_HOST_OPT_ARENA_MAX_REQS`。
- `inputs` 仅在异步调度生效、每步每个请求调度一个 token、没有 speculative token 且所有请求延续自上一轮时生效。
- 单项开关优先于 `VLLM_HOST_OPT`，确认没有通过单项开关将功能设为 `off`。

## Q7：compact greedy 或独立输出头小图没有生效或被回退怎么办？

### 问题 Question

已设置 `compact_greedy` 或 `sample_logits_cudagraph`，但日志显示未生效或请求被回退到原路径。

### 回答 Answer

确认启动参数中已设置 `compact_greedy` 和 `sample_logits_cudagraph`，并检查日志中的 `Compact token graph status`。仅严格 greedy 请求走 compact 路径，带 logprobs、penalty、grammar、自定义 token 修改或使用未知 LogitsProcessor 的请求会执行原路径。小图还要求 scope、精确行数 key 和合同检查通过；不满足时直接执行完整 compact 输出头。

## Q8：CPython PGO 的 PY_CFLAGS_NODIST 中没有 -fprofile-use 怎么办？

### 问题 Question

业务反馈优化版 CPython 构建后，检查 `PY_CFLAGS_NODIST` 未发现 `-fprofile-use`。

### 回答 Answer

反馈编译阶段未注入 PGO 使用参数。检查插桩版和反馈优化版 Makefile 中的 `CFLAGS_NODIST` 与 `LDFLAGS_NODIST` 配置，确认反馈优化版通过这两个变量注入 `-fprofile-use` 等参数，并使用构建目录中的 `./python` 检查：

```bash
./python -c "import sysconfig; print(sysconfig.get_config_var('PY_CFLAGS_NODIST')); print(sysconfig.get_config_var('PY_LDFLAGS_NODIST'))"
```

## Q9：CPython PGO 反馈编译提示找不到 Profile 怎么办？

### 问题 Question

反馈优化版 CPython 编译时提示找不到 Profile。

### 回答 Answer

合并后的 `.gcda` 文件未放入对应的构建对象目录，或与插桩版的对象路径不一致。确认已使用 `gcov-tool merge` 合并各进程 Profile，并将合并结果映射到反馈优化版对应的构建对象目录；反馈编译时启用 `-fprofile-correction` 处理计数不一致；同时确认使用构建目录中的 `./python` 或安装后的解释器检查编译配置。

## Q10：插桩版 CPython 启动后自动执行默认测试集训练怎么办？

### 问题 Question

使用插桩版 CPython 启动后，自动执行了 CPython 默认测试集的 PGO 训练。

### 回答 Answer

Makefile 的默认 `all` 目标仍为 `profile-opt`。将默认 `all` 构建目标调整为 `build_all`，避免自动执行 CPython 默认测试集的 PGO 训练，再执行 `make -j$(nproc) build_all` 和 `make -j$(nproc) altinstall`。

## Q11：业务进程没有使用优化后的 CPython 怎么办？

### 问题 Question

业务运行时没有使用 PGO + LTO 优化后的 CPython。

### 回答 Answer

检查 `sys.executable`、进程实际加载的 `libpython` 路径以及 `PY_CFLAGS_NODIST`：

```bash
python3 -c "import sys; print(sys.executable)"
python3 -c "import sysconfig; print(sysconfig.get_config_var('PY_CFLAGS_NODIST'))"
grep libpython /proc/<PID>/maps | head
```

确认业务运行时使用反馈优化版对应的 Python 解释器，或基于该解释器创建 venv，原有 PyTorch、vLLM 等业务依赖保持不变。

## Q12：CPython PGO 反馈数据计数不一致怎么办？

### 问题 Question

CPython 反馈优化编译时提示反馈数据计数不一致。

### 回答 Answer

在反馈编译时启用 `-fprofile-correction`，对反馈数据中的计数不一致进行修正。

## Q13：启动报找不到 libmimalloc.so.3.6 怎么办？

### 问题 Question

启动服务时报错：

```text
cannot open shared object file: libmimalloc.so.3.6
```

### 回答 Answer

`LD_PRELOAD` 中 mimalloc 的路径或版本号不正确。确认 `build/` 下的实际文件名，并确认 `LD_PRELOAD` 中 `liblitehost.so` 在前、`libmimalloc.so.3.6` 在后，且变量在启动服务前已导出。

## Q14：启动报找不到 liblitehost.so 怎么办？

### 问题 Question

启动服务时报找不到 `liblitehost.so`。

### 回答 Answer

`HOST_TOOLKIT` 未设置或目录中不含 `liblitehost.so`。设置 `HOST_TOOLKIT` 指向 LiteHost 工具包目录，并确认该目录下存在 `liblitehost.so`。

## Q15：/proc/PID/maps 中没有 libmimalloc 怎么办？

### 问题 Question

检查目标进程的 `/proc/<PID>/maps` 时没有发现 `libmimalloc` 映射。

### 回答 Answer

环境变量未导出或未被子进程继承。确认 `LD_PRELOAD` 与 `MIMALLOC_*` 在启动进程前已 `export`，并检查启动脚本是否清空了环境变量。

## Q16：MIMALLOC_* 参数没有生效怎么办？

### 问题 Question

已设置 `MIMALLOC_PURGE_DELAY` 或 `MIMALLOC_ARENA_IS_NUMA_LOCAL`，但参数没有生效。

### 回答 Answer

确认变量在启动进程前已 `export`，并与 `LD_PRELOAD` 同时设置；检查启动脚本是否重置环境，以及 Worker 等子进程是否继承了这些变量。

## Q17：如何回退到默认内存分配器？

### 问题 Question

使用 mimalloc 后需要回退到系统默认内存分配器。

### 回答 Answer

取消 `LD_PRELOAD` 中的 `libmimalloc`，删除 `MIMALLOC_PURGE_DELAY` 和 `MIMALLOC_ARENA_IS_NUMA_LOCAL` 两个变量后重启服务。

## Q18：构建 hugetext 报 ModuleNotFoundError: No module named '_hugetext' 怎么办？

### 问题 Question

hugetext 构建脚本最后报错：

```text
ModuleNotFoundError: No module named '_hugetext'
```

### 回答 Answer

`HUGETEXT_DEPLOY_DIR` 写了前导冒号或相对路径，文件被复制到错误目录。删除误建目录，使用完整绝对路径重新执行构建脚本。

## Q19：import torch 报 Failed to load PyTorch C extensions 怎么办？

### 问题 Question

使用 hugetext 后导入 torch 时报错：

```text
Failed to load PyTorch C extensions
```

### 回答 Answer

`PYTHONPATH` 或 `PYTHONHOME` 污染了 3.11 环境的 `sys.path`。使用精确的 `PYTHONPATH=<runtime>` 运行，或先执行 `unset PYTHONPATH`。

## Q20：hugetext 构建报 expected one _hugetext*.so ... found 2 怎么办？

### 问题 Question

hugetext 构建脚本报错：

```text
expected one _hugetext*.so ... found 2
```

### 回答 Answer

`pkg/src` 中残留旧架构的 `.so` 文件或 `build/` 缓存。清理 `pkg/build`、`pkg/*.egg-info` 和 `pkg/src/_hugetext*.so` 后重新构建。

## Q21：hugetext 扩展报 wrong ELF class 或 Python ABI 不匹配怎么办？

### 问题 Question

加载 hugetext 扩展时报 `wrong ELF class`、加载器架构错误或 Python ABI 不匹配。

### 回答 Answer

`wrong ELF class` 或加载器架构错误通常是误用了其他架构的旧 `.so`，删除后重新构建。Python ABI 不匹配时，确认扩展名中的 ABI 标签与目标 Python 的 `SOABI` 一致，并用目标 Python 重新构建。

## Q22：hugetext 的 status 不是 ok 或 anon_huge_kb 偏小怎么办？

### 问题 Question

hugetext 报告中 `status` 不是 `ok`，或 `status` 为 `ok` 但 `anon_huge_kb` 为 0 或偏小。

### 回答 Answer

检查内核 THP 状态：`transparent_hugepage/enabled` 不能为 `never`，`hpage_pmd_size` 必须为 2097152。若 `status` 为 `mprotect` 或 `mremap` 且 errno 为 1 或 13，检查 SELinux、seccomp 或 LSM 是否禁止匿名 `PROT_EXEC` 或 `mremap`，可检查 `getenforce`、容器 seccomp profile 与内核日志。若 `status: ok` 但 `anon_huge_kb` 为 0 或偏小，检查 THP `enabled`、`defrag`、内存压力与碎片，运行一段时间后再查。

## Q23：hugetext 的 status 为 too small or unaligned 是否正常？

### 问题 Question

hugetext 报告中某个库的 `status` 为 `too small or unaligned`。

### 回答 Answer

该库可执行段不足一个 2 MiB 对齐区间，属正常提示，可忽略或从 `HUGETEXT_LIBS` 中移除。

## Q24：服务主进程有 hugetext 报告但 worker 没有怎么办？

### 问题 Question

启用 hugetext 后，服务主进程生成了报告，但 worker 进程没有报告。

### 回答 Answer

worker 未继承环境变量或由其他 Python 启动。使用逐 PID 核验脚本检查各 worker 进程的 `/proc/<PID>/maps` 和 `/proc/<PID>/smaps`，确认启动脚本未清空 `PYTHONPATH`、`HUGETEXT_LIBS` 和 `HUGETEXT_AFTER`。

## Q25：Worker 中 hugetext=loaded 但匿名大页为 0 怎么办？

### 问题 Question

核验结果显示 Worker 已加载 hugetext，但匿名执行段大页为 0。

### 回答 Answer

`hugetext=loaded` 只证明扩展加载成功。检查 `HUGETEXT_LIBS` 子串是否匹配实际加载的库路径，以及 `HUGETEXT_AFTER` 是否触发了二次 remap；确认目标库的 `status` 为 `ok` 且 `anon_huge_kb` 接近区间大小。

## 修订记录

| 文档版本 | 发布日期 | 修改说明 |
| --- | --- | --- |
| 01 | 2026-12-25 | 第一次正式发布：汇总鲲鹏 GPU 亲和性插件、主机侧路径优化、Compact Greedy、CPython PGO + LTO、mimalloc 与 hugetext 相关问题。 |
