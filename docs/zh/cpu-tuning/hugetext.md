# 代码段透明大页（hugetext）

Python 服务（如 vLLM）启动后，`libpython3.11`、`libtorch_cpu`、`libtorch_python`、numpy 的 `_multiarray_umath` 等共享库的只读可执行代码段（`.text`）会被映射进进程地址空间。普通映射按 4 KiB 页管理，`libtorch_cpu` 这类库的代码段可达数十至数百 MB，使取指路径上的 iTLB 压力和页表开销增大。

hugetext 把代码段复制到匿名映射，使其享受 2 MiB 透明大页（THP），再通过一次 `mremap` 移回原虚拟地址，做到地址不变、字节不变、只改变页的后端。

## 适用基线

与 [CPython 特定工作负载 PGO + LTO](pgo_lto.md#适用基线) 一致。

| 项目 | 值 |
| --- | --- |
| 解释器版本 | CPython 3.11.6 |
| 架构 | ARM64（aarch64） |
| 编译器 | GCC 13.3.0 |
| 优化等级 | `-O3` |
| 目标负载 | vLLM V1 推理引擎，Qwen3-32B-W8A8，TP=4 |

运行前提：Linux 内核需支持 THP，`/sys/kernel/mm/transparent_hugepage/enabled` 不能为 `never`，`hpage_pmd_size` 为 `2097152`（2 MiB）；实现依赖 `/proc/self/maps`、`/proc/self/smaps`、`madvise` 与 `mremap`。

## 设计

### 为什么不能直接用系统 THP 或静态 HugeTLB

- 普通 `.so` 的文件映射（file-backed executable mapping）内核通常不会为其分配 THP，`MADV_HUGEPAGE` 直接对文件映射也基本无效。
- 静态 HugeTLB 需要预先预留 `nr_hugepages`、占用固定内存并修改启动配置，对已有服务不友好。
- 因此 hugetext 把代码段复制到匿名映射，让匿名映射享受 THP，再一次性移回原虚拟地址。

### 组成

| 组件 | 作用 |
| --- | --- |
| `hugetext.py`（Python 控制层） | 读环境变量、调用原生扩展、维护记录、生成报告、注册 `HUGETEXT_AFTER` 二次补齐钩子 |
| `_hugetext.c` → `_hugetext<SOABI>.so`（原生扩展） | 读 `/proc/self/maps`、复制映射、`madvise`、`mprotect`、`mremap` |
| `sitecustomize.py`（启动钩子） | Python 启动初始化时自动导入；仅当 `HUGETEXT_LIBS` 非空时导入 `hugetext` 并调用 `hugetext.install()` |

### 单次 remap 流程（`_hugetext.c: remap()`）

1. 用 `sscanf` 解析 `/proc/self/maps`，筛选权限为 `r-xp`（私有、只读、可执行）、带文件路径且路径包含 `HUGETEXT_LIBS` 任一子串的映射，写入 `ranges[]`（上限 `MAX_RANGES=4096`）。
2. 对每个映射计算 2 MiB 对齐的内部区间 `[lo, hi)`：`lo = align_up(start, 2MiB)`，`hi = align_down(end, 2MiB)`；若 `hi <= lo`，该映射标记为 `too small or unaligned`，不处理（映射头尾未对齐部分保留原文件页）。
3. `replace_range()` 内依次执行：
   - `mmap(NULL, size + 2MiB, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)` 申请足够大的匿名区域，并把 `copy` 对齐到 2 MiB 边界，多余的头部/尾部 `munmap` 掉；
   - `madvise(copy, size, MADV_HUGEPAGE)`（若定义了 `MADV_HUGEPAGE`），提示内核使用 THP；
   - `memcpy(copy, lo, size)` 把原代码段字节复制进匿名映射；
   - `mprotect(copy, size, PROT_READ|PROT_EXEC)` 恢复只读可执行（不做 RWX）；
   - `mremap(copy, size, size, MREMAP_MAYMOVE|MREMAP_FIXED, lo)` 一次系统调用把匿名映射移回原虚拟地址 `lo`，覆盖原文件映射；
   - `__builtin___clear_cache(lo, hi)` 同步指令缓存。
4. 返回每个匹配映射的记录：`path / start / end / lo / hi / status / errno`，`status` 取 `ok`、`too small or unaligned`、`mmap`、`mprotect`、`mremap` 等。

关键点：

- 替换后映射的虚拟地址和代码字节完全不变，只有页的后端从文件页变成匿名页；内核可在后续缺页/合并时把它变成 2 MiB THP。
- `mremap` 是单次系统调用，`mmap` 期间内核持有 `mmap_lock` 并做 TLB shootdown，执行流看到的是旧页或内容相同的新页。
- `madvise` 只是提示。`status=ok` 只表示映射替换成功，不代表所有页已经成为大页，需要看 `/proc/<pid>/smaps` 的 `AnonHugePages` 或 `hugetext.report()` 的 `anon_huge_kb`。
- 已替换的区间变成匿名映射，不再具有文件路径，后续再次 `remap()` 不会重复匹配，天然幂等。

### 启动时序与二次补齐（`hugetext.py`）

1. Python 启动初始化阶段，`sitecustomize.py` 检测到 `HUGETEXT_LIBS` 非空，调用 `hugetext.install()`。
2. `install()` 先执行一遍 `remap()`，此时通常只能覆盖已加载的 `libpython3.11`。
3. 默认 `HUGETEXT_AFTER="torch,numpy"`：向 `sys.meta_path` 插入 `_AfterImport` 查找器，在 `torch`、`numpy` 各自 `exec_module` 结束后再调用一次 `remap()`，覆盖这两个模块导入后才加载的 `libtorch_cpu`、`libtorch_python`、`_multiarray_umath`。
4. `_Loader.exec_module` 中 `remap()` 的异常被吞掉，保证优化不会把正常的 import 变成失败。
5. `report()` 读取 `/proc/self/smaps`，按 `lo` 地址关联 `AnonHugePages` 字段，给出每个已处理区间当前的大页量 `anon_huge_kb`。
6. 若设置了 `HUGETEXT_REPORT=<目录>`，每个进程写出 `<pid>.json`（先写 `.tmp` 再 `os.replace`）。

### 环境变量

| 变量 | 含义 |
| --- | --- |
| `HUGETEXT_LIBS` | 逗号分隔的路径子串列表，非空才启用，例如 `libpython3.11,libtorch_cpu,libtorch_python,_multiarray_umath` |
| `HUGETEXT_AFTER` | 这些模块导入完成后再执行一遍 remap，默认 `torch,numpy` |
| `HUGETEXT_REPORT` | 输出每进程 JSON 报告的目录（可选） |

### 边界与限制

- 仅支持 Linux，依赖 `/proc/self/maps`、`/proc/self/smaps`、`madvise`、`mremap`。
- 只处理私有只读可执行的文件映射 `r-xp`；代码段不足一个 2 MiB 对齐区间的库返回 `too small or unaligned`。
- `HUGETEXT_LIBS` 是路径子串匹配，应从目标进程 `/proc/<pid>/maps` 确认库名，避免过宽子串。
- 目标库必须是私有只读可执行映射（非共享、非可写、非匿名）。
- 替换进程地址空间映射属于运行时技巧，必须先在目标镜像和代表性负载下做功能与稳定性验证，再用于生产。
- 源码没有架构专属分支；`HUGE_SIZE` 固定为 2 MiB，与基线 ARM64 的 PMD 大小一致；`__builtin___clear_cache` 用于在替换代码段后同步指令缓存。

## 使能

以下命令在容器内以 root 执行，除非特别注明「宿主机」。路径按实际环境调整。

### 1. 前置检查

内核 THP 状态与 CPU 架构：

```bash
uname -m
cat /sys/kernel/mm/transparent_hugepage/enabled
cat /sys/kernel/mm/transparent_hugepage/defrag
cat /sys/kernel/mm/transparent_hugepage/hpage_pmd_size
```

要求：`uname -m` 与基线架构一致（`aarch64`）；`enabled` 不能是 `never`（`[always]` 或 `[madvise]` 均可）；`defrag` 建议为 `[madvise]` 或 `[always]`，否则 madvise 区域可能无法直接分配大页；`hpage_pmd_size` 必须为 `2097152`。若为 `never`，需宿主机管理员调整宿主机/容器策略。

Python 环境与头文件：

```bash
PY=/opt/corex311-cpython-vllm/bin/python3
"$PY" -V
"$PY" -c 'import sys, sysconfig, platform; print(sys.executable); print(platform.machine()); print(sysconfig.get_config_var("SOABI"))'
"$PY" -c 'import sysconfig, os; p=os.path.join(sysconfig.get_paths()["include"], "Python.h"); print(p, os.path.exists(p))'
```

要求：`Python.h` 存在（缺失则安装对应版本的 `python3-devel` / `python3-dev`）；扩展文件名为 `_hugetext<SOABI>.so`，例如 CPython 3.11 ARM64 环境为 `_hugetext.cpython-311-aarch64-linux-gnu.so`。

编译器：

```bash
gcc --version
```

若缺失：RHEL/CentOS/openEuler 执行 `dnf install -y gcc python3-devel`；Debian/Ubuntu 执行 `apt-get install -y gcc python3-dev`。

torch / numpy 可导入：

```bash
env -u PYTHONPATH -u PYTHONHOME "$PY" \
  -c 'import torch, numpy; print(torch.__version__, torch.__file__); print(numpy.__version__, numpy.__file__)'
```

### 2. 从源码构建并部署

hugetext 交付源码目录包含 `pkg/setup.py`、`pkg/src/_hugetext.c`、`pkg/src/hugetext.py` 与 `pkg/build_hugetext.sh`。清理旧产物后执行构建脚本：

```bash
export HUGETEXT_SOURCE_DIR=/path/to/hugetext
export HUGETEXT_PYTHON=/opt/corex311-cpython-vllm/bin/python3
export HUGETEXT_DEPLOY_DIR="$HUGETEXT_SOURCE_DIR/runtime"

rm -rf "$HUGETEXT_SOURCE_DIR/pkg/build" "$HUGETEXT_SOURCE_DIR"/pkg/*.egg-info "$HUGETEXT_SOURCE_DIR"/pkg/src/_hugetext*.so

HUGETEXT_SOURCE_DIR="$HUGETEXT_SOURCE_DIR" \
HUGETEXT_PYTHON="$HUGETEXT_PYTHON" \
HUGETEXT_DEPLOY_DIR="$HUGETEXT_DEPLOY_DIR" \
bash "$HUGETEXT_SOURCE_DIR/pkg/build_hugetext.sh"
```

脚本依次执行：检查目录与文件 → 打印 Python 版本、架构与 `SOABI` → 在 `pkg` 目录执行 `python setup.py build_ext --inplace` → 确认 `pkg/src` 只有一个 `_hugetext*.so` → 复制 `.so` 和 `hugetext.py` 到部署目录并生成 `sitecustomize.py` → 用 `PYTHONPATH=<部署目录> HUGETEXT_LIBS=''` 验证模块可导入。

`HUGETEXT_DEPLOY_DIR` 必须是完整绝对路径，不能带前导冒号（如 `:/path` 会被脚本当成相对路径，在 `pkg/` 下建出名为 `:` 的目录）。部署目录应包含：

```text
runtime/
├── _hugetext<SOABI>.so
├── hugetext.py
└── sitecustomize.py
```

确认产物架构：

```bash
ls -l "$HUGETEXT_DEPLOY_DIR"
file "$HUGETEXT_DEPLOY_DIR"/_hugetext*.so
```

期望输出为 ARM64 的 ELF 64-bit LSB shared object。

### 3. 单进程冒烟验证

```bash
PYTHONPATH="$HUGETEXT_DEPLOY_DIR" \
HUGETEXT_LIBS='libpython3.11,libtorch_cpu,libtorch_python,_multiarray_umath' \
"$HUGETEXT_PYTHON" - <<'PY'
import torch, numpy, hugetext
print("torch", torch.__version__, torch.__file__)
print("numpy", numpy.__version__)
for r in hugetext.report():
    print(r["status"], "errno=%s" % r["errno"], "anon_huge_kb=%s" % r["anon_huge_kb"], r["path"])
PY
```

注意：`PYTHONPATH` 要精确设置为 `runtime` 目录，不要把已有的 `PYTHONPATH` 追加进来，否则 3.11 解释器可能导入其它 Python 版本的包。

判定标准：

- 每个目标库都出现记录且 `status` 为 `ok`；
- `anon_huge_kb` 约等于该区间大小（KiB），例如 4 MiB 的对齐区间约 `4096`；
- `too small or unaligned` 表示该库可执行段不足一个 2 MiB 对齐区间，可忽略或从 `HUGETEXT_LIBS` 中剔除。

启动时 `sitecustomize.py` 触发 `install()` 先处理 `libpython3.11`；默认 `HUGETEXT_AFTER=torch,numpy` 在 `torch`、`numpy` 导入完成后各再执行一次 `remap()`，因此 `libtorch_cpu`、`libtorch_python`、`_multiarray_umath` 会被处理。若某库没有出现，先用运行中进程的 `/proc/<pid>/maps` 核对真实库名。

### 4. 在服务启动时启用

在启动服务的同一条命令环境中设置 `PYTHONPATH` 与 `HUGETEXT_LIBS`：

```bash
PYTHONPATH="$HUGETEXT_DEPLOY_DIR" \
HUGETEXT_LIBS=libpython3.11,libtorch_cpu,libtorch_python,_multiarray_umath \
bash <服务启动脚本>
```

需要留档每进程报告时追加 `HUGETEXT_REPORT`：

```bash
mkdir -p /tmp/hugetext-report
PYTHONPATH="$HUGETEXT_DEPLOY_DIR" \
HUGETEXT_LIBS=libpython3.11,libtorch_cpu,libtorch_python,_multiarray_umath \
HUGETEXT_REPORT=/tmp/hugetext-report \
bash <服务启动脚本>
```

注意：

- 服务 fork/spawn 出的 worker 会继承这些环境变量；若启动脚本内部重置环境，要确认三个变量没有被清掉。
- `libpython3.11` 子串要与服务实际 Python 小版本一致（例如 3.12 环境应写 `libpython3.12`）。
- Python 以 `-S`、`-E` 或 `-I` 启动时 `sitecustomize.py` 不会自动生效（`-S` 跳过 `site`；`-E`/`-I` 忽略 `PYTHONPATH`），需改启动方式或在应用代码显式 `import hugetext; hugetext.install()`。
- 若目标环境自带同名 `sitecustomize.py` 被 `PYTHONPATH` 下的这份遮蔽，可改为把 `hugetext.pth`（内容 `import os; os.environ.get("HUGETEXT_LIBS") and __import__("hugetext").install()`）放进 `site-packages`，或把 `install()` 逻辑并入原有 `sitecustomize.py`。

### 5. 对长驻服务逐进程核验

主进程成功不代表 worker 成功，必须逐 PID 确认。在宿主机执行：

```bash
docker exec -i <容器名> bash -s <<'SH'
for pid in $(pgrep -f '[V]LLM::Worker_TP'); do
  printf 'PID=%s ' "$pid"
  if grep -q '/_hugetext\./' "/proc/$pid/maps"; then
    printf 'hugetext=loaded '
  else
    printf 'hugetext=missing '
  fi
  awk '
    /^[[:xdigit:]]+-[[:xdigit:]]+[[:space:]]/ { exec_anon = ($2 == "r-xp" && NF == 5) }
    exec_anon && /^AnonHugePages:/ { total += $2 }
    END { printf "匿名执行段大页=%.0f MiB\n", total / 1024 }
  ' "/proc/$pid/smaps"
done
SH
```

结果解读：

- `hugetext=loaded`：`_hugetext*.so` 已映射进该 worker 进程（只能证明扩展加载成功）。
- `hugetext=missing`：该 worker 没有继承环境变量或不是用同一 Python 环境启动，需排查启动方式。
- `匿名执行段大页=X MiB`：进程内所有满足 `r-xp` 且匿名（maps 行只有 5 个字段，无路径）的映射的 `AnonHugePages` 之和。替换后的代码段会变成匿名可执行映射计入其中；大于 0 且与目标库代码段大小量级相符才说明大页真正生效。该汇总可能包含其他来源的匿名可执行映射，需归属到具体库时结合 `/proc/<pid>/maps` 与 `smaps` 逐段核对。

若使用了 `HUGETEXT_REPORT`，还应核对报告覆盖所有相关 PID（主进程 + 各 worker）：

```bash
for report in /tmp/hugetext-report/*.json; do
  echo "=== $report ==="
  cat "$report"
done
```

报告里每个 `status: ok` 的记录对应一个已替换区间，`anon_huge_kb` 为该区间当前的大页 KiB 数，预期等于 `(hi - lo) / 1024` 附近。

## 性能验证

对比版本：

- 基线：不启用 hugetext。
- hugetext：服务启动时设置 `PYTHONPATH` 与 `HUGETEXT_LIBS`。

采用同目录 [Compact Greedy 与独立输出头小图](compact_greedy_token_graph.md) 中的 H+G 口径：H+G 是完整 worker span 扣除已截获同步 API 时间 S 的 wall 残差，包含间隙，不等于纯 CPU 时间或设备 kernel 时间。

| 指标 | 结果 |
| --- | ---: |
| H+G 平均提升 | **4%** |

在相同业务脚本与环境变量下对比，启用 hugetext 使 H+G 平均提升 4%。纳入性能对比前，需先在目标进程确认 `hugetext.report()` 中目标库 `status=ok` 且 `anon_huge_kb` 接近区间大小。

## 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| 构建脚本最后 `ModuleNotFoundError: No module named '_hugetext'` | `HUGETEXT_DEPLOY_DIR` 写了前导冒号或相对路径，文件被拷到错误目录；删掉误建目录并用绝对路径重跑。 |
| `import torch` 报 `Failed to load PyTorch C extensions` | `PYTHONPATH`/`PYTHONHOME` 污染了 3.11 环境的 `sys.path`；使用精确的 `PYTHONPATH=<runtime>` 或先 `unset PYTHONPATH`。 |
| 脚本报 `expected one _hugetext*.so ... found 2` | `pkg/src` 残留旧架构 `.so` 或 `build/` 缓存；清理后重跑。 |
| `wrong ELF class` / 加载器架构错误 | 误用了其它架构的旧 `.so`，删除后重建。 |
| Python ABI 不匹配 | 扩展名中的 ABI 标签必须与 `SOABI` 一致，用目标 Python 重建。 |
| `status` 不是 `ok`，例如 `mprotect` / `mremap` 且 errno 为 1 或 13 | SELinux/seccomp/LSM 可能禁止匿名 `PROT_EXEC` 或 `mremap`；检查 `getenforce`、容器 seccomp profile 与内核日志。 |
| `status: ok` 但 `anon_huge_kb` 为 0 或偏小 | 检查 THP `enabled`、`defrag`、内存压力与碎片；运行一段时间后再查。 |
| `status: too small or unaligned` | 该库可执行段不足 2 MiB 对齐区间，属正常提示，可忽略或从 `HUGETEXT_LIBS` 移除。 |
| 服务主进程有报告、worker 没有 | worker 未继承环境变量或由其他 Python 启动；用第 5 节的脚本逐 PID 核验。 |
| Worker 里 `hugetext=loaded` 但匿名大页为 0 | 只证明扩展加载；检查 `HUGETEXT_LIBS` 子串是否匹配实际加载的库路径，以及 `HUGETEXT_AFTER` 是否触发了二次 remap。 |

## 修订记录

| 日期 | 修订内容 |
| --- | --- |
| 2026-12-17 | 新增代码段透明大页设计、使能与验证文档。 |
