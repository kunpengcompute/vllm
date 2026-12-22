# 安装指南

本文档介绍鲲鹏 BoostKit vLLM-ops 的环境准备、补丁应用、vLLM 构建安装、鲲鹏 GPU 亲和性插件安装以及 CPython PGO + LTO、mimalloc 和代码段透明大页（hugetext）的构建与使能方法，适用于需要在鲲鹏平台部署 vLLM 0.23.0 及 CoreX 5.0.0 分发版 vLLM 0.23.0+corex.5.0.0 的环境搭建与运维人员。

## 准备构建环境

### 硬件与软件要求

| 项目 | 要求 |
| --- | --- |
| 处理器 | 鲲鹏920新型号处理器（ARM64，aarch64） |
| 加速卡 | 天数天垓150 GPU |
| 操作系统 | openEuler 22.03 LTS 或 24.03 LTS（aarch64） |
| vLLM | 社区版 0.23.0 源码树，或 CoreX 5.0.0 分发版 vllm 0.23.0+corex.5.0.0 |
| PyTorch | 2.10.0+corex.5.0.0（CoreX 分发版配套） |
| CPython | 3.11.6（构建与性能基线）；ILU 元数据扩展支持 CPython 3.11 和 3.12 |
| GCC | 13.3.0 |
| NumPy | 1.26.4 |
| 其他 | CMake、make、git、numactl；使用 `iluvatar-runtime-pci` Provider 时还需 `ixsmi` |

执行以下命令检查基础环境：

```bash
uname -m
cat /etc/os-release | grep PRETTY_NAME
gcc --version
python3 -V
python3 -c "import vllm, torch, numpy; print(vllm.__version__, torch.__version__, numpy.__version__)"
numactl -H | head
```

要求 `uname -m` 输出为 `aarch64`，vLLM 版本为 0.23.0 或 0.23.0+corex.5.0.0。

### 检查 THP 状态

使用代码段透明大页时，需确认内核支持透明大页：

```bash
cat /sys/kernel/mm/transparent_hugepage/enabled
cat /sys/kernel/mm/transparent_hugepage/defrag
cat /sys/kernel/mm/transparent_hugepage/hpage_pmd_size
```

要求 `enabled` 不能为 `never`（`always` 或 `madvise` 均可），`defrag` 建议为 `madvise` 或 `always`，`hpage_pmd_size` 必须为 2097152。若为 `never`，需宿主机管理员调整宿主机或容器策略。

## 安装基础依赖

以 openEuler 为例，安装编译工具、CMake、Python 开发包和 NUMA 工具：

```bash
dnf install -y gcc gcc-c++ make cmake python3-devel numactl git
```

GCC 版本要求为 13.3.0，若系统自带版本较低，需按目标环境要求安装 GCC 13.3.0 并确保 `gcc`、`g++`、`gcc-ar`、`gcc-ranlib` 可用。使用鲲鹏 GPU 亲和性插件且选择 `iluvatar-runtime-pci` Provider 时，还需保证 `ixsmi` 可执行文件可用，且 `LD_LIBRARY_PATH` 包含 ixsmi 和 libixml 所在目录。

## 获取 vLLM 源码与补丁

### 获取补丁仓

```bash
git clone -b vllm-corex-v0.23.0-CPU-tuning https://gitcode.com/boostkit/vllm.git boostkit-vllm
cd boostkit-vllm
```

### 准备 vLLM 0.23.0 源码树

社区版场景需要准备与补丁匹配的 vLLM 0.23.0 源码工作树，本文以 `/path/to/vllm-0.23.0` 为例。CoreX 5.0.0 分发版以已安装的 Python 包形式提供 vLLM 0.23.0+corex.5.0.0；使用 CoreX 分发版时仍需在 vLLM 0.23.0 源码树中应用补丁 0002 以生成 `adaptations/CoreX-5.0.0/` 适配目录，但不要用该源码树覆盖已安装的 vLLM 包。

### 补丁说明

| 顺序 | 补丁 | 内容 |
| --- | --- | --- |
| 1 | `0001-vllm_0.23.0-optimize-host-paths.patch` | 输入准备、arena、positions、bookkeeping 主机侧路径优化。 |
| 2 | `0002-vllm_0.23.0-optimize-corex-ilu-metadata.patch` | CoreX ILU Attention 元数据主机侧快路径，并生成 `adaptations/CoreX-5.0.0/`。 |
| 3 | `0003-vllm_0.23.0-optimize-compact-greedy-head-graph.patch` | compact greedy 与独立输出头小图。 |
| 4 | `0004-vllm_0.23.0-add-kpaffinity-foundation.patch` | 鲲鹏 GPU 亲和性插件的 core、providers、topology、config。 |
| 5 | `0005-vllm_0.23.0-add-kpaffinity-integration.patch` | 鲲鹏 GPU 亲和性插件的 policy、adapters、vllm_plugin 和 `pyproject.toml` 入口注册。 |
| 6 | `0006-vllm_0.23.0-add-kpaffinity-tests.patch` | 鲲鹏 GPU 亲和性插件的单元与契约测试。 |

补丁 0004 至 0006 只新增 `vllm/plugins/kpaffinity/` 与 `tests/plugins/kpaffinity/`，唯一修改的已有文件是 `pyproject.toml` 的入口注册，包括 `vllm.general_plugins` 与 `kpaffinity-topology` 脚本。

### 应用补丁

在 vLLM 0.23.0 源码工作树中执行，先把 `PATCH_DIR` 设置为本仓库 `patch` 目录的绝对路径。每份补丁先执行 `git apply --check`，检查通过后再执行 `git apply`。

```bash
export PATCH_DIR=/path/to/boostkit-vllm/patch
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

## 构建并安装 vLLM

### 社区版源码树

在已打补丁的 vLLM 源码根目录下执行：

```bash
cd /path/to/vllm-0.23.0
python3 -m pip install --no-deps --no-build-isolation -e .
```

确认运行环境可以导入原生扩展：

```bash
python3 -c "import vllm, vllm._host_opt_native; print(vllm.__version__)"
```

`vllm._host_opt_native` 是 limited API 扩展，最低版本 3.11，可用于 CPython 3.11 及之后的版本。没有该扩展的构建可以正常使用，但 `bookkeeping` 会报告不可用并保持关闭。

### CoreX 5.0.0 分发版适配

补丁 0002 生成 `adaptations/CoreX-5.0.0/` 目录，其结构如下：

```text
adaptations/CoreX-5.0.0/
├── README.md   本文件
├── docs/       各特性的设计、使用方式和自测结果
├── native/     原生扩展源码，独立 CMake 构建，只需要 CPython 头文件
├── patches/    应用到已安装 vLLM 包的补丁
└── tests/      CPU 回归测试
```

使用 CoreX 5.0.0 分发版时，适配目录来自上一步在 vLLM 0.23.0 源码树中应用补丁 0002；若目标环境只安装了 CoreX 分发版，可另取一份 vLLM 0.23.0 源码树仅应用补丁 0002 生成该目录，不要在分发版环境中执行 `pip install -e .` 覆盖已安装的 vLLM 包。

以下步骤在 `adaptations/CoreX-5.0.0/` 目录下执行，使用实际运行 vLLM 的解释器，例如目标 venv 中的 `python3`。

#### 构建并安装扩展

```bash
PY=$(python3 -c 'import sys; print(sys.executable)')
cd /path/to/vllm-0.23.0/adaptations/CoreX-5.0.0
cmake -S native -B native/build -DPython_EXECUTABLE="$PY"
cmake --build native/build
cmake --install native/build
```

扩展安装进该解释器的 vLLM 包。扩展使用完整的 CPython API，一次构建对应一个解释器次版本，支持 CPython 3.11 和 3.12，其他版本在 CMake 配置阶段被拒绝。

#### 应用适配补丁

补丁路径相对于 vLLM 包所在的 `site-packages` 目录：

```bash
PY=$(python3 -c 'import sys; print(sys.executable)')
SP=$("$PY" -c "import os, vllm; print(os.path.dirname(vllm.__file__))")
patch -p1 -d "$SP" < patches/0001-corex-host-opt-metadata-ilu.patch
```

应用前后可用特性介绍中的 SHA256 核对目标文件 `vllm/v1/attention/backends/ilu_flash_attn.py`。

#### 开启特性

ILU Attention 元数据主机侧快路径通过环境变量开启，取值为 `off`、`on` 或 `verify`。未设置时继承 `VLLM_HOST_OPT`，后者默认 `off`。`VLLM_HOST_OPT_DIAGNOSTICS` 未设置时默认为 `0`，设为 `0` 或 `off` 关闭显式诊断计数，设为 `1` 或 `on` 开启。`verify` 模式独立记录核验计数。性能测量使用 `on` 模式并关闭诊断计数。

```bash
VLLM_HOST_OPT_METADATA=on vllm serve <model>
```

#### 运行测试

在已打补丁并安装扩展的 CoreX 环境中运行：

```bash
python -m pytest -q -c /dev/null --confcutdir=tests tests/
```

## 安装鲲鹏 GPU 亲和性插件

补丁 0004 至 0006 已在“应用补丁”步骤中随全量补丁一起应用。若只需单独安装该插件，可按以下步骤操作。

### 应用插件补丁

```bash
export PATCH_DIR=/path/to/boostkit-vllm/patch
cd /path/to/vllm-0.23.0

for p in \
  0004-vllm_0.23.0-add-kpaffinity-foundation.patch \
  0005-vllm_0.23.0-add-kpaffinity-integration.patch \
  0006-vllm_0.23.0-add-kpaffinity-tests.patch; do
  git apply --check "$PATCH_DIR/$p" && git apply "$PATCH_DIR/$p" \
    || { echo "FAILED: $p"; exit 1; }
done
```

### 安装方式 A 安装已打补丁的源码树

适用于自建测试镜像。以目标 vLLM 环境属主或 root 执行，需对目标环境 `site-packages` 有写权限。在已打补丁的 vLLM 源码根目录下，用目标 vLLM 所在环境的 Python 执行：

```bash
cd /path/to/vllm-0.23.0
python3 -m pip install --no-deps --no-build-isolation -e .
```

### 安装方式 B 只补插件不重装 vLLM

适用于已装好 vLLM 的厂商镜像，需以 root 或对已安装 vLLM 包目录与 `/opt` 均有写权限的用户执行：

```bash
set -euo pipefail
SRC=/path/to/vllm-0.23.0/vllm/plugins/kpaffinity
SITE=/opt/kpaffinity-site

test -d "$SRC" || { echo "missing plugin source: $SRC"; exit 1; }

SP=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))" 2>/dev/null || true)
test -n "$SP" && test -d "$SP" || { echo "vllm package not found"; exit 1; }
test -w "$SP" || { echo "no write permission: $SP"; exit 1; }

rm -rf "$SP/plugins/kpaffinity"
cp -a "$SRC" "$SP/plugins/kpaffinity"

rm -rf "$SITE"
mkdir -p "$SITE/kpaffinity-0.1.0.dist-info"
printf 'Metadata-Version: 2.1\nName: kpaffinity\nVersion: 0.1.0\n' \
  > "$SITE/kpaffinity-0.1.0.dist-info/METADATA"
printf '[vllm.general_plugins]\nkpaffinity = vllm.plugins.kpaffinity.vllm_plugin:register\n' \
  > "$SITE/kpaffinity-0.1.0.dist-info/entry_points.txt"

export PYTHONPATH="$SITE${PYTHONPATH:+:$PYTHONPATH}"
```

方式 B 会在已安装的 vLLM 包内新增 `plugins/kpaffinity` 目录；卸载时删除该目录与 `$SITE` 即可，不影响 vLLM 其余文件。`export PYTHONPATH` 只对当前 shell 生效，需要持久生效时把该行追加到 `~/.bashrc` 或服务启动脚本，并用 `echo $PYTHONPATH` 确认其中包含 `$SITE`。

### 安装后验证

```bash
python3 -c "import importlib.metadata as m; print('vllm =', m.version('vllm'))"

python3 - <<'PY'
from importlib.metadata import entry_points
eps = [ep for ep in entry_points(group="vllm.general_plugins")
       if ep.name == "kpaffinity"]
print("entry points:", [(ep.value, ep.dist.name if ep.dist else None) for ep in eps])
assert eps, "kpaffinity 入口点缺失"
PY
```

要求 `vllm` 版本为 0.23.0 正式版本或带本地标识的厂商构建（例如 `0.23.0+corex.5.0.0`）。`0.23.0.devN+...` 之类的开发版本会被拒，auto 模式下插件不会安装 Hook，日志给出 `unvalidated vLLM version`，请改用正式构建。

## 构建运行时优化组件

以下优化在构建或运行时阶段使能，不修改 vLLM 代码，也不需要 vLLM 补丁。

### 构建 CPython 特定工作负载 PGO + LTO

源码为 CPython 3.11.6，架构为 ARM64（aarch64），编译器为 GCC 13.3.0，优化等级为 `-O3`。插桩版与反馈优化版使用独立的源码副本和安装目录，避免对象文件与构建配置相互污染。先准备两份源码副本：

```bash
cp -a /path/to/cpython-3.11.6 /path/to/cpython-3.11.6-instrumented
cp -a /path/to/cpython-3.11.6 /path/to/cpython-3.11.6-optimized
```

#### 构建插桩版 CPython

进入插桩版源码目录并设置安装前缀：

```bash
cd /path/to/cpython-3.11.6-instrumented
export INSTALL_PREFIX=/opt/cpython-pgo-instrumented
```

基础配置：

```bash
./configure \
  --prefix=${INSTALL_PREFIX} \
  --enable-shared \
  --enable-optimizations \
  --with-lto \
  --with-ensurepip=install \
  CC=/usr/bin/gcc \
  CXX=/usr/bin/g++ \
  AR=/usr/bin/gcc-ar \
  RANLIB=/usr/bin/gcc-ranlib \
  LDFLAGS="-Wl,-rpath,${INSTALL_PREFIX}/lib"
```

在生成的 Makefile 中注入 PGO 插桩参数：

```makefile
CFLAGS_NODIST = -fprofile-generate -fprofile-update=atomic
LDFLAGS_NODIST = -fprofile-generate -fprofile-update=atomic -v
```

同时将默认 `all` 构建目标从 `profile-opt` 调整为 `build_all`，避免自动执行 CPython 默认测试集的 PGO 训练。

关键编译参数为 `-O3`、`-fprofile-generate`、`-fprofile-update=atomic`、`-flto`、`-fuse-linker-plugin`、`-ffat-lto-objects`、`-flto-partition=none`。

另外，为了实现运行期间的 Profile Reset 和 Dump，在 CPython 构建过程中增加独立的桥接对象 `gcov_bridge.o`，并将其加入 `libpython` 的 `LIBRARY_OBJS`。`gcov_bridge.c`、Makefile 中 `LIBRARY_OBJS` 的追加改动以及 Reset 和 Dump 桥接接口属于 CPython 定制构建的配套交付内容，不在本仓库内。构建前需从优化交付方取得 `gcov_bridge.c` 和 CPython 侧补丁：将 `gcov_bridge.c` 放入 CPython 源码根目录，并按补丁在 Makefile 中把 `gcov_bridge.o` 追加到 `LIBRARY_OBJS`。桥接接口的符号名与调用方式以交付包中的接口说明为准，供 Profile 采集步骤调用。

桥接对象单独编译，不参与 PGO 和 LTO：

```bash
gcc -O2 -std=c11 \
  -fPIC -fno-lto \
  -fno-profile-generate \
  -fno-profile-arcs \
  -fno-test-coverage \
  -Wall -Wextra -Werror \
  -c gcov_bridge.c -o gcov_bridge.o
```

随后执行：

```bash
make -j$(nproc) build_all
make -j$(nproc) altinstall
```

最终生成带有 PGO 插桩能力和 Reset 与 Dump 控制接口的共享版 CPython。

#### 构建业务反馈优化版 CPython

进入反馈优化版源码目录并设置独立的安装前缀，基础配置与插桩版保持一致：

```bash
cd /path/to/cpython-3.11.6-optimized
export INSTALL_PREFIX=/opt/cpython-pgo-optimized
```

```bash
./configure \
  --prefix=${INSTALL_PREFIX} \
  --enable-shared \
  --enable-optimizations \
  --with-lto \
  --with-ensurepip=install \
  CC=/usr/bin/gcc \
  CXX=/usr/bin/g++ \
  AR=/usr/bin/gcc-ar \
  RANLIB=/usr/bin/gcc-ranlib \
  LDFLAGS="-Wl,-rpath,${INSTALL_PREFIX}/lib"
```

关键编译参数为 `-O3`、`-fprofile-use`、`-fprofile-correction`、`-fopt-info-inline-optimized-missed`、`-fno-semantic-interposition`、`-flto`、`-fuse-linker-plugin`、`-ffat-lto-objects`、`-flto-partition=none`。

| 参数 | 作用 |
| --- | --- |
| `-fprofile-use` | 读取业务运行采集的 Profile，指导编译器优化。 |
| `-fprofile-correction` | 对反馈数据中的计数不一致进行修正。 |
| `-fopt-info-inline-optimized-missed` | 输出函数内联优化成功及未成功的信息，便于分析编译器优化决策。 |
| `-fno-semantic-interposition` | 允许编译器在满足语义条件时进行更积极的优化。 |
| `-flto` | 启用链接时优化。 |
| `-fuse-linker-plugin` | 启用链接器插件，支持 LTO。 |
| `-ffat-lto-objects` | 生成同时包含 LTO 中间表示和普通目标代码的对象文件。 |
| `-flto-partition=none` | 采用不进行分区的 LTO 链接策略。 |

反馈编译阶段通过 `CFLAGS_NODIST` 和 `LDFLAGS_NODIST` 注入 PGO 使用参数，并将合并后的 `.gcda` 文件放入对应的 CPython 构建对象目录。最终版本不再包含插桩阶段的 `-fprofile-generate` 和 Reset 与 Dump 桥接对象。

实际构建通过构建目录中 `./python` 的 `sysconfig` 检查 `PY_CFLAGS_NODIST` 和 `PY_LDFLAGS_NODIST` 是否生效，不要使用系统 `python3`，否则读到的是系统解释器的配置：

```bash
./python -c "import sysconfig; print(sysconfig.get_config_var('PY_CFLAGS_NODIST')); print(sysconfig.get_config_var('PY_LDFLAGS_NODIST'))"
```

#### 采集业务 Profile

业务场景为 vLLM V1 推理引擎，模型为 Qwen3-32B-W8A8，并行配置为 TP=4，4 个 Worker。采集环境如下：

```bash
export UMD_MAXCOMMANDBUFFERSIZE=65536
export PYTHONHASHSEED=0
```

其中 UMD 参数设置在服务端环境，保证训练环境与后续性能测试环境一致。

Profile 采集通过 GCC 的 `GCOV_PREFIX` 和 `GCOV_PREFIX_STRIP` 控制数据输出位置，为不同进程分配独立的 Profile 目录。通过编入 `libpython` 的 Reset 与 Dump 桥接接口，控制各进程 Profile 计数器的清零和数据保存，完成业务执行数据采集。

采集完成后，使用 `gcov-tool merge` 合并各进程产生的 `.gcda` 文件，并将合并结果映射到反馈优化版对应的构建对象目录，供二次编译使用。

#### 使能与验证

PGO 和 LTO 均在 CPython 编译阶段完成，不需要通过 `LD_PRELOAD` 等运行时方式额外开启。业务运行时使用反馈优化版对应的 Python 解释器，或基于该解释器创建 venv，原有 PyTorch、vLLM 等业务依赖保持不变。

通过解释器身份、实际加载的 `libpython` 路径及编译配置检查，确认业务进程使用的是优化后的 CPython：

```bash
python3 -c "import sys; print(sys.executable)"
python3 -c "import sysconfig; print(sysconfig.get_config_var('PY_CFLAGS_NODIST'))"
grep libpython /proc/<PID>/maps | head
```

### 构建并启用 mimalloc

解压 `mimalloc-v3.6.1-linux-arm64.tar.gz` 后进入源码目录构建：

```bash
export INSTALL_TO_PATH=/opt/mimalloc
mkdir -p "$INSTALL_TO_PATH" && cd "$INSTALL_TO_PATH"
cd mimalloc-3.6.1
mkdir -p build && cd build

cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DMI_BUILD_SHARED=ON \
  -DMI_BUILD_STATIC=ON \
  -DMI_BUILD_OBJECT=OFF \
  -DMI_BUILD_TESTS=OFF \
  -DMI_OPT_ARCH=OFF \
  -DMI_PROFILE=OFF \
  -DMI_STATS=OFF \
  -DCMAKE_INSTALL_PREFIX="$INSTALL_TO_PATH"

make -j8
```

| 选项 | 作用 |
| --- | --- |
| `MI_BUILD_SHARED=ON` | 构建 `libmimalloc.so`，供 `LD_PRELOAD` 加载。 |
| `MI_BUILD_STATIC=ON` | 同时构建静态库。 |
| `MI_BUILD_OBJECT=OFF`、`MI_BUILD_TESTS=OFF` | 不构建对象库与测试程序。 |
| `MI_OPT_ARCH=OFF` | 不启用架构专属优化。 |
| `MI_PROFILE=OFF`、`MI_STATS=OFF` | 关闭性能统计，避免额外开销。 |

构建产物为 `$INSTALL_TO_PATH/mimalloc-3.6.1/build/libmimalloc.so.3.6`。使能时设置以下环境变量：

```bash
export HOST_TOOLKIT=/opt/host-toolkit
export INSTALL_TO_PATH=/opt/mimalloc

export LD_PRELOAD="$HOST_TOOLKIT/liblitehost.so:$INSTALL_TO_PATH/mimalloc-3.6.1/build/libmimalloc.so.3.6"
export MIMALLOC_PURGE_DELAY=5000
export MIMALLOC_ARENA_IS_NUMA_LOCAL=1
```

其中 `HOST_TOOLKIT` 为 LiteHost 工具包目录，提供 `liblitehost.so`；`INSTALL_TO_PATH` 为 mimalloc 安装根目录。`LD_PRELOAD` 中 `liblitehost.so` 在前、`libmimalloc.so.3.6` 在后。以上变量需在启动 vLLM 服务前导出，Worker 等子进程会继承同样的环境；若启动脚本重置环境，需确认 `LD_PRELOAD` 与 `MIMALLOC_*` 未被清除。

判定使能成功时，对 APIServer、EngineCore 与 Worker 进程分别检查：

```bash
PID=<目标进程 PID>
tr '\0' '\n' < /proc/$PID/environ | grep -E '^(LD_PRELOAD|MIMALLOC_)'
grep libmimalloc /proc/$PID/maps | head
```

通过条件为：`/proc/<PID>/environ` 中可见 `LD_PRELOAD` 包含 `libmimalloc.so.3.6`；存在 `MIMALLOC_PURGE_DELAY=5000` 与 `MIMALLOC_ARENA_IS_NUMA_LOCAL=1`；`/proc/<PID>/maps` 中存在 `libmimalloc.so.3.6` 的映射。

### 构建并启用 hugetext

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

脚本依次执行：检查目录与文件，打印 Python 版本、架构与 `SOABI`，在 `pkg` 目录执行 `python setup.py build_ext --inplace`，确认 `pkg/src` 只有一个 `_hugetext*.so`，复制 `.so` 和 `hugetext.py` 到部署目录并生成 `sitecustomize.py`，用 `PYTHONPATH=<部署目录> HUGETEXT_LIBS=''` 验证模块可导入。

`HUGETEXT_DEPLOY_DIR` 必须是完整绝对路径，不能带前导冒号，如 `:/path` 会被脚本当成相对路径，在 `pkg/` 下建出名为 `:` 的目录。部署目录应包含：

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

期望输出为 ARM64 的 ELF 64-bit LSB shared object。单进程冒烟验证：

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

注意：`PYTHONPATH` 要精确设置为 `runtime` 目录，不要把已有的 `PYTHONPATH` 追加进来，否则 3.11 解释器可能导入其他 Python 版本的包。判定标准为：每个目标库都出现记录且 `status` 为 `ok`；`anon_huge_kb` 约等于该区间大小（KiB），例如 4 MiB 的对齐区间约 4096；`too small or unaligned` 表示该库可执行段不足一个 2 MiB 对齐区间，可忽略或从 `HUGETEXT_LIBS` 中剔除。

在服务启动时启用，需在启动服务的同一条命令环境中设置 `PYTHONPATH` 与 `HUGETEXT_LIBS`：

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

注意：服务 fork 或 spawn 出的 worker 会继承这些环境变量，若启动脚本内部重置环境，要确认三个变量没有被清掉；`libpython3.11` 子串要与服务实际 Python 小版本一致，例如 3.12 环境应写 `libpython3.12`；Python 以 `-S`、`-E` 或 `-I` 启动时 `sitecustomize.py` 不会自动生效，需改启动方式或在应用代码显式执行 `import hugetext; hugetext.install()`；若目标环境自带同名 `sitecustomize.py` 被 `PYTHONPATH` 下的这份遮蔽，可改为把 `hugetext.pth` 放进 `site-packages`，或把 `install()` 逻辑并入原有 `sitecustomize.py`。

对长驻服务逐进程核验，在宿主机执行：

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

结果解读：`hugetext=loaded` 表示 `_hugetext*.so` 已映射进该 worker 进程，只能证明扩展加载成功；`hugetext=missing` 表示该 worker 没有继承环境变量或不是用同一 Python 环境启动，需排查启动方式；`匿名执行段大页=X MiB` 表示进程内所有满足 `r-xp` 且匿名映射的 `AnonHugePages` 之和，替换后的代码段会变成匿名可执行映射计入其中，大于 0 且与目标库代码段大小量级相符才说明大页真正生效。若使用了 `HUGETEXT_REPORT`，还应核对报告覆盖所有相关 PID，报告里每个 `status: ok` 的记录对应一个已替换区间，`anon_huge_kb` 预期等于区间大小的 KiB 数附近。

## 验证安装

完成上述步骤后，可按以下清单验证安装结果：

1. 验证 vLLM 与原生扩展可导入。

   ```bash
   python3 -c "import vllm, vllm._host_opt_native; print(vllm.__version__)"
   ```

2. 验证 CoreX 5.0.0 适配扩展和补丁。

   ```bash
   python3 -c "import vllm._host_opt_meta_native as m; print(m.__file__)"
   ```

3. 运行主机侧优化与 ILU 元数据 CPU 测试。

   ```bash
   cd /path/to/vllm-0.23.0
   python3 -m pytest -q tests/v1/worker/test_host_opt.py
   cd adaptations/CoreX-5.0.0
   python3 -m pytest -q -c /dev/null --confcutdir=tests tests/
   ```

4. 运行 compact greedy 与独立输出头小图相关测试。

   ```bash
   python3 -m pytest --confcutdir=tests/v1/worker -q \
     tests/v1/worker/test_output_head.py \
     tests/v1/worker/test_compact_greedy.py \
     tests/v1/worker/test_independent_head_graph.py \
     tests/v1/worker/test_compact_greedy_tp.py
   ```

5. 验证鲲鹏 GPU 亲和性插件入口点。

   ```bash
   python3 - <<'PY'
   from importlib.metadata import entry_points
   eps = [ep for ep in entry_points(group="vllm.general_plugins") if ep.name == "kpaffinity"]
   print(eps)
   assert eps, "kpaffinity 入口点缺失"
   PY
   ```

6. 启动服务后检查 Worker 日志中的 `Host opt modes`、`active`、`fallback reasons` 和 `Compact token graph status`，检查 `[kpaffinity]` 日志和进程 `Cpus_allowed_list`，并按前文方法检查 mimalloc 与 hugetext 是否在全部 Worker 进程中生效。

## 卸载

### 卸载鲲鹏 GPU 亲和性插件

方式 A 适用于已安装补丁源码树，在已打补丁的 vLLM 源码工作树中逆序回滚三份补丁，然后重新安装 vLLM：

```bash
export PATCH_DIR=/path/to/boostkit-vllm/patch
cd /path/to/vllm-0.23.0

for p in \
  0006-vllm_0.23.0-add-kpaffinity-tests.patch \
  0005-vllm_0.23.0-add-kpaffinity-integration.patch \
  0004-vllm_0.23.0-add-kpaffinity-foundation.patch; do
  git apply -R "$PATCH_DIR/$p"
done

python3 -m pip install --no-deps --no-build-isolation -e .
```

方式 B 适用于只补插件的安装方式，删除已安装 vLLM 包内的 `plugins/kpaffinity` 目录与 `$SITE` 目录，并移除 `PYTHONPATH` 中的 `$SITE`：

```bash
SP=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))")
rm -rf "$SP/plugins/kpaffinity"
rm -rf /opt/kpaffinity-site
```

停用而不卸载时，将 `KPAFFINITY_MODE` 设为 `off`，或启动时不传 `--numa-bind`。

### 卸载 CoreX 5.0.0 适配

在已打补丁的 CoreX 环境中回滚 ILU 元数据补丁并删除原生扩展：

```bash
SP=$(python3 -c "import os, vllm; print(os.path.dirname(vllm.__file__))")
patch -R -p1 -d "$SP" < /path/to/vllm-0.23.0/adaptations/CoreX-5.0.0/patches/0001-corex-host-opt-metadata-ilu.patch
rm -f "$SP/_host_opt_meta_native"*.so
```

把 `VLLM_HOST_OPT_METADATA` 设为 `off` 可在保留文件的情况下停用特性。

### 回滚全部优化补丁

在 vLLM 0.23.0 源码工作树中按与打补丁相反的顺序回滚补丁 0006 至 0001：

```bash
export PATCH_DIR=/path/to/boostkit-vllm/patch
cd /path/to/vllm-0.23.0

for p in \
  0006-vllm_0.23.0-add-kpaffinity-tests.patch \
  0005-vllm_0.23.0-add-kpaffinity-integration.patch \
  0004-vllm_0.23.0-add-kpaffinity-foundation.patch \
  0003-vllm_0.23.0-optimize-compact-greedy-head-graph.patch \
  0002-vllm_0.23.0-optimize-corex-ilu-metadata.patch \
  0001-vllm_0.23.0-optimize-host-paths.patch; do
  git apply -R "$PATCH_DIR/$p"
done
```

### 停用运行时优化

- 停用主机侧路径优化与 ILU 元数据快路径：将对应环境变量设为 `off` 后重启服务。
- 停用 compact greedy 与独立输出头小图：将 `compact_greedy` 和 `sample_logits_cudagraph` 设为 `false` 后重启服务。
- 需要回退默认分配器：取消 `LD_PRELOAD` 中的 `libmimalloc`，删除两个 `MIMALLOC_*` 变量后重启服务。
- 停用 hugetext：去掉启动环境中的 `PYTHONPATH` 与 `HUGETEXT_LIBS` 后重启服务。
- 停用 PGO + LTO：改回使用原 CPython 解释器启动服务。

## 故障案例

### 鲲鹏 GPU 亲和性插件相关

| 现象 | 原因与处理 |
| --- | --- |
| 启动后没有任何 `[kpaffinity]` 日志 | 按顺序检查入口点是否安装、`VLLM_PLUGINS` 是否包含 `kpaffinity`、`PYTHONPATH` 是否包含插件入口点目录、vLLM 版本是否满足 0.23.0 门禁。 |
| 启动时报 `No module named 'vllm._C'` | `VLLM_PLUGINS` 只写了 `kpaffinity`，需同时保留厂商 platform 插件，例如 `VLLM_PLUGINS=iluvatar,kpaffinity`。 |
| 日志出现 `unvalidated vLLM version` | 框架版本不是 0.23.0 正式版本或带本地标识的 `0.23.0+<本地标识>` 构建，auto 模式下插件不会安装 Hook，请改用正式构建。 |
| 日志显示 `numa_bind=False` | 启动参数未传 `--numa-bind`，插件不代为启用该开关，加上后重启服务。 |
| 方式 B 安装脚本找不到 vLLM 包或写入根目录 | 脚本已使用 `set -euo pipefail` 并校验 `SRC` 与 `SP`，确认使用目标 vLLM 环境的 python3 执行，且对 `site-packages` 有写权限。 |

### CPython PGO + LTO 相关

| 现象 | 原因与处理 |
| --- | --- |
| `PY_CFLAGS_NODIST` 中没有 `-fprofile-use` | 反馈编译未注入 PGO 使用参数，检查 `CFLAGS_NODIST` 与 `LDFLAGS_NODIST`。 |
| 反馈编译提示找不到 Profile | 合并后的 `.gcda` 未放入对应的构建对象目录，或与插桩版的对象路径不一致。 |
| 插桩版启动后自动执行默认测试集训练 | Makefile 的默认 `all` 目标仍为 `profile-opt`，应调整为 `build_all`。 |
| 业务进程未使用优化版解释器 | 检查 `sys.executable`、进程实际加载的 `libpython` 路径以及 `PY_CFLAGS_NODIST`。 |
| 反馈数据计数不一致 | 反馈编译时启用 `-fprofile-correction`。 |

### mimalloc 相关

| 现象 | 原因与处理 |
| --- | --- |
| 启动报 `cannot open shared object file: libmimalloc.so.3.6` | `LD_PRELOAD` 中 mimalloc 路径或版本号不正确，确认 `build/` 下的实际文件名。 |
| 启动报找不到 `liblitehost.so` | `HOST_TOOLKIT` 未设置或目录中不含 `liblitehost.so`。 |
| `/proc/<PID>/maps` 中没有 `libmimalloc` | 环境变量未导出或未被子进程继承，检查启动脚本是否清空环境。 |
| `MIMALLOC_*` 参数未生效 | 确认变量在启动进程前已 `export`，并与 `LD_PRELOAD` 同时设置。 |
| 需要回退默认分配器 | 取消 `LD_PRELOAD` 中的 `libmimalloc`，删除两个 `MIMALLOC_*` 变量后重启服务。 |

### hugetext 相关

| 现象 | 原因与处理 |
| --- | --- |
| 构建脚本最后报 `ModuleNotFoundError: No module named '_hugetext'` | `HUGETEXT_DEPLOY_DIR` 写了前导冒号或相对路径，文件被拷到错误目录；删掉误建目录并用绝对路径重跑。 |
| `import torch` 报 `Failed to load PyTorch C extensions` | `PYTHONPATH` 或 `PYTHONHOME` 污染了 3.11 环境的 `sys.path`；使用精确的 `PYTHONPATH=<runtime>` 或先 `unset PYTHONPATH`。 |
| 脚本报 `expected one _hugetext*.so ... found 2` | `pkg/src` 残留旧架构 `.so` 或 `build/` 缓存；清理后重跑。 |
| `wrong ELF class` 或加载器架构错误 | 误用了其他架构的旧 `.so`，删除后重建。 |
| Python ABI 不匹配 | 扩展名中的 ABI 标签必须与 `SOABI` 一致，用目标 Python 重建。 |
| `status` 不是 `ok`，例如 `mprotect` 或 `mremap` 且 errno 为 1 或 13 | SELinux、seccomp 或 LSM 可能禁止匿名 `PROT_EXEC` 或 `mremap`；检查 `getenforce`、容器 seccomp profile 与内核日志。 |
| `status: ok` 但 `anon_huge_kb` 为 0 或偏小 | 检查 THP `enabled`、`defrag`、内存压力与碎片；运行一段时间后再查。 |
| `status: too small or unaligned` | 该库可执行段不足 2 MiB 对齐区间，属正常提示，可忽略或从 `HUGETEXT_LIBS` 移除。 |
| 服务主进程有报告、worker 没有 | worker 未继承环境变量或由其他 Python 启动；用逐 PID 核验脚本检查。 |
| Worker 里 `hugetext=loaded` 但匿名大页为 0 | 只证明扩展加载；检查 `HUGETEXT_LIBS` 子串是否匹配实际加载的库路径，以及 `HUGETEXT_AFTER` 是否触发了二次 remap。 |

### 主机侧路径优化与 Output Head 相关

| 现象 | 原因与处理 |
| --- | --- |
| 日志显示 `unsupported model runner` | 使用了 `CPUModelRunner` 或 `XPUModelRunner`，四项主机侧优化仅支持 GPU model runner。 |
| `bookkeeping` 报告不可用 | 缺少 `vllm._host_opt_native` 扩展，确认使用源码构建并检查扩展文件。 |
| `positions` 未激活 | `positions` 依赖 `arena`，且要求 context-parallel world size 为 1；查看 `status()["reasons"]` 和 warning 日志。 |
| `arena` 未激活 | speculative decoding、异步 speculative decoding、elastic expert parallelism 或请求数超过 `VLLM_HOST_OPT_ARENA_MAX_REQS` 时保持关闭。 |
| compact greedy 被回退 | 仅支持严格 greedy 和已知内置 LogitsProcessor；带 logprobs、penalty、grammar、自定义 token 修改或未知 processor 时执行原路径。 |

## 修订记录

| 文档版本 | 发布日期 | 修改说明 |
| --- | --- | --- |
| 01 | 2026-12-22 | 第一次正式发布：合并环境准备、补丁应用、vLLM 安装、CoreX 适配、鲲鹏 GPU 亲和性插件、PGO + LTO、mimalloc、hugetext 与卸载指导。 |
