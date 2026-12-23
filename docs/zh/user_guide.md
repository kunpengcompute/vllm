# vLLM Ascend DSA KV 卸载使用指南

本指南以单机 8 张昇腾 950 和 GLM-5.3 为例，介绍如何准备容器、安装主框架和 KVIP 算子补丁、启动服务，并验证解码时是否实际从主机回取 KV。安装前请核对[约束与限制](./feature_introduction.md#约束与限制)和[软件版本配套说明](./release_notes.md#软件版本配套说明)。

[特性介绍](./feature_introduction.md) · [文档导航](./menu_vllm.md) · [修改记录](./release_notes.md#修改记录) · [English](../en/user_guide.md)

## 环境准备

在宿主机上确认 8 张昇腾 950 空闲后，按下文创建开发容器。默认按[联网安装](#联网安装)获取补丁和 vLLM Ascend。KVIP 源码随补丁提供，安装脚本从 [BoostKit KVAF](https://gitcode.com/boostkit/kvaf.git) 下载传输依赖并检出 `6fb3d707`。已有源码时可以[使用本地仓库](#使用本地仓库)。

### 运行镜像和容器

8 卡示例使用 openEuler 24.03 LTS SP4 镜像，标签为 `daily-releases-v0.30.0-a5-openeuler-cann9.2.0_20261016144033-20261020-r14`。本分支只提供补丁和文档。创建容器前，先在宿主机准备以下资源。

1. **运行镜像。** 已有配套镜像时，直接使用本地镜像 ID。需要拉取镜像时，向部署环境的镜像管理员提供上述标签和[镜像仓库摘要](./release_notes.md#软件版本配套说明)，申请完整的镜像地址和拉取权限。将 `IMAGE` 设为含仓库地址和标签的完整引用，执行 `docker pull "$IMAGE"`。如已取得导出的镜像包，将 `IMAGE_TAR` 设为包的绝对路径，执行 `docker image load -i "$IMAGE_TAR"`，将 `IMAGE` 设为导入的镜像名或 ID。创建容器时核对镜像 ID。
2. **模型权重。** 从已获授权的模型库或模型提供方取得 `GLM-5.3 W4A4C8`（MXFP4）完整权重及配套分词器。核对 `config.json` 中的 `model_type=glm_moe_dsa`、`num_hidden_layers=78`、`num_nextn_predict_layers=1`、`n_routed_experts=256` 和[选择专家权重](#选择专家权重)列出的文件。裁剪脚本只保留指定专家，不负责量化。

若无法确认镜像或权重是否匹配，可在 [BoostKit vLLM Issues](https://gitcode.com/boostkit/vllm/issues) 中提供公开的版本号、模型规格及脱敏报错，向维护者确认配套关系。

| 容器内软件 | 验证版本 |
| --- | --- |
| CANN | `9.2.0_20261016144033` |
| Python | `3.12.13` |
| vLLM | `0.30.0+empty` |
| PyTorch | `2.10.0+cpu` |
| torch-npu | `2.10.0.post7` |
| Triton | `3.6.0` |
| triton-ascend | `3.6.0+dev20261013220622` |
| Transformers | `5.14.1` |

同一 CANN 大版本的不同构建可能包含不同的内置算子。上游 rc2 镜像可以提供框架源码和编译依赖，换用其他运行镜像需重新验证。

在宿主机的 Bash 里执行下面的命令。示例使用本地镜像 ID `6aba788b878c`，可用 `IMAGE` 指定本机已有的配套镜像。将 `MODEL_DIR` 设为完整权重所在的宿主机目录。`WORK_ROOT` 使用 Git 仓库外的新目录，容器内对应 `/work`。如需裁剪，为输出权重预留至少 220 GiB，源码、编译产物和采集文件另计。两个目录都使用绝对路径。

**权限和挂载。** 示例在专用开发机上使用 `--privileged` 和主机网络。仅在允许这些权限的受信环境中运行。驱动、UB 配置、Boost 头文件、`ss` 及其三个动态库均从宿主机只读挂载。以下路径对应 openEuler，其他环境需先核对路径和库版本。容器内的 CANN 安装目录需可写。

```bash
IMAGE="${IMAGE:-6aba788b878c}"
MODEL_DIR="${MODEL_DIR:-/models/GLM-5.3}"
WORK_ROOT="${WORK_ROOT:-$PWD/dsa-offload}"
CONTAINER="${CONTAINER:-dsa-ascend-rc2}"

(
  set -e
  docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$IMAGE"
  test -r "$MODEL_DIR/config.json" || { echo "Check MODEL_DIR" >&2; exit 1; }
  mkdir -p "$WORK_ROOT/dsa-work/vllm-ascend" "$WORK_ROOT/tmp"
  devices=()
  for dev in /dev/davinci{0..7} /dev/davinci_manager /dev/hisi_hdc /dev/ummu /dev/uburma /dev/ubcore; do
    test -e "$dev" || { echo "Missing device: $dev" >&2; exit 1; }
    devices+=(--device "$dev")
  done
  mounts=()
  for path in /usr/local/dcmi /usr/local/Ascend/driver /usr/local/bin/npu-smi \
      /usr/local/sbin /etc/ascend_install.info /etc/hccl_rootinfo.json /etc/hixlep \
      /usr/include/boost /usr/sbin/ss; do
    mounts+=(--mount "type=bind,src=$path,dst=$path,readonly")
  done
  for lib in libbpf.so.1 libmnl.so.0 libelf.so.1; do
    src="$(readlink -e "/usr/lib64/$lib")"
    mounts+=(--mount "type=bind,src=$src,dst=/opt/ss-libs/$lib,readonly")
  done
  docker run -d --name "$CONTAINER" --runtime=runc --privileged --network host \
    --shm-size 96g --ulimit memlock=-1:-1 --ulimit core=0:0 \
    --log-driver json-file --log-opt max-size=20m \
    "${devices[@]}" "${mounts[@]}" \
    --mount "type=bind,src=$WORK_ROOT,dst=/work" \
    --mount "type=bind,src=$WORK_ROOT/dsa-work/vllm-ascend,dst=/vllm-workspace/vllm-ascend" \
    --mount "type=bind,src=$MODEL_DIR,dst=/models/GLM-5.3,readonly" \
    -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e VLLM_USE_V2_MODEL_RUNNER=0 -e TMPDIR=/work/tmp \
    -w /work --entrypoint /bin/bash "$IMAGE" -c 'exec sleep infinity'
)
```

同一份框架源码同时挂到 `/work/dsa-work/vllm-ascend` 和镜像原有的 `/vllm-workspace/vllm-ascend`，避免 Python 导入镜像中的旧源码。源权重挂到只读目录 `/models/GLM-5.3`。裁剪脚本在 `/work` 下新建输出目录。

容器启动后，在同一个宿主机终端执行以下命令，进入终端 A。

```bash
docker exec -it "$CONTAINER" /bin/bash
```

### 容器内检查

构建需要 Git、CMake 3.26 及以上、支持 C++17 和 OpenMP 的编译器、Boost 头文件、setuptools 64 及以上、setuptools-scm 8 及以上和 wheel 等依赖。主框架的 `pip install --no-deps` 命令使用当前 Python 环境，需要事先装好依赖。完整清单见 [rc2 构建配置](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0rc2/pyproject.toml)。CPU 服务需要 `numactl` 和 iproute 软件包中的 `ss`。部分镜像还需另装 Boost 开发包和 iproute。按本机安装位置加载 CANN，检查设备及软件环境。

在终端 A 打开 Bash，按实际安装路径加载 CANN 和 ATB。若同时设置了 `ASCEND_HOME_PATH` 和 `ASCEND_CANN_PACKAGE_PATH`，两者必须指向同一份 CANN。默认安装需要 AICPU 的 AArch64 交叉编译器和设备侧 securec。安装器会写入 CANN 的 AICPU 包目录并修改 `conf/ascend_package_load.ini`。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/opt/ss-libs"
export CANN_ROOT="${ASCEND_HOME_PATH:-${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/ascend-toolkit/latest}}"
export ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ASCEND_RT_VISIBLE_DEVICES="$ASCEND_VISIBLE_DEVICES"
head -n 3 "$CANN_ROOT/opp/version.info"
test -r "${BOOST_INCLUDEDIR:-/usr/include}/boost/property_tree/json_parser.hpp" && echo "Boost headers OK"
test -r "$CANN_ROOT/include/acl/acl.h" && test -s "$CANN_ROOT/conf/ascend_package_load.ini" && echo "CANN root OK"
test -x "${KVAF_AICPU_CXX:-$CANN_ROOT/toolkit/toolchain/hcc/bin/aarch64-target-linux-gnu-g++}" && echo "AICPU compiler OK"
python3 --version
python3 -m pip show vllm torch torch-npu triton triton-ascend transformers
python3 -m pip show setuptools setuptools-scm wheel pybind11 numpy numba
for tool in git cmake c++ msopgen numactl ss curl npu-smi; do
  command -v "$tool" || echo "Missing: $tool"
done
cmake --version
npu-smi info
numactl --hardware
grep MemAvailable /proc/meminfo
ls /dev/uburma
ls /sys/class/net
ss -V
ss -ltn
```

确认出现 `Boost headers OK`、`CANN root OK` 和 `AICPU compiler OK`。确认依赖齐全、8 张卡和 UB 设备可见、端口空闲。`ss -V` 应能输出版本，若缺少动态库，请在容器中安装配套的 iproute 及其依赖。启动脚本会执行模型目录中的自定义代码，请仅使用可信来源的权重。

| 组件 | 基线或来源 | 内容 |
| --- | --- | --- |
| [主框架补丁](../../patch/vllm-ascend/) | [vLLM Ascend v0.30.0rc2](https://github.com/vllm-project/vllm-ascend/tree/v0.30.0rc2)，提交 `8fde6d4e` | 依次接入配置与调度、传输和 Prefill、Decode 缓存与预取、Runner 与 SFA、服务与验证脚本 |
| [KVIP 算子补丁](../../patch/KVIP/) | `fa6bf1d10d41fdb9d383bc83b80523c2ed683d83` | 按算子分开，公共代码和安装入口只提供一份 |
| KVAF | `6fb3d707aaa240b2cb0c969e330792ef132a5e10` | 支持主机 DDR 分配和 KV 读写。安装时默认放在 `KVIP/third_party/KVAF/` |

### KVIP 补丁清单

| 补丁 | 内容 |
| --- | --- |
| [0001 公共运行时](../../patch/KVIP/0001-common-runtime.patch) | 公共头文件、Python 入口、构建与安装脚本、共用测试工具和许可证 |
| [0002 LIDU](../../patch/KVIP/0002-lidu.patch) | Top-K 到槽位的映射、缺失项去重和 BatchGet 描述符生成 |
| [0003 UpdateABC](../../patch/KVIP/0003-update-abc.patch) | 更新新 token 与 ABC 槽位之间的双向映射 |
| [0004 PublishPages](../../patch/KVIP/0004-publish-pages.patch) | 发布新增 DDR 页地址及有效标记，清理过期映射 |
| [0005 SlotLRU](../../patch/KVIP/0005-slot-lru.patch) | CPU 端维护热区槽位的替换顺序 |
| [0006 LIFetch URMA](../../patch/KVIP/0006-lifetch-urma.patch) | 分段选取 Top-K、候选预取、结果补齐和索引缓存更新 |
| [0007 LIFetch UBmem](../../patch/KVIP/0007-lifetch-ubmem.patch) | 复用 LIFetch 的索引计算，通过映射的主机内存读取 KV |
| [0008 LIFetchV2](../../patch/KVIP/0008-lifetch-v2.patch) | 分页索引与分轮取数，含 Direct、AIV Gather 和对应测试样本 |

LIFetch 复用 LIDU 的热槽选择逻辑，UBmem 版本也会编译 LIFetch 的部分源码。部署时按编号完整应用这组补丁，再统一构建。

## 安装与启动

在容器的终端 A 中，按网络情况选择下面一种方式准备源码。两种方式最终都进入 `/work/boostkit-vllm`，接着应用主框架补丁和 KVIP 算子补丁。终端 A 保持打开，后续步骤会用到前面设置的变量。

### 联网安装

默认执行这一段。目标分支尚未包含 KVIP 补丁时，命令会取[合并请求 !53](https://gitcode.com/boostkit/vllm/merge_requests/53) 的版本。执行完跳过“使用本地仓库”，直接[应用主框架补丁](#应用主框架补丁)。

```bash
set -e
cd /work
unset DSA_LOCAL_ASCEND KVAF_ROOT
git clone --single-branch --branch vllm-ascend-v0.30.0-DSA-offload \
  https://gitcode.com/boostkit/vllm.git boostkit-vllm
cd boostkit-vllm
if [[ ! -f patch/KVIP/0008-lifetch-v2.patch ]]; then
  git fetch origin refs/merge-requests/53/head
  git switch --detach FETCH_HEAD
fi
```

### 使用本地仓库

**只复用 KVAF。** 其余依赖能联网下载时，按上面的联网方式获取补丁。将检出到 `6fb3d707` 的 KVAF 仓库连同 `.git/` 放到宿主机 `$WORK_ROOT/sources/kvaf`，继续[应用主框架补丁](#应用主框架补丁)。在[构建框架和算子](#构建框架和算子)时设置 `KVAF_ROOT`，安装脚本会直接编译这份源码。

**容器无法联网。** 跳过联网安装，把以下目录放到宿主机 `$WORK_ROOT` 下。vLLM Ascend 和 KVAF 都要保留独立的 `.git/` 目录。确保容器用户能读取两个仓库、运行 Git，并能在 KVAF 目录下编译。单独解压源码包无法校验提交号。

```text
$WORK_ROOT/
├── boostkit-vllm/patch/
│   ├── vllm-ascend/
│   └── KVIP/
└── sources/
    ├── vllm-ascend/
    │   ├── .git/
    │   └── csrc/third_party/
    │       ├── catlass/include/
    │       ├── makeself/
    │       ├── pkg/
    │       └── json/include/nlohmann/
    └── kvaf/
        ├── .git/
        └── third_party/umdk/include/urma_api.h
```

`sources/vllm-ascend` 需包含 rc2 提交 `8fde6d4e`，第三方文件清单见[构建框架和算子](#构建框架和算子)。`sources/kvaf` 需检出 `6fb3d707`，其中 `third_party/umdk` 放完整的 `br_UMDK_24.12.0_LTS` 分支源码。Python 依赖需在镜像中备齐。下面的命令只从本地复制出一份干净的框架源码，直接使用已下载的 KVAF。

```bash
set -e
cd /work
export DSA_LOCAL_ASCEND=/work/sources/vllm-ascend
export KVAF_ROOT=/work/sources/kvaf
export PIP_NO_INDEX=1
test -d "$DSA_LOCAL_ASCEND/.git"
test -d "$KVAF_ROOT/.git"
test "$(git -C "$KVAF_ROOT" rev-parse HEAD)" = 6fb3d707aaa240b2cb0c969e330792ef132a5e10
test -r "$KVAF_ROOT/third_party/umdk/include/urma_api.h"
git clone --no-hardlinks --no-checkout "$DSA_LOCAL_ASCEND" dsa-work/vllm-ascend
git -C dsa-work/vllm-ascend checkout --detach 8fde6d4e335fe300e2b949aab0e31659cce0811d
cd boostkit-vllm
```

### 应用主框架补丁

在终端 A 继续。联网安装把 rc2 检出到空的 `/work/dsa-work/vllm-ascend`。本地安装复用上一步生成的检出。`set -e` 使安装遇错时停止。若此前安装中断，请先检查已有目录，避免在同一份源码上重复打补丁。

```bash
set -e
PATCH_ROOT="$PWD/patch"
test -d "$PATCH_ROOT/vllm-ascend" && test -d "$PATCH_ROOT/KVIP" || {
  echo "Missing patch directories. Check your branch and working directory." >&2
  exit 1
}
if [[ ! -d ../dsa-work/vllm-ascend/.git ]]; then
  mkdir -p ../dsa-work
  git clone --branch v0.30.0rc2 --single-branch \
    https://github.com/vllm-project/vllm-ascend.git ../dsa-work/vllm-ascend
fi
cd ../dsa-work
cd vllm-ascend
test "$(git rev-parse HEAD)" = 8fde6d4e335fe300e2b949aab0e31659cce0811d
test -z "$(git status --porcelain)"
framework=("$PATCH_ROOT"/vllm-ascend/*.patch)
test "${#framework[@]}" -eq 5
git apply --index --check --whitespace=error-all "${framework[@]}"
git apply --index --whitespace=error-all "${framework[@]}"
git diff --cached --check
```

最后一条命令没有报错，表示补丁已应用且通过空白字符检查。若基线提交不符或工作区有改动，先换到干净的 rc2 源码目录。

### 应用 KVIP 算子补丁

在 `vllm-ascend/` 下执行以下命令。第一行切换到上一级工作目录。`KVIP/` 已存在时先核对目录内容，避免覆盖已有工作。

```bash
cd ..
test ! -e KVIP
operators=("$PATCH_ROOT"/KVIP/*.patch)
test "${#operators[@]}" -eq 8
git apply --check --whitespace=error-all "${operators[@]}"
git apply --whitespace=error-all "${operators[@]}"
export KVIP_ROOT="$PWD/KVIP"
test -f "$KVIP_ROOT/scripts/install_kvip.sh"
cd vllm-ascend
```

主框架和 KVIP 现在处于同一级目录。后续命令从 `vllm-ascend/` 执行。若将算子放到其他目录，把 `KVIP_ROOT` 设置成实际绝对路径。

应用完补丁就可以先检查算子的参数约束。这里使用本地 KVIP 源码、Python 3.12、NumPy 和 Numba，不依赖 KVAF、NPU 或模型权重。LIFetch 和 LIFetchV2 应分别通过 14 项和 4 项检查。

```bash
(
  cd "$KVIP_ROOT" || exit 1
  python3 tests/operators/lifetch/test_lifetch.py check --suite contract &&
    python3 tests/operators/lifetch/test_lifetch.py check --operator lifetchv2 --suite contract
)
```

### 构建框架和算子

在 `vllm-ascend/` 下先准备 KVAF。`--source-only` 在目录不存在时下载 KVAF，在目录已存在时校验当前提交。它不会编译算子。`VLLM_USE_V2_MODEL_RUNNER=0` 选择支持卸载的 Model Runner V1。

**仅当单独复用 KVAF 时执行下面三行。** 按实际位置设置 `KVAF_ROOT`。默认联网安装和整套本地安装都跳过这三行。

```bash
export KVAF_ROOT=/work/sources/kvaf
test -d "$KVAF_ROOT/.git"
test "$(git -C "$KVAF_ROOT" rev-parse HEAD)" = 6fb3d707aaa240b2cb0c969e330792ef132a5e10
```

两种方式都执行以下命令，先校验源码版本，再进行编译。

```bash
export PYTHON="$(command -v python3)"
export VLLM_USE_V2_MODEL_RUNNER=0
export KVAF_ROOT="${KVAF_ROOT:-$KVIP_ROOT/third_party/KVAF}"
bash "$KVIP_ROOT/scripts/install_kvip.sh" --kvaf-root "$KVAF_ROOT" --source-only
git -C "$KVAF_ROOT" rev-parse HEAD
test "$(git -C "$KVAF_ROOT" rev-parse HEAD)" = 6fb3d707aaa240b2cb0c969e330792ef132a5e10
```

`git rev-parse HEAD` 的输出应与环境准备表中的 KVAF 提交号完全一致。出现鉴权错误时先确认对源项目的读取权限。若版本不匹配，请准备对应提交的独立检出，避免覆盖已有修改。

完整构建还需要 UMDK 源码。默认检查 `$KVAF_ROOT/third_party/umdk/include/urma_api.h`。若 `umdk/` 目录不存在，KVAF 会从 openEuler 的 UMDK 项目下载 `br_UMDK_24.12.0_LTS` 分支，即使系统已安装 `liburma.so` 也会执行这项检查。已有目录却缺头文件时会报错。受限环境需提前准备 UMDK 源码、Boost 头文件和 Python 依赖。

首次构建框架的自定义算子时，rc2 构建脚本会将框架目录加入当前用户 Git 的 `safe.directory`，并在缺少头文件时下载 `.gitmodules` 指定版本的 catlass。缺少 Boost 时，以 root 运行的 KVIP 安装脚本会尝试用 yum 或 apt-get 安装。KVAF 也可能通过 `pip install --user` 安装 pybind11。请提前备好这些依赖。

**仅本地安装需要预备下表文件。** 从已构建过的同版本可信镜像或构建环境取得文件，按相对路径保存在 `/work/sources/vllm-ascend/csrc/third_party/` 下。若从镜像提取，请在挂载新源码之前完成。

| `csrc/third_party/` 下的路径 | 需要准备的内容 |
| --- | --- |
| `catlass/include/` | rc2 指定提交 `41bf90da655bba3c66d0acd7e00abe33960ecfd6` 的头文件 |
| `makeself/` | 可执行的 `makeself.sh` 和 `makeself-header.sh` |
| `pkg/` | `abseil-cpp-20230802.1.tar.gz`、`protobuf-25.1.tar.gz` |
| `json/include/nlohmann/` | JSON 3.11.3 的完整头文件，包括 `json.hpp`。只放 `pkg/include.zip` 仍会触发联网下载 |

以下命令在应用补丁后复制本地编译依赖。联网安装自动跳过复制。

```bash
if [[ -n "${DSA_LOCAL_ASCEND:-}" ]]; then
  src="$DSA_LOCAL_ASCEND/csrc/third_party"
  dst="$PWD/csrc/third_party"
  mkdir -p "$dst/catlass"
  cp -a "$src/catlass/include" "$dst/catlass/"
  for part in makeself pkg json; do
    mkdir -p "$dst/$part"
    cp -a "$src/$part/." "$dst/$part/"
  done
  test -x "$dst/makeself/makeself.sh"
  test -r "$dst/makeself/makeself-header.sh"
  test -r "$dst/pkg/abseil-cpp-20230802.1.tar.gz"
  test -r "$dst/pkg/protobuf-25.1.tar.gz"
  test -r "$dst/json/include/nlohmann/json.hpp"
fi
```

两种方式都执行以下命令。先安装框架，再编译 KVAF CPU 服务、NPU 扩展和 KVIP 算子。40 和 12 是编译并行度，主机内存不足时可以调小。

```bash
export MAX_JOBS=40 CMAKE_BUILD_PARALLEL_LEVEL=40 OMP_NUM_THREADS=4
export COMPILE_CUSTOM_KERNELS=1
python3 -m pip install --verbose --no-deps --no-build-isolation -e .
bash "$KVIP_ROOT/scripts/install_kvip.sh" --kvaf-root "$KVAF_ROOT" --cann "$CANN_ROOT" --jobs 12
source "$KVIP_ROOT/scripts/env.sh"
test -x "$KVAF_ROOT/build-cpu/runtime/kvaf_cpu_service"
bash "$KVAF_ROOT/build.sh" npu --check-kernel
export FRAMEWORK_ROOT="$PWD"
python3 -P - <<'PY'
import os
from pathlib import Path
import kvaf
import kvip
import vllm_ascend

for module, key, subdir in [(vllm_ascend, "FRAMEWORK_ROOT", "."), (kvip, "KVIP_ROOT", "python"),
                            (kvaf, "KVAF_ROOT", "build-npu/python")]:
    path = Path(module.__file__).resolve()
    expected = (Path(os.environ[key]) / subdir).resolve()
    if not path.is_relative_to(expected):
        raise RuntimeError(f"{path} is outside {expected}")
    print(module.__name__, path)
print("KVIP and KVAF imports OK")
PY
set +e
```

应用补丁后，`setuptools-scm` 可能把本地构建标为 `0.30.0rc3.dev0` 并附加 Git 提交号和日期。核对源码基线时以应用主框架补丁前的 `git rev-parse HEAD` 输出为准，提交号应以 `8fde6d4e` 开头。

`CHECK_OK` 表示 KVAF 的 AICPU 包通过检查。出现 `KVIP and KVAF imports OK` 后，核对 `vllm_ascend`、`kvip` 和 `kvaf` 的实际路径。若 `vllm_ascend` 仍指向镜像旧源码，检查 `PYTHONPATH` 和可编辑安装，确保本次源码优先。保留源码和构建目录。导入检查不能代替后面的 NPU 计算和传输验证。

### 选择专家权重

8 卡示例使用 128 专家权重，目的是在 DP8、EP8 下模拟 DP16、EP16 跑完整模型时每张卡加载的路由专家数。TP 都为 1，每个 MoE 层按 EP 均分路由专家。

| 配置 | 每层路由专家总数 | 每层每卡路由专家数 | `experts_to_keep` |
| --- | --- | --- | --- |
| 单机 8 卡，DP8、EP8（已验证） | 128 | 128 ÷ 8 = 16 | `128` |
| 两机各 8 卡，DP16、EP16（全量配置参考） | 256 | 256 ÷ 16 = 16 | `0` |

两种配置只对齐每卡加载的路由专家数。裁剪会改变路由结果，8 卡测试无法代表全量模型的精度、跨机通信开销或吞吐。

在终端 A 的 `/work/dsa-work/vllm-ascend` 下执行以下命令。`/models/GLM-5.3` 需包含完整的 `GLM-5.3 W4A4C8`（MXFP4）权重、`config.json`、`quant_model_description.json`、`quant_model_weights.safetensors.index.json` 和分词器。符号链接的目标须在容器内可读。

**在下面第一行选择权重。** `experts_to_keep` 只在这段 Bash 命令中使用。默认 `128` 保留专家 0～127，`0` 跳过裁剪，直接加载原始 256 专家权重。启动脚本读取 `DSA_MODEL_PATH`。请勿把模型 `config.json` 中的 `n_routed_experts` 改成 0。

```bash
experts_to_keep=128
case "$experts_to_keep" in
  128)
    export DSA_MODEL_PATH=/work/GLM-5.3-128
    if [[ ! -e "$DSA_MODEL_PATH" ]]; then
      python3 scripts/prepare_glm53_128.py --source /models/GLM-5.3 --output "$DSA_MODEL_PATH" || exit 1
    fi
    python3 scripts/prepare_glm53_128.py --source "$DSA_MODEL_PATH" --check-only || exit 1
    ;;
  0)
    export DSA_MODEL_PATH=/models/GLM-5.3
    python3 - "$DSA_MODEL_PATH" <<'PY' || exit 1
import json
import sys
from pathlib import Path

config = json.loads((Path(sys.argv[1]) / "config.json").read_text())
if config.get("n_routed_experts") != 256:
    sys.exit("Expected the original 256-expert checkpoint")
print("256 routed experts per MoE layer")
PY
    ;;
  *) echo "Set experts_to_keep to 128 or 0" >&2; exit 1 ;;
esac
```

8 卡首次裁剪前不要预建输出目录。裁剪脚本同步处理 78 个主模型层中的 MoE 层和 1 个 MTP 层，更新路由权重、偏置、量化描述和权重索引。已有同规格裁剪权重时，将 `128)` 分支中的 `DSA_MODEL_PATH` 指向现有目录，命令会直接校验。确认输出包含 `128 experts including MTP`。参考权重有 60163 个张量，数据区为 223412406272 字节。校验通过后，[启动 KVAF CPU 服务](#启动-kvaf-cpu-服务)。

**全量 EP16 的改动。** 以下按两机各 8 卡、主节点提供 HTTP 服务的方式配置。两台机器分别准备相同的环境和原始权重，在上面的命令里都选 `experts_to_keep=0`。确认输出包含 `256 routed experts per MoE layer`。再按下表调整两端的 `scripts/start_vllm_server.sh` 和启动 CPU 服务前使用的环境变量。

| 修改位置 | 主节点（全局 DP 编号 0～7） | 第二个节点（全局 DP 编号 8～15） |
| --- | --- | --- |
| 脚本顶部的全局 DP | 将 `data_parallel_size=8` 改为 `data_parallel_size=16` | 同主节点 |
| 每台机器的本地设置 | 保留 `data_parallel_size_local=8`、`tensor_parallel_size=1` 和本机卡号 `0,1,2,3,4,5,6,7` | 同主节点 |
| 设置本机地址后 | 执行 `export DSA_DP_ADDRESS="$DSA_LOCAL_IP"` | 将 `DSA_DP_ADDRESS` 导出为主节点的可达 IP。`DSA_LOCAL_IP` 和 `VLLM_HOST_IP` 仍填本机地址 |
| 脚本末尾的 `exec vllm serve` | 保持原命令，不指定起始编号 | 在 `exec vllm serve "$model_path"` 同一行的续行符前加上 `--headless --data-parallel-start-rank 8` |

两端保留 `--enable-expert-parallel`。第二个节点的参数要写在脚本内的 `vllm serve` 命令中。在 TP=1、DP=16 下，EP 为 16。两机使用相同的 DP RPC 端口（默认 `13389`），先确认节点间网络互通。在两台机器上分别[启动 KVAF CPU 服务](#启动-kvaf-cpu-服务)，每机 8 个进程，端口均为 `28880～28887`。每机 KV 预算仍为 896 GiB。两端都就绪后，先在主节点[启动模型服务](#启动融合拆层和-mtp3)，随即在第二个节点启动，无需等待主节点的 HTTP 服务就绪。

以下[验证特性](#验证特性)命令按单机 8 卡编写。全量两机配置需从主节点发起 16 路请求，并在两机分别核对本地 8 个进程的回取记录。该配置尚未完成两机实测。并行参数见 [vLLM 多机专家并行部署](https://docs.vllm.ai/en/v0.30.0/serving/expert_parallel_deployment/)。

### 启动 KVAF CPU 服务

在终端 A 把 `eth0` 换成分布式通信使用的实际网卡。以下命令从该网卡读取 IPv4 地址。多地址网卡需要核对所选地址。HTTP 和本地 KVAF CPU 服务仍监听回环地址。对照 `scripts/start_cpu_services.sh` 的 `ub_devices` 检查 UB 设备顺序。需要调整时将 `KVAF_UB_DEVICES` 设为按端口递增排列的 8 个设备名，用英文逗号分隔。

`DSA_PORT` 是模型服务的 HTTP 端口，默认值为 `8080`。`DSA_MODEL` 是客户端请求使用的模型名，默认值为 `glm`。权重目录由 `DSA_MODEL_PATH` 指定。若修改端口或模型名，请在终端 B 同步更新 `DSA_BASE_URL` 和 `DSA_MODEL`。

```bash
ls /sys/class/net
export DSA_NIC_NAME=eth0
DSA_LOCAL_IP="$(python3 - <<'PY'
import fcntl, os, socket, struct
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
    req = struct.pack("256s", os.environ["DSA_NIC_NAME"].encode())
    print(socket.inet_ntoa(fcntl.ioctl(sock, 0x8915, req)[20:24]))
PY
)"
export DSA_LOCAL_IP
test -n "$DSA_LOCAL_IP" || exit 1
export VLLM_HOST_IP="${DSA_LOCAL_IP:?Check DSA_NIC_NAME}"
export DSA_PORT=8080 DSA_MODEL=glm
printf '%s %s\n' "$DSA_NIC_NAME" "$DSA_LOCAL_IP"
bash scripts/start_vllm_server.sh --print-kvaf-cpu-plan
```

计划应有 8 行，端口从 28880 到 28887。第一行为 `28880 112 true aiv_direct li_fetch 28`，依次为端口、工作进程 DDR 预算（GiB）、拆层预取开关、传输后端、取数路径和最大并发序列数。确认 8 个工作进程的 896 GiB DDR 预算之外还有系统和工作区所需内存。

```bash
CPU_LOG_DIR="$(mktemp -d)/kvaf"
printf 'CPU_LOG_DIR=%s\n' "$CPU_LOG_DIR"
bash scripts/start_cpu_services.sh base "$CPU_LOG_DIR"
cat "$CPU_LOG_DIR/routes.tsv"
```

示例使用普通页。`base` 仅对本次 CPU 服务进程禁用透明大页，并向 KVAF 传入 `--memory-page-mode default`。看到 `CPU services ready` 后，检查 `routes.tsv` 的 8 条记录。`PAGE_MODE` 应全部为 `default`，设备、端口、UB 设备和 NUMA 节点的对应关系应符合本机拓扑。记下 `CPU_LOG_DIR` 的绝对路径，停止服务时使用。

### 启动融合拆层和 MTP3

默认配置已经包含以下参数。首次启动直接使用 `scripts/start_vllm_server.sh`，无需另建脚本。

| 配置项 | 8 卡示例 |
| --- | --- |
| 模型与并行 | `glm`，TP=1、DP=8、EP=8，Model Runner V1 |
| 融合取数 | `kvaf_decode_backend=li_fetch`，首层使用 `aiv_direct` |
| 拆层预取 | `kvaf_decode_prefetch_next_layer=true`。四层组共享索引，各层独立取 KV。首层处理当前层时，后续层用 AICPU Gather 逐层预取 |
| MTP3 与图模式 | `deepseek_mtp` 每次预测 3 个 token，草稿模型 `enforce_eager=true`，主模型 `FULL_DECODE_ONLY` |
| KV 与热区 | 主模型和 Indexer 的 KV 类型均为 FP8。热区 11264 个 token，固定槽位参数均为 0，写回间隔 32 步，重叠 8 步 |
| 调度与容量 | `max_num_seqs=28`，`max_model_len=131072`，`max_num_batched_tokens=4096`，`gpu_memory_utilization=0.93` |

在终端 A 执行。每次启动创建独立的指标目录，避免上一次服务的累计值影响判断。

```bash
set -o pipefail
export VLLM_USE_V2_MODEL_RUNNER=0 KVAF_EXECUTION_TIMEOUT_SECONDS=900
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PROMETHEUS_MULTIPROC_DIR="$(mktemp -d /dev/shm/dsa-metrics.XXXXXX)"
bash scripts/start_vllm_server.sh 2>&1 | tee li_fetch.log
```

终端 A 会持续输出服务日志。`KVAF connected` 表示 KVAF 已连接。`KVAF +1 decode prefetch enabled` 后的 `logical Get group=1 HBM group=4 index share=4` 表示 4 层共享索引、逐层回取 KV。保留终端 A，立即按下一步打开终端 B。终端 B 会在模型加载和图捕获期间轮询 `/health`，收到 HTTP 200 后再发送验证请求。

## 验证特性

### 检查模型响应

终端 A 保持运行。在宿主机新开一个终端，执行下面的命令进入同一容器，作为终端 B。如果改过容器名，请将 `dsa-ascend-rc2` 换成实际名称。

```bash
docker exec -it -w /work/dsa-work/vllm-ascend dsa-ascend-rc2 /bin/bash
```

在终端 B 运行以下命令。每次检查最多等待 3 秒，未就绪时隔 5 秒重试，最多检查 180 次。超时后命令会打印 `li_fetch.log` 的最后 40 行并退出终端 B。先核对端口，再查看终端 A 的模型加载和图捕获进度。若出现 KVAF 连接错误，按[常见问题](#常见问题)检查 CPU 服务和内存。服务仍在加载时，重新进入终端 B 执行检查即可，不要重复启动服务。

请用合成或脱敏输入。测试脚本会在 `scripts/result/` 下保存请求和响应，采集目录也可能包含本机路径。对外反馈问题前请先检查日志与结果文件。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/opt/ss-libs"
export KVIP_ROOT="$(cd ../KVIP && pwd)"
source "$KVIP_ROOT/scripts/env.sh"
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
export DSA_BASE_URL=http://127.0.0.1:8080 DSA_MODEL=glm
ready=0
for attempt in {1..180}; do
  if [[ "$(curl --noproxy '*' -s --max-time 3 -o /dev/null -w '%{http_code}' "$DSA_BASE_URL/health")" == 200 ]]; then
    ready=1
    break
  fi
  sleep 5
done
if [[ "$ready" != 1 ]]; then
  tail -n 40 li_fetch.log
  echo "Service not ready. Check li_fetch.log." >&2
  exit 1
fi
curl --noproxy '*' -fsS "$DSA_BASE_URL/v1/models"
grep -F -m 1 'KVAF +1 decode prefetch enabled: logical Get group=1 HBM group=4 index share=4' li_fetch.log
bash scripts/test_model_curl.sh short --data-parallel-size 8
```

模型列表应包含 `DSA_MODEL` 指定的名称（默认为 `glm`），日志应显示拆层预取已启用。短请求每个 DP 发送 1 条，末行应包含 `short HTTP/text PASS 8/8`。下一步检查长上下文中的回取量。

### 检查 Decode 回取

保留启动脚本的 `profiler_enabled=true` 和 `FULL_DECODE_ONLY`。回取统计依赖 Decode 图回放。使用即时执行模式或没有捕获到有效帧时，无法据此判断是否命中缓存。

以下命令只读取本轮新增日志和统计文件。验证期间保持模型服务运行，避免其他客户端请求、采集或日志轮转。

脚本先跑一轮基线，再跑一轮采集。每轮每个 DP 发一条 65536 token 的请求，超过 11264 个 token 的热区容量。采集轮中，每条请求至少输出 8 个 token 后开始采集，采集启动后再各观察至少 128 个输出 token。开启 MTP 时，一个 Decode 步可以生成多个 token。

```bash
(
  set -e
  backend=li_fetch
  log="$backend.log"
  offset=$(wc -c < "$log")
  mkdir -p scripts/result
  run=$(mktemp -d scripts/result/verify.XXXXXX)
  touch "$run/started"
  python3 scripts/benchmark.py --base-url "$DSA_BASE_URL" --model "$DSA_MODEL" --no-varlen --no-prefix-warmup \
    --input-tokens 65536 --output-tokens 512 --levels 1 \
    --tensor-parallel-size 1 --data-parallel-size 8 --result-dir "$run" \
    --profile-decode --profile-decode-batch 1 --profile-decode-tokens 128
  python3 - "$backend" "$log" "$offset" "$run" <<'PY'
import json
import sys
from pathlib import Path

backend, log, offset, run = sys.argv[1:]
report, = Path(run).glob("*/result.json")
result = json.loads(report.read_text())
profiles = result.get("profiles", [])
if result["status"] != "ok" or not profiles or profiles[0]["profile"]["status"] != "ok":
    sys.exit(f"Check profiling results in {report}")

with Path(log).open("rb") as stream:
    stream.seek(int(offset))
    lines = stream.read().decode(errors="replace").splitlines()
workers = set()
for line in lines:
    if "KVAF traffic saved " not in line:
        continue
    path = line.split("KVAF traffic saved ", 1)[1].split(" (steps=", 1)[0]
    if Path(path).stat().st_mtime_ns < (Path(run) / "started").stat().st_mtime_ns:
        continue
    data = json.loads(Path(path).read_text())
    if data["backend"] != backend:
        sys.exit(f"Unexpected backend in {path}")
    frames = data["frames"]
    count = sum(sum(frame["tokens"]) for frame in frames)
    print(backend, "pid", data["pid"], "steps", len(frames), "tokens", count)
    if frames and count > 0:
        workers.add(data["pid"])
if len(workers) != 8:
    sys.exit(f"Positive fetch counts from {len(workers)}/8 workers. Check {log} and {report}")
PY
)
```

命令核对 `result.json` 中的任务和采集状态，确认 8 个进程都使用 `li_fetch`，并在本次采集窗口中取回过 KV。

- `steps` 是采集到的 Decode 步数。缺少记录或步数为 0 时，先检查采集开关、图模式和服务日志。
- `tokens` 按索引组累计。大于 0 表示该进程在采集窗口内发生过回取，不能直接换算成逐层传输量。若所有进程都有有效帧但计数均为 0，核对驻留阈值和 Top-K 命中情况，再换一组更长或内容分布不同的输入。
- 调整采集参数时，`--profile-decode-batch` 须包含在 `--levels` 中，`--output-tokens` 须大于预热与采集长度之和。

抽查写回内容时，将 `kvaf_verify_put` 设为 `true`，重启模型服务后重新执行长输入测试。日志中 `KVAF BatchPut verified` 和 `DDR matches HBM` 表示抽检块一致。此模式会让 Decode 写回同步执行，正式测性能前关闭。

### 检查 MTP3 和长文本回读

在终端 B 读取本次服务的累计指标。对每个引擎，草稿轮数应大于 0，草稿 token 数应为轮数的 3 倍。接受量取决于输入和模型输出，示例还检查每个引擎至少接受了一个草稿 token。

```bash
(
  set -e
  stats="$(mktemp)"
  curl --noproxy '*' -fsS "$DSA_BASE_URL/metrics" -o "$stats"
  python3 - "$stats" "$DSA_MODEL" <<'PY'
import re
import sys
from pathlib import Path

counts = {}
for line in Path(sys.argv[1]).read_text().splitlines():
    m = re.match(r'vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total\{([^}]+)\}\s+(\S+)', line)
    if m:
        labels = dict(re.findall(r'(\w+)="([^"]*)"', m[2]))
        if labels.get("model_name") == sys.argv[2]:
            counts[labels["engine"], m[1]] = int(float(m[3]))
for engine in map(str, range(8)):
    rounds, proposed, accepted = [counts.get((engine, key), 0)
                                 for key in ("drafts", "draft_tokens", "accepted_tokens")]
    print("engine", engine, "drafts", rounds, "draft tokens", proposed, "accepted", accepted)
    if rounds <= 0 or proposed != 3 * rounds or not 0 < accepted <= proposed:
        sys.exit(f"Check MTP3 metrics for engine {engine}")
PY
  rm -f -- "$stats"
  bash scripts/test_model_curl.sh long --check-code
)
```

末行应包含 `long code PASS 1/1`，表示模型读回了输入中的验证码。这个测试只检查指定文本的回读。判断是否实际回取 KV，使用上一步的 `steps` 和 `tokens`。

### 停止服务

在终端 A 按 Ctrl+C 停止模型服务。确认不再使用这组 CPU 服务后，在原终端、原目录执行以下命令。如果换过终端，先恢复本次的 `KVIP_ROOT`、`KVAF_ROOT` 和 `CPU_LOG_DIR`。

```bash
bash scripts/start_cpu_services.sh stop "${CPU_LOG_DIR:?Set the log directory for this run}"
```

### 按需撤回补丁

> **注意** 本步骤只撤回源码补丁。已安装的依赖、构建产物、Python 可编辑安装、CANN 中的 AICPU 包和 Git 配置都会保留。撤回后，可编辑安装可能仍指向已改变的源码。若要从原始环境重新验证，保留日志和权重，使用原镜像创建新容器，另选空的 `WORK_ROOT`。原工作目录在宿主机上，删除容器不会清理该目录。

先停止服务，备份需要保留的本地改动，确认应用补丁后没有再修改相应源码，主框架改动仍在暂存区。以下两组命令均从 `/work/dsa-work/vllm-ascend` 执行，使用安装时的补丁。路径有变化时，按实际位置调整。检查失败时先核对源码和补丁版本。

撤回主框架补丁。

```bash
framework=("$PWD"/../../boostkit-vllm/patch/vllm-ascend/*.patch)
git apply --reverse --check --index "${framework[@]}" &&
  git apply --reverse --index "${framework[@]}"
```

撤回 KVIP 算子补丁。

```bash
operators=("$PWD"/../../boostkit-vllm/patch/KVIP/*.patch)
(cd .. && git apply --reverse --check "${operators[@]}" &&
  git apply --reverse "${operators[@]}")
```

## 配置参数

以下默认值取自 `scripts/start_vllm_server.sh`。修改脚本顶部变量后重启模型服务。直接使用 `vllm serve` 时，框架在 `additional_config.kvaf_config` 中读取同名字段，去掉脚本变量的 `kvaf_` 前缀。省略整个配置时卸载关闭，启用时必须提供 `build_dir`，指向 KVAF 实际的 `build-npu` 目录。保持 `--kv-transfer-config` 未设置，便于框架自动配置 `KVAFConnector`。

| 参数名 | 类型 | 脚本默认值 | 是否必填 | 取值范围 | 说明 |
| --- | --- | --- | --- | --- | --- |
| `kvaf_enabled` | 布尔 | `true` | 否 | `true`、`false` | 总开关。关闭后走原生缓存路径，可作为输出对照 |
| `kvaf_build_dir` | 路径 | 从环境脚本读取 | 启用时必填 | KVAF 的 NPU 构建目录 | 启动脚本从 BatchGet 内核文件路径推导此目录，通常为 `$KVAF_ROOT/build-npu` |
| `kvaf_cpu_address` | 字符串 | `127.0.0.1:28999` | 否 | 主机地址和端口，端口为 1～65535 | 未命中按卡路由时使用的地址 |
| `kvaf_cpu_addresses` | JSON 对象 | 物理卡 0～7 对应端口 28880～28887 | 否 | 物理 NPU ID 字符串到服务地址的映射 | 按卡配置优先。使用单个服务时设为 `{}` 并指定默认地址 |
| `kvaf_ddr_size_gb` | 数值 | 112 | 否 | 大于 0，单位 GiB | 单个 worker 在全部层上的 DDR 总预算 |
| `kvaf_resident_threshold` | 整数 | 0 | 否 | 非负，单位 token | 大于 0 时启用共享页池。设为 0 时也要把 `kvaf_logical_history_to_target_ratio` 设为 0 |
| `kvaf_logical_history_to_target_ratio` | 整数 | 0 | 否 | 非负 | 控制逻辑历史长度与主模型 HBM 槽位的预算比例。正值要求自动估算 HBM 容量 |
| `kvaf_hot_tokens` | 整数或数组 | 11264 | 否 | 各值至少 8192，且为 128 的倍数 | 每个请求、每层的历史热槽数，不含 ABC。固定槽位用整数，共享页池还可按索引组设置数组 |
| `kvaf_decode_backend` | 字符串 | `li_fetch` | 否 | `batch_get`、`li_fetch` | 分步取数或 LIFetchV2 融合取数 |
| `kvaf_transport_backend` | 字符串 | `aiv_direct` | 否 | `auto` 或下方对应路径支持的后端 | 自动选择或固定主层回取方式 |
| `kvaf_autotune_backends` | 字符串 | 空 | 否 | 以逗号分隔的后端名称，不能重复 | 仅在 `auto` 下生效。留空时测试当前路径全部候选，脚本会转换为列表 |
| `kvaf_decode_prefetch_next_layer` | 布尔 | `true` | 否 | `true`、`false` | 对满足条件的四层组共享索引并预取后续层 KV |
| `kvaf_put_interval_steps` | 整数 | 32 | 否 | 正整数，单位轮 | 检查并提交完整页写回的间隔 |
| `kvaf_put_overlap_steps` | 整数 | 8 | 否 | 正整数，单位轮 | 为后台写回预留 ABC 空间 |
| `kvaf_verify_put` | 布尔 | `false` | 否 | `true`、`false` | 在 Prefill 和 Decode 阶段分别抽查写回结果 |

**KVAF 构建目录。** 启用卸载时，启动脚本加载 `$KVIP_ROOT/scripts/env.sh`，自动设置 `KVAF_BATCH_GET_KERNEL`。该变量保存 BatchGet 内核文件的绝对路径，通常是 `$KVAF_ROOT/build-npu/bin/kvaf_execute_batch_get_kernels.o`。启动脚本取其上两级目录作为 `kvaf_build_dir`。无需手动设置，重新加载环境脚本会覆盖原值。

示例脚本只管理本机 28880～28887 端口。单地址部署时，需同时设置 `KVAF_CPU_ADDRESSES='{}'` 和 `KVAF_CPU_ADDRESS`，后者指向已启动的服务，例如 `127.0.0.1:28880`。默认回退端口 28999 不在脚本管理范围内。

热区最大值与 ABC 容量之和不能超过 133632 个 token，也不能超过当前映射表容量。ABC 容量按 `384 + 每轮最多查询数 × (写回间隔 + 重叠轮数)` 计算，再向上对齐到 128 的倍数。示例开启 3 个推测 token，每轮最多 4 个查询，`384 + 4 × (32 + 8) = 544`，对齐后需要 640 个槽位。

**按索引组设置热区（可选）。** 首次部署保留 `kvaf_hot_tokens=11264`。如需为各组分配不同容量，可在 `scripts/start_vllm_server.sh` 顶部修改以下 3 项，启用共享页池。示例权重的主模型共 78 层，层号从 0 开始。第 0、1 层各占 1 组，第 2～77 层每 4 层共用 1 组，因此数组有 `2 + 76 ÷ 4 = 21` 项。MTP 层不计入。数组顺序与索引组一致，HBM 分组须与索引分组一致。

```text
kvaf_resident_threshold=32768
kvaf_logical_history_to_target_ratio=0
kvaf_hot_tokens='[11264,11264,8192,11264,11264,8192,8192,16384,11264,11264,11264,11264,11264,8192,11264,11264,11264,16384,11264,8192,16384]'
```

两条取数路径都支持 `aiv_direct` 和 `aiv_gather`。`batch_get` 还支持 `ubmem_direct`、`aicpu_gather`、`aicpu_scatter`、`aiv_scatter` 和 `aiv_gather_scatter`。切换到 `li_fetch` 时，应同时检查自动调优候选列表。

**从旧启动脚本迁移。** 直接传入 `kvaf_config` 时，旧字段 `batch_get_backend` 只控制分步取数。要让 `li_fetch` 自动选择后端，请改用 `transport_backend=auto`，并省略候选列表或只保留 `aiv_direct` 和 `aiv_gather`。两个后端字段不能同时设置。启用卸载后，省略 `resident_threshold` 和 `logical_history_to_target_ratio` 会采用 32768 和 5。要沿用固定槽位，请将两项都设为 0。

开启 `decode_prefetch_next_layer` 后，框架将 `physical_group_size` 设为 1、`hbm_group_size` 和 `decode_index_share_group_size` 设为 4，并启用 `decode_prefetch_second_layer` 和 `dual_runtime`。手工传入的配置不能与这些值冲突。

## 调优建议

**先在本机测一轮。** 使用上面[检查 Decode 回取](#检查-decode-回取)的命令，保留 `li_fetch`、拆层预取和 MTP3。每个 DP 并发 1 条请求，8 个 DP 共 8 条，每条输入 65536 个 token，输出长度设为 512。记录未开启采集那一轮的平均首 token 时延、平均端到端时延、`overlap TPOT` 和 `global TPS`。采集轮只用来核对回取，避免采集开销影响对比。

`global TPS` 统计所有请求都已返回首个 token、还没有请求结束的公共时间段内，每秒收到的输出 token 总数。该时间段内，`overlap TPOT`（毫秒）等于 `1000 × 总并发数 ÷ global TPS`。请求没有公共时间段时，增加输出长度，并用相同参数重测两组。

**对比分步取数。** 先停止模型服务，再停止 CPU 服务。把 `scripts/start_vllm_server.sh` 顶部的 `kvaf_decode_backend` 从 `li_fetch` 改为 `batch_get`，保留 `kvaf_transport_backend=aiv_direct`。把启动和验证命令中的 `li_fetch.log` 替换为 `batch_get.log`，回取检查中的 `backend=li_fetch` 改为 `backend=batch_get`。再依次启动 CPU 服务和模型服务，执行同一组验证命令。保持权重、输入、预取设置和并行度一致。

| 目标 | 建议配置 | 观察指标 |
| --- | --- | --- |
| HBM 紧张，增加并发 | 保持 `li_fetch`，将 `kvaf_hot_tokens` 从 11264 降到 8192 | 比较可用并发、每步回取量和吞吐。若回取明显增加且吞吐下降，恢复上一次设置 |
| 降低解码时延 | 固定 `kvaf_hot_tokens=11264` 和 `aiv_direct`，对比 `li_fetch` 和 `batch_get` | 先核对输出和回取量，再比较每个输出 token 的耗时 |

## 常见问题

通用安装、启动和运行问题见 [vLLM Ascend 常见问题](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0rc2/docs/source/faqs.md)。

### KVAF 初始化报 `execution exchange incomplete`

`CPU services ready` 表示端口已监听。模型服务启动后，KVAF 才会申请和注册 DDR。先核对 `routes.tsv` 中的端口和 NUMA 节点，再查看对应端口的日志和 `summary.log`。检查内存余量、`DDR_ALLOCATED` 记录和 DP0、TP0 是否输出 `KVAF connected`。

该错误表示一次请求或响应没有完整传输。示例脚本默认设置 `KVAF_EXECUTION_TIMEOUT_SECONDS=900`，已有同名环境变量时以环境变量为准。若 CPU 服务已退出或端口不通，先检查服务日志和路由。若 DDR 分配尚未完成，请核对每个 NUMA 节点的可用内存，按需降低 `kvaf_ddr_size_gb`，再依次重启 CPU 和模型服务。

### 服务已连接，回取计数一直为零

先看 `steps`。没有有效帧时，检查图模式与采集窗口。帧数大于 0 而 `tokens` 为 0 时，检查 Top-K 是否全部命中。若自行启用了驻留阈值，还要核对请求长度。再用[验证特性](#验证特性)中的 65536 token 输入复测。

```bash
grep -E 'KVAF traffic saved|KVAF connected' li_fetch.log
```

### KVAF 版本或加载路径不一致

在 `vllm-ascend/` 下执行以下命令。第一条输出应与环境准备中的 KVAF 提交一致，第二条应指向同一份 KVAF 的 `build-npu/python`。

```bash
git -C "${KVAF_ROOT:-$KVIP_ROOT/third_party/KVAF}" rev-parse HEAD
python3 -c 'import kvaf; print(kvaf.__file__)'
```

如果路径不一致，按构建步骤用同一份源码重新构建并加载 `scripts/env.sh`，然后先重启 CPU 服务，再启动模型服务。
