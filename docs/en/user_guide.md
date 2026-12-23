# DSA KV offload user guide for vLLM Ascend

This guide uses GLM-5.3 on a single host with eight Ascend 950 devices. It covers container setup, installation of the framework and KVIP operator patches, service startup and verification of KV fetches from host memory during decoding. Before installing, check the [requirements and limitations](./feature_introduction.md#requirements-and-limitations) and [software versions](./release_notes.md#software-versions).

[Feature introduction](./feature_introduction.md) · [Documentation index](./menu_vllm.md) · [Change history](./release_notes.md#change-history) · [简体中文](../zh/user_guide.md)

## Environment setup

Use a development host with eight available Ascend 950 devices. The [online installation](#online-installation) downloads the patches and vLLM Ascend. The patches provide the KVIP source. The installer fetches [BoostKit KVAF](https://gitcode.com/boostkit/kvaf.git) and checks out `6fb3d707`. To reuse downloaded sources, see [Use local repositories](#use-local-repositories).

### Runtime image and container

The eight-device example uses an openEuler 24.03 LTS SP4 image tagged `daily-releases-v0.30.0-a5-openeuler-cann9.2.0_20261016144033-20261020-r14`. This branch provides patches and documentation. Prepare both resources on the host before creating the container.

1. **Runtime image.** If you have the matching image, use its local ID. To pull a copy, give your registry administrator the tag above and the [registry digest](./release_notes.md#software-versions) to request the full image reference and pull access. Set `IMAGE` to the complete reference including the registry and tag, then run `docker pull "$IMAGE"`. If you have an exported image archive, set `IMAGE_TAR` to its absolute path, run `docker image load -i "$IMAGE_TAR"` and set `IMAGE` to the imported name or ID. Verify the image ID when creating the container.
2. **Model checkpoint.** Obtain the full `GLM-5.3 W4A4C8` (MXFP4) checkpoint and matching tokenizer from your authorized model catalog or model provider. Check `config.json` for `model_type=glm_moe_dsa`, `num_hidden_layers=78`, `num_nextn_predict_layers=1` and `n_routed_experts=256`. Verify that the files listed in [Select the expert checkpoint](#select-the-expert-checkpoint) are present. The reduction script selects experts and does not quantize weights.

For compatibility questions, share public version identifiers, the model configuration and sanitized error messages with maintainers in [BoostKit vLLM Issues](https://gitcode.com/boostkit/vllm/issues).

| Software in the container | Tested version |
| --- | --- |
| CANN | `9.2.0_20261016144033` |
| Python | `3.12.13` |
| vLLM | `0.30.0+empty` |
| PyTorch | `2.10.0+cpu` |
| torch-npu | `2.10.0.post7` |
| Triton | `3.6.0` |
| triton-ascend | `3.6.0+dev20261013220622` |
| Transformers | `5.14.1` |

Different builds of the same CANN release can contain different operators. The upstream rc2 image can supply framework sources and build dependencies. Repeat the verification if you change runtime images.

Run the following commands in Bash on the host. The example uses local image ID `6aba788b878c`. Set `IMAGE` to your matching local image if needed. Set `MODEL_DIR` to the host directory containing the full checkpoint. Use a new `WORK_ROOT` outside any Git checkout. The container sees it as `/work`. If reducing the checkpoint, allow at least 220 GiB for the output, plus space for sources, builds and traces. Use absolute paths for both directories.

**Permissions and mounts.** The example uses `--privileged` and host networking on a dedicated development host. Run it only in a trusted environment where both are permitted. The driver, UB configuration, Boost headers, `ss` and its three shared libraries use read-only host mounts. Check the paths and library versions if your host differs from the openEuler example. CANN inside the container must be writable.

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

The same source tree appears at `/work/dsa-work/vllm-ascend` and at the original editable install path `/vllm-workspace/vllm-ascend` so Python imports the patched version. The source checkpoint is read-only at `/models/GLM-5.3`. The preparation script creates its output directory under `/work`.

After startup, run the following command in the same host shell to open terminal A.

```bash
docker exec -it "$CONTAINER" /bin/bash
```

### Checks inside the container

The build requires Git, CMake 3.26 or later, a compiler that supports C++17 and OpenMP, Boost headers, setuptools 64 or later, setuptools-scm 8 or later and wheel. Install the framework dependencies in your current Python environment before running `pip install --no-deps`. See the [rc2 build configuration](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0rc2/pyproject.toml) for the full list. The CPU services require `numactl` and `ss` from iproute. Some images need the Boost development headers and iproute installed separately. Load CANN from its local installation path and check the devices and software.

In terminal A, open Bash and load CANN and ATB from their installed paths. If both `ASCEND_HOME_PATH` and `ASCEND_CANN_PACKAGE_PATH` are set, point them to the same CANN installation. The default build needs the AArch64 cross-compiler for AICPU and device-side securec. The installer writes to the CANN AICPU package directory and updates `conf/ascend_package_load.ini`.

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

Check for `Boost headers OK`, `CANN root OK` and `AICPU compiler OK`. Confirm that all eight devices and the UB devices are visible and that the required ports are free. If `ss -V` reports a missing shared library, install iproute and its dependencies in the container. The launcher executes custom model code. Use only trusted checkpoints.

| Component | Baseline or source | Details |
| --- | --- | --- |
| [Framework patches](../../patch/vllm-ascend/) | [vLLM Ascend v0.30.0rc2](https://github.com/vllm-project/vllm-ascend/tree/v0.30.0rc2), commit `8fde6d4e` | The patches cover configuration and scheduling, transfers and prefill, decode caching and prefetch, runner and SFA integration, then service and validation scripts |
| [KVIP operator patches](../../patch/KVIP/) | `fa6bf1d10d41fdb9d383bc83b80523c2ed683d83` | The patches separate individual operators and share common code and a single installer |
| KVAF | `6fb3d707aaa240b2cb0c969e330792ef132a5e10` | Allocates host DDR and reads and writes KV data. The default installation path is `KVIP/third_party/KVAF/` |

### KVIP patch list

| Patch | Contents |
| --- | --- |
| [0001 Common runtime](../../patch/KVIP/0001-common-runtime.patch) | Shared headers, Python entry points, build and installation scripts, common test tools and licenses |
| [0002 LIDU](../../patch/KVIP/0002-lidu.patch) | Maps Top-K positions to slots, deduplicates misses and generates BatchGet descriptors |
| [0003 UpdateABC](../../patch/KVIP/0003-update-abc.patch) | Updates the two-way mapping between new tokens and ABC slots |
| [0004 PublishPages](../../patch/KVIP/0004-publish-pages.patch) | Publishes new DDR page addresses and validity flags, and removes stale mappings |
| [0005 SlotLRU](../../patch/KVIP/0005-slot-lru.patch) | Maintains the hot cache slot eviction order on the CPU |
| [0006 LIFetch URMA](../../patch/KVIP/0006-lifetch-urma.patch) | Selects Top-K positions in segments, prefetches candidates, fetches remaining misses and updates the index cache |
| [0007 LIFetch UBmem](../../patch/KVIP/0007-lifetch-ubmem.patch) | Reuses LIFetch index computations and reads KV entries through mapped host memory |
| [0008 LIFetchV2](../../patch/KVIP/0008-lifetch-v2.patch) | Supports paged indexing and fetching in rounds, including Direct, AIV Gather and corresponding test samples |

LIFetch reuses the hot slot selection logic from LIDU. The UBmem build also compiles some LIFetch source files. Apply all patches in numerical order before building them together.

## Installation and startup

In terminal A, choose one of the following source preparation methods. Both leave you in `/work/boostkit-vllm`. Apply both patch sets in the same shell to keep the variables available.

### Online installation

Run this block by default. If the target branch lacks the KVIP patches, the commands fetch [merge request !53](https://gitcode.com/boostkit/vllm/merge_requests/53). Skip the local repository section and go to [Apply the framework patches](#apply-the-framework-patches).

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

### Use local repositories

**Reuse KVAF only.** If other dependencies are available online, fetch the patches as described above. Copy the KVAF checkout at `6fb3d707`, including `.git/`, to `$WORK_ROOT/sources/kvaf` on the host. Proceed to [Apply the framework patches](#apply-the-framework-patches). Set `KVAF_ROOT` in [Build the framework and operators](#build-the-framework-and-operators) to build from this checkout.

**No network access in the container.** Skip the online block and put the directories below under `$WORK_ROOT` on the host. Keep a standalone `.git/` directory for each of vLLM Ascend and KVAF. The container user needs read and Git access to both checkouts and write access to KVAF for compilation. A source archive alone lacks the commit information required for verification.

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

The `sources/vllm-ascend` checkout must contain rc2 commit `8fde6d4e`. See [Build the framework and operators](#build-the-framework-and-operators) for the required third-party files. Check out `6fb3d707` in `sources/kvaf` and place the full `br_UMDK_24.12.0_LTS` source tree in its `third_party/umdk` directory. Prepare the Python dependencies in the image. The following commands create a clean local copy of the framework and use the existing KVAF checkout directly.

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

### Apply the framework patches

Continue in terminal A. The online path checks out rc2 in the empty `/work/dsa-work/vllm-ascend` directory. The local path uses the checkout from the preceding step. With `set -e` the shell stops on failure. Check the working directories before retrying an interrupted installation so you do not apply patches twice.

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

If the last command completes without errors, the patches have been applied and passed the whitespace check. If the baseline commit differs or the working tree contains changes, switch to a clean rc2 checkout first.

### Apply the KVIP operator patches

Start in `vllm-ascend/`. The first command changes to its parent directory. If `KVIP/` already exists, check its contents before proceeding to avoid overwriting existing work.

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

The framework and KVIP directories are now siblings. Run subsequent commands from `vllm-ascend/`. If the operators are in a different directory, set `KVIP_ROOT` to its absolute path.

You can now check the operator parameters using just the local KVIP source, Python 3.12, NumPy and Numba. This step requires no KVAF, NPU or model weights. Expect 14 checks for LIFetch and 4 for LIFetchV2.

```bash
(
  cd "$KVIP_ROOT" || exit 1
  python3 tests/operators/lifetch/test_lifetch.py check --suite contract &&
    python3 tests/operators/lifetch/test_lifetch.py check --operator lifetchv2 --suite contract
)
```

### Build the framework and operators

From `vllm-ascend/`, prepare KVAF first. The `--source-only` option downloads KVAF if its directory is absent and verifies the current commit if the directory already exists. It does not compile operators. `VLLM_USE_V2_MODEL_RUNNER=0` selects Model Runner V1, which supports offload.

**Run the next three commands only when reusing KVAF alone.** Adjust `KVAF_ROOT` to match the checkout. Skip these commands for the default online installation and for a fully local installation.

```bash
export KVAF_ROOT=/work/sources/kvaf
test -d "$KVAF_ROOT/.git"
test "$(git -C "$KVAF_ROOT" rev-parse HEAD)" = 6fb3d707aaa240b2cb0c969e330792ef132a5e10
```

For both options, run the following commands to check the revision before compiling.

```bash
export PYTHON="$(command -v python3)"
export VLLM_USE_V2_MODEL_RUNNER=0
export KVAF_ROOT="${KVAF_ROOT:-$KVIP_ROOT/third_party/KVAF}"
bash "$KVIP_ROOT/scripts/install_kvip.sh" --kvaf-root "$KVAF_ROOT" --source-only
git -C "$KVAF_ROOT" rev-parse HEAD
test "$(git -C "$KVAF_ROOT" rev-parse HEAD)" = 6fb3d707aaa240b2cb0c969e330792ef132a5e10
```

The output of `git rev-parse HEAD` must match the full KVAF commit ID in the environment table. If authentication fails, verify read access to the source project. For a revision mismatch, use a separate checkout of the pinned commit to preserve local changes.

The full build also requires UMDK source. KVAF checks `$KVAF_ROOT/third_party/umdk/include/urma_api.h` even if `liburma.so` is installed. If the `umdk/` directory is missing, it clones the `br_UMDK_24.12.0_LTS` branch of openEuler UMDK. If the directory exists but the header is missing, the build stops. In restricted environments, prepare UMDK source, Boost headers and Python dependencies in advance.

The rc2 custom kernel build adds the framework directory to the Git `safe.directory` list for the current user and downloads the catlass revision from `.gitmodules` if the headers are missing. When run as root, the KVIP installer may install missing Boost headers with yum or apt-get. KVAF may use `pip install --user` to install pybind11. Prepare these dependencies in advance.

**Only the local installation requires the files below in advance.** Obtain them from a trusted build environment or a prebuilt image of the same version. Keep the relative paths under `/work/sources/vllm-ascend/csrc/third_party/`. If you extract them from an image, do so before mounting the new source tree.

| Path under `csrc/third_party/` | Required files |
| --- | --- |
| `catlass/include/` | Headers from the rc2 revision `41bf90da655bba3c66d0acd7e00abe33960ecfd6` |
| `makeself/` | Executable `makeself.sh` and `makeself-header.sh` |
| `pkg/` | `abseil-cpp-20230802.1.tar.gz` and `protobuf-25.1.tar.gz` |
| `json/include/nlohmann/` | All JSON 3.11.3 headers, including `json.hpp`. Providing only `pkg/include.zip` still triggers a download |

The following block copies the local build dependencies after patching. It skips the copy for online installations.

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

Run these commands for both installation paths. Install the framework, then build the KVAF CPU service, NPU extension and KVIP operators. The builds use 40 and 12 parallel jobs respectively. Reduce these values on hosts with less memory.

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

With patches applied, `setuptools-scm` may label a local build `0.30.0rc3.dev0` with a Git revision and date suffix. Verify the source baseline with `git rev-parse HEAD` before applying the framework patches. The commit ID should start with `8fde6d4e`.

Look for `CHECK_OK` from the KVAF AICPU package check. Check the paths printed for `vllm_ascend`, `kvip` and `kvaf` before `KVIP and KVAF imports OK`. If `vllm_ascend` still points to the original source tree in the image, check `PYTHONPATH` and the editable installation. Keep the source and build directories. The later checks exercise NPU execution and data transfer.

### Select the expert checkpoint

The eight-device example uses 128 experts with DP8 and EP8 to match the number of routed experts per device in a full DP16 and EP16 deployment. Both configurations use TP=1 and distribute each MoE layer's routed experts evenly across EP ranks.

| Configuration | Routed experts per layer | Routed experts per layer per device | `experts_to_keep` |
| --- | --- | --- | --- |
| One host with 8 devices, DP8 and EP8 (verified) | 128 | 128 ÷ 8 = 16 | `128` |
| Two hosts with 8 devices each, DP16 and EP16 (full model reference) | 256 | 256 ÷ 16 = 16 | `0` |

Only the routed expert count per device matches. Reducing the checkpoint changes routing decisions. The eight-device test cannot predict full-model accuracy, inter-host communication costs or throughput.

Run these commands in terminal A from `/work/dsa-work/vllm-ascend`. The `/models/GLM-5.3` directory must contain all `GLM-5.3 W4A4C8` (MXFP4) weight shards, `config.json`, `quant_model_description.json`, `quant_model_weights.safetensors.index.json` and the tokenizer. Symlink targets must be readable inside the container.

**Select the checkpoint on the first line below.** The variable `experts_to_keep` is local to this Bash example. The default value `128` retains experts 0–127. Set it to `0` to skip reduction and load the original 256-expert checkpoint. The launch script reads `DSA_MODEL_PATH`. Never set `n_routed_experts` to 0 in the model's `config.json`.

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

Leave the output directory absent before the first eight-device run. The script processes the MoE layers among the 78 target layers and the single MTP layer, updating router weights, biases, quantization metadata and the weight index. To reuse a matching reduced checkpoint, set `DSA_MODEL_PATH` in the `128)` branch to its directory. The commands then check the existing files. Look for `128 experts including MTP`. The reference checkpoint contains 60163 tensors and 223412406272 bytes of tensor data. Continue to [Start the KVAF CPU services](#start-the-kvaf-cpu-services).

**Full EP16 configuration.** This example uses two hosts with 8 devices each. The primary host serves HTTP requests. Prepare the same environment and original weights on both hosts, select `experts_to_keep=0` in this step and check for `256 routed experts per MoE layer`. Adjust `scripts/start_vllm_server.sh` and the environment variables for the CPU services as follows.

| Setting | Primary host (global DP ranks 0–7) | Secondary host (global DP ranks 8–15) |
| --- | --- | --- |
| Global DP at the top of the script | Change `data_parallel_size=8` to `data_parallel_size=16` | Same as the primary |
| Local settings on each host | Keep `data_parallel_size_local=8`, `tensor_parallel_size=1` and local device IDs `0,1,2,3,4,5,6,7` | Same as the primary |
| After setting the local address | Run `export DSA_DP_ADDRESS="$DSA_LOCAL_IP"` | Export `DSA_DP_ADDRESS` with the reachable IP of the primary. Keep `DSA_LOCAL_IP` and `VLLM_HOST_IP` set to this host's own IP |
| The `exec vllm serve` command at the end of the script | Leave the command unchanged and omit the start rank | Add `--headless --data-parallel-start-rank 8` after `exec vllm serve "$model_path"` and before the line continuation |

Keep `--enable-expert-parallel` on both hosts. Set the secondary flags inside the script on the `vllm serve` command. With TP=1 and DP=16, the EP size is 16. Use the same DP RPC port (default `13389`) on both hosts and check connectivity between them. On each host, [start the KVAF CPU services](#start-the-kvaf-cpu-services) with 8 local processes on ports `28880–28887`. Each host still needs a KV budget of 896 GiB. Once both sets of CPU services are ready, [start the model service](#start-fused-fetching-next-layer-prefetch-and-mtp3) on the primary and then on the secondary without waiting for HTTP readiness on the primary.

The [verification](#verification) commands below target a single host with 8 devices. For the full deployment, send requests to all 16 ranks from the primary and check the 8 local workers' fetch records separately on each host. This two-host configuration has not been tested end to end. See [vLLM multi-node expert parallel deployment](https://docs.vllm.ai/en/v0.30.0/serving/expert_parallel_deployment/) for the parallel settings.

### Start the KVAF CPU services

In terminal A, replace `eth0` with the interface used for distributed communication. The commands read its IPv4 address. Verify the selected address on an interface with multiple addresses. HTTP and the local KVAF CPU services still listen on loopback. Check the `ub_devices` order in `scripts/start_cpu_services.sh`. To override it, set `KVAF_UB_DEVICES` to eight comma-separated device names in increasing port order.

`DSA_PORT` sets the HTTP port of the model service (default `8080`). `DSA_MODEL` is the model name that clients send in requests (default `glm`). `DSA_MODEL_PATH` points to the weights. If you change the port or model name, update `DSA_BASE_URL` and `DSA_MODEL` in terminal B as well.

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

Expect eight rows for ports 28880–28887. The first row, `28880 112 true aiv_direct li_fetch 28`, gives the port, DDR budget per worker in GiB, next-layer prefetch flag, transport backend, fetch path and maximum concurrent sequences. Allow memory for the operating system and workspaces in addition to the 896 GiB DDR budget for eight workers.

```bash
CPU_LOG_DIR="$(mktemp -d)/kvaf"
printf 'CPU_LOG_DIR=%s\n' "$CPU_LOG_DIR"
bash scripts/start_cpu_services.sh base "$CPU_LOG_DIR"
cat "$CPU_LOG_DIR/routes.tsv"
```

The example uses ordinary pages. The `base` option disables transparent huge pages for these CPU service processes and passes `--memory-page-mode default` to KVAF. After `CPU services ready`, check the eight entries in `routes.tsv`. Each `PAGE_MODE` must be `default`. Confirm that device, port, UB device and NUMA assignments match the host topology. Save the absolute `CPU_LOG_DIR` path for shutdown.

### Start fused fetching, next-layer prefetch and MTP3

The supplied `scripts/start_vllm_server.sh` already sets the following options. Use it directly for the first run.

| Setting | Eight-device example |
| --- | --- |
| Model and parallelism | `glm`, TP=1, DP=8, EP=8, Model Runner V1 |
| Fused fetching | `kvaf_decode_backend=li_fetch` with `aiv_direct` for the lead layer |
| Next-layer prefetch | `kvaf_decode_prefetch_next_layer=true`. Each four-layer group shares indices. Each layer fetches its own KV entries. AICPU Gather prefetches entries for the next layer while the current layer runs |
| MTP3 and graph mode | `deepseek_mtp` proposes three tokens per step. The draft model uses `enforce_eager=true` and the target model uses `FULL_DECODE_ONLY` |
| KV and hot cache | FP8 for both target and indexer KV. The hot cache holds 11264 tokens. Both fixed-slot settings are 0. The writeback interval is 32 steps with an overlap of 8 steps |
| Scheduling and capacity | `max_num_seqs=28`, `max_model_len=131072`, `max_num_batched_tokens=4096`, `gpu_memory_utilization=0.93` |

Run these commands in terminal A. Use a fresh metrics directory on each start so that counters from previous runs do not affect verification.

```bash
set -o pipefail
export VLLM_USE_V2_MODEL_RUNNER=0 KVAF_EXECUTION_TIMEOUT_SECONDS=900
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PROMETHEUS_MULTIPROC_DIR="$(mktemp -d /dev/shm/dsa-metrics.XXXXXX)"
bash scripts/start_vllm_server.sh 2>&1 | tee li_fetch.log
```

Keep terminal A open for service logs. `KVAF connected` confirms the KVAF connection. The message `KVAF +1 decode prefetch enabled` followed by `logical Get group=1 HBM group=4 index share=4` indicates that four layers share indices and fetch KV entries separately. Open terminal B now as described below. It polls `/health` during model loading and graph capture, then sends test requests after HTTP 200.

## Verification

### Check the model responses

Keep terminal A running. Open another shell on the host and run the following command to enter the same container as terminal B. Replace `dsa-ascend-rc2` if you changed the container name.

```bash
docker exec -it -w /work/dsa-work/vllm-ascend dsa-ascend-rc2 /bin/bash
```

Run the block below in terminal B. Each health check has a 3-second timeout. The loop waits 5 seconds between attempts and stops after 180 attempts. If the service is still unavailable, the command prints the last 40 lines of `li_fetch.log` and exits the shell in terminal B. Check the port and inspect loading and graph capture progress in terminal A. For KVAF connection errors, check CPU services and memory as described in [Troubleshooting](#troubleshooting). If loading is still progressing, reopen terminal B and repeat the check without starting a second service.

Use synthetic or sanitized input. The test script saves requests and responses under `scripts/result/`. Profiling output may also contain local paths. Review these files before sharing them.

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

Check the model list for the name set in `DSA_MODEL` (default `glm`) and the log for the next-layer prefetch message. The short test sends one request to each DP rank and should end with `short HTTP/text PASS 8/8`. Next, measure fetches during long-context decoding.

### Verify KV fetches during decoding

Keep `profiler_enabled=true` and `FULL_DECODE_ONLY` in the launch script. The counters record Decode graph replays. Eager execution or missing frames cannot establish whether every lookup hit the cache.

The commands below read only new log entries and statistics files created during this run. Keep the service running. Avoid concurrent requests, profiling sessions or log rotation during verification.

The benchmark runs a baseline and a profiling pass. Each pass sends one 65536-token request per DP rank, exceeding the 11264-token hot cache. Profiling begins after each request generates at least 8 tokens and then observes at least 128 more output tokens per request. With MTP, a decode step can generate multiple tokens.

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

The check reads the benchmark and profiling status in `result.json` and requires all eight workers to use `li_fetch` and record positive KV fetch counts in this capture.

- `steps` counts recorded Decode steps. For missing records or zero steps, check the profiler settings, graph mode and service log.
- `tokens` accumulates fetch counts by index group. A positive value confirms a fetch by that worker during the capture window. It does not measure per-layer traffic. If all workers have valid frames and zero counts, check the residency threshold and Top-K hits, then try a longer or different input.
- When changing profiling settings, include `--profile-decode-batch` in `--levels` and set `--output-tokens` above the sum of the warmup and capture lengths.

To spot-check writebacks, set `kvaf_verify_put` to `true`, restart the model service and repeat the long-input test. The messages `KVAF BatchPut verified` and `DDR matches HBM` indicate that the sampled blocks match. This option makes decode writebacks synchronous. Disable it before measuring performance.

### Check MTP3 and long-context retrieval

In terminal B, read the cumulative metrics for this service instance. For each engine, expect a positive draft count and three draft tokens per draft. Acceptance depends on the input and the model output. The example also checks that each engine accepted at least one draft token.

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

Expect `long code PASS 1/1` on the last line. This check confirms that the response reproduces the code in the input. Use `steps` and `tokens` from the previous step to confirm actual KV fetching.

### Stop the services

Press Ctrl+C in terminal A to stop the model service. Once these CPU services are no longer in use, run the command below in the original shell and directory. If you changed sessions, restore `KVIP_ROOT`, `KVAF_ROOT` and `CPU_LOG_DIR` for this run first.

```bash
bash scripts/start_cpu_services.sh stop "${CPU_LOG_DIR:?Set the log directory for this run}"
```

### Revert patches if needed

> **Caution** These commands revert source patches only. Dependencies, build artifacts, editable Python installations, the AICPU package in CANN and Git settings remain in place. Editable installations may still point to the modified source tree. For a clean verification run, keep your logs and checkpoint, create a new container from the original image and choose an empty `WORK_ROOT`. Removing the container leaves the host work directory intact.

Stop the services and back up any local edits. Check that the patched files have no subsequent changes and that the framework changes remain staged. Run either set of commands from `/work/dsa-work/vllm-ascend` with the patches used for installation. Adjust paths if needed. If a reverse check fails, verify the source and patch versions first.

Revert the framework patches.

```bash
framework=("$PWD"/../../boostkit-vllm/patch/vllm-ascend/*.patch)
git apply --reverse --check --index "${framework[@]}" &&
  git apply --reverse --index "${framework[@]}"
```

Revert the KVIP operator patches.

```bash
operators=("$PWD"/../../boostkit-vllm/patch/KVIP/*.patch)
(cd .. && git apply --reverse --check "${operators[@]}" &&
  git apply --reverse "${operators[@]}")
```

## Configuration parameters

The defaults below come from `scripts/start_vllm_server.sh`. Restart the model service after editing the variables at the top of the script. When invoking `vllm serve` directly, supply the corresponding fields in `additional_config.kvaf_config` without the `kvaf_` prefix. Omitting this configuration disables offload. When enabling it, set `build_dir` to the actual KVAF `build-npu` directory. Leave `--kv-transfer-config` unset so the framework can configure `KVAFConnector` automatically.

| Parameter | Type | Script default | Required | Allowed values | Description |
| --- | --- | --- | --- | --- | --- |
| `kvaf_enabled` | Boolean | `true` | No | `true`, `false` | Enables offload. Disable it to compare outputs with the native cache path |
| `kvaf_build_dir` | Path | From the environment script | When enabled | KVAF NPU build directory | The launch script derives this directory from the BatchGet kernel path. It is normally `$KVAF_ROOT/build-npu` |
| `kvaf_cpu_address` | String | `127.0.0.1:28999` | No | Host address and port, with port in the range 1–65535 | Fallback address when no per-device route matches |
| `kvaf_cpu_addresses` | JSON object | Physical devices 0–7 mapped to ports 28880–28887 | No | Mapping from physical NPU ID strings to service addresses | Per-device routes take precedence. For a single service, set this to `{}` and specify the default address |
| `kvaf_ddr_size_gb` | Number | 112 | No | Greater than 0, in GiB | Total DDR budget across all layers for one worker |
| `kvaf_resident_threshold` | Integer | 0 | No | Nonnegative token count | A value above 0 enables the shared page pool. If you set this to 0, also set `kvaf_logical_history_to_target_ratio` to 0 |
| `kvaf_logical_history_to_target_ratio` | Integer | 0 | No | Nonnegative | Sets the budget ratio of logical history length to target model HBM slots. Positive values require automatic estimation of HBM capacity |
| `kvaf_hot_tokens` | Integer or array | 11264 | No | Each value must be at least 8192 and a multiple of 128 | Historical hot slots per request per layer, excluding ABC. Fixed slots require an integer. A shared page pool also accepts an array indexed by group |
| `kvaf_decode_backend` | String | `li_fetch` | No | `batch_get`, `li_fetch` | Selects sequential fetching or fused fetching with LIFetchV2 |
| `kvaf_transport_backend` | String | `aiv_direct` | No | `auto` or a supported backend for the selected path, as listed below | Chooses the lead layer's fetch method automatically or uses a fixed backend |
| `kvaf_autotune_backends` | String | Empty | No | Comma-separated backend names with no duplicates | Applies only in `auto` mode. Leave empty to test all candidates for the current path. The script converts the string to a list |
| `kvaf_decode_prefetch_next_layer` | Boolean | `true` | No | `true`, `false` | Shares the index within each eligible group of four layers and prefetches KV entries for subsequent layers |
| `kvaf_put_interval_steps` | Integer | 32 | No | Positive number of steps | Interval for checking and submitting complete pages for writeback |
| `kvaf_put_overlap_steps` | Integer | 8 | No | Positive number of steps | Reserves ABC capacity for background writeback |
| `kvaf_verify_put` | Boolean | `false` | No | `true`, `false` | Spot-checks writebacks separately during prefill and decoding |

**KVAF build directory.** With offload enabled, the launch script sources `$KVIP_ROOT/scripts/env.sh`. This sets `KVAF_BATCH_GET_KERNEL` to the absolute path of the BatchGet kernel file, normally `$KVAF_ROOT/build-npu/bin/kvaf_execute_batch_get_kernels.o`. The launch script goes up two levels from this file to obtain `kvaf_build_dir`. The environment script overwrites any earlier value, so no manual setting is needed.

The example script manages only local ports 28880–28887. For a single service address, set both `KVAF_CPU_ADDRESSES='{}'` and `KVAF_CPU_ADDRESS`. Point the latter to a running service such as `127.0.0.1:28880`. The default fallback port 28999 lies outside the managed range.

The maximum hot cache size plus ABC capacity must fit within both 133632 tokens and the current mapping table capacity. Calculate ABC capacity as `384 + maximum queries per step × (writeback interval + overlap steps)`, rounding up to the next multiple of 128. The example uses 3 speculative tokens, with up to 4 queries per step. The calculation gives `384 + 4 × (32 + 8) = 544`, which rounds up to 640 slots.

**Per-group hot cache sizes (optional).** Keep `kvaf_hot_tokens=11264` for the first deployment. To assign different capacities to individual groups, edit the following three settings at the top of `scripts/start_vllm_server.sh` to enable the shared page pool. The checkpoint has 78 target layers numbered from 0. Layers 0 and 1 each form a group. Layers 2–77 form groups of four. The array therefore has `2 + 76 / 4 = 21` entries in index group order, excluding the MTP layer. HBM groups must match the index groups.

```text
kvaf_resident_threshold=32768
kvaf_logical_history_to_target_ratio=0
kvaf_hot_tokens='[11264,11264,8192,11264,11264,8192,8192,16384,11264,11264,11264,11264,11264,8192,11264,11264,11264,16384,11264,8192,16384]'
```

Both fetch paths support `aiv_direct` and `aiv_gather`. The `batch_get` path also supports `ubmem_direct`, `aicpu_gather`, `aicpu_scatter`, `aiv_scatter` and `aiv_gather_scatter`. Check the autotuning candidate list when switching to `li_fetch`.

**Migrating older launch scripts.** In `kvaf_config`, the legacy field `batch_get_backend` controls only the sequential path. To enable automatic selection for `li_fetch`, replace it with `transport_backend=auto` and omit the candidate list or limit it to `aiv_direct` and `aiv_gather`. Set only one of the two backend fields. With offload enabled, omitting both `resident_threshold` and `logical_history_to_target_ratio` selects 32768 and 5. Set both to 0 to keep fixed slots.

When `decode_prefetch_next_layer` is enabled, the framework sets `physical_group_size` to 1 and both `hbm_group_size` and `decode_index_share_group_size` to 4. It also enables `decode_prefetch_second_layer` and `dual_runtime`. Any manual settings must be consistent with these values.

## Tuning recommendations

**Measure a local baseline.** Use the command in [Verify KV fetches during decoding](#verify-kv-fetches-during-decoding) with `li_fetch`, next-layer prefetch and MTP3 enabled. Run 1 concurrent request per DP rank for 8 requests in total, with 65536 input tokens and 512 output tokens per request. Record mean time to first token, mean end-to-end latency, `overlap TPOT` and `global TPS` from the pass without profiling. Use the profiling pass only to check fetches so that profiling overhead does not affect the comparison.

`global TPS` counts output tokens per second across all requests between the latest first token and the earliest final token. During this interval, `overlap TPOT` in milliseconds equals `1000 × total concurrency / global TPS`. If there is no overlap, increase the output length and rerun both configurations under the same conditions.

**Compare sequential fetching.** Stop the model service and then the CPU services. At the top of `scripts/start_vllm_server.sh`, change `kvaf_decode_backend` from `li_fetch` to `batch_get` and keep `kvaf_transport_backend=aiv_direct`. Replace `li_fetch.log` with `batch_get.log` in the launch and verification commands and change `backend=li_fetch` to `backend=batch_get` in the fetch check. Restart the CPU services followed by the model service and repeat the checks. Keep the checkpoint, inputs, prefetch settings and parallelism fixed.

| Goal | Suggested configuration | Metrics to check |
| --- | --- | --- |
| Increase concurrency when HBM is limited | Keep `li_fetch` and reduce `kvaf_hot_tokens` from 11264 to 8192 | Compare concurrency, fetches per step and throughput. Restore the previous setting if fetches rise sharply and throughput falls |
| Reduce decode latency | Keep `kvaf_hot_tokens=11264` and `aiv_direct`. Compare `li_fetch` with `batch_get` | Check outputs and fetch counts before comparing time per output token |

## Troubleshooting

For general installation, startup and runtime issues, see the [vLLM Ascend FAQ](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0rc2/docs/source/faqs.md).

### KVAF reports `execution exchange incomplete` during initialization

`CPU services ready` indicates that the ports are listening. KVAF allocates and registers DDR when the model service starts. Check the ports and NUMA nodes in `routes.tsv`, the log for each port and `summary.log`. Check available memory, `DDR_ALLOCATED` entries and whether the DP0, TP0 process logged `KVAF connected`.

This error indicates an incomplete request or response. The launcher sets `KVAF_EXECUTION_TIMEOUT_SECONDS=900` unless you override it in the environment. If a CPU service exited or a port is unreachable, check service logs and routes first. If DDR allocation is incomplete, check free memory on each NUMA node, lower `kvaf_ddr_size_gb` if necessary, then restart the CPU services followed by the model service.

### The service connects but the fetch count stays at zero

Check `steps` first. With no valid frames, check graph mode and the capture window. With valid frames and zero `tokens`, check for all-hit Top-K selections. If you enabled a residency threshold, compare it with the request length. Repeat the 65536-token test in [Verification](#verification).

```bash
grep -E 'KVAF traffic saved|KVAF connected' li_fetch.log
```

### KVAF version or import path mismatch

Run the following commands from `vllm-ascend/`. The first should print the KVAF commit listed in the environment setup section. The second should point to `build-npu/python` in the same KVAF checkout.

```bash
git -C "${KVAF_ROOT:-$KVIP_ROOT/third_party/KVAF}" rev-parse HEAD
python3 -c 'import kvaf; print(kvaf.__file__)'
```

If the paths differ, repeat the build steps using the same source tree and load `scripts/env.sh` again. Restart the CPU services before starting the model service.
