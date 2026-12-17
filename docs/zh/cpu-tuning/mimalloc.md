# mimalloc 内存分配器调优

mimalloc 是微软开源的高性能通用内存分配器，主要通过分层内存管理、空闲链表分片（Free List Sharding）和内存复用机制，降低动态内存分配与释放开销。mimalloc v3 进一步优化了线程间内存共享和页面复用机制，兼顾多线程并发性能与内存利用率。本文使用 mimalloc v3.6.1，用于替换 vLLM 进程的 CPU 侧默认内存分配器。

## 适用基线

与 [CPython 特定工作负载 PGO + LTO](pgo_lto.md#适用基线) 一致。

| 项目 | 值 |
| --- | --- |
| 解释器版本 | CPython 3.11.6 |
| 架构 | ARM64（aarch64） |
| 编译器 | GCC 13.3.0 |
| 优化等级 | `-O3` |
| 目标负载 | vLLM V1 推理引擎，Qwen3-32B-W8A8，TP=4 |

mimalloc 版本为 v3.6.1，源码包为 `mimalloc-v3.6.1-linux-arm64.tar.gz`，下载地址见 <https://github.com/microsoft/mimalloc/releases>。

## 设计

### 内存组织与分配流程

mimalloc 采用 Heap、Theap、Page、Block 和 Arena 等层次组织内存。Heap 管理逻辑堆，Theap 维护所属 Heap 的线程本地分配状态，按照对象大小类别（Size Class）管理 Page。每个 Page 管理同一大小类别的 Block，Arena 则为 Page 提供底层内存空间。

内存分配时，根据申请大小选择对应的 Page，并从空闲链表中快速获取 Block；内存释放时，通过 Page Map 定位所属 Page，分别处理本线程释放和跨线程释放操作。

### 核心设计

- **空闲链表分片（Free List Sharding）**：每个 Page 独立维护 `free`、`local_free` 和 `xthread_free` 三个空闲链表，分离内存分配、本地释放和跨线程释放操作，缩短常见操作路径，降低多线程同步开销。
- **线程间页面复用（Page Stealing）**：支持线程接管符合条件的 Page，提高线程间内存共享与复用效率，减少因线程独占页面产生的内存浪费。
- **内存局部性优化**：将相同大小类别的对象集中在 Page 中管理，使分配时间相近的对象更可能位于相近的内存区域，改善空间局部性和缓存利用率。
- **内存回收优化**：通过延迟 Purge 机制提高空闲内存的复用效率，减少频繁回收和重新提交内存带来的开销。
- **NUMA 局部性优化**：支持 NUMA-local Arena 分配策略，通过 Arena 与 NUMA 节点的关联，改善内存访问局部性，降低远端内存访问概率。

### 选型原因

mimalloc 在小对象分配、多线程并发释放、内存局部性和内存回收方面具有设计优势，这些特点与 vLLM CPU 侧运行时的内存管理需求具有较高的匹配度，因此选用 mimalloc 进行 CPU 侧内存分配器优化。

## 构建

解压源码包后进入源码目录构建：

```bash
export INSTALL_TO_PATH=/opt/mimalloc
mkdir -p "$INSTALL_TO_PATH" && cd "$INSTALL_TO_PATH"
# 解压 mimalloc-v3.6.1-linux-arm64.tar.gz 后进入源码目录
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

构建产物为 `$INSTALL_TO_PATH/mimalloc-3.6.1/build/libmimalloc.so.3.6`。

| 选项 | 作用 |
| --- | --- |
| `MI_BUILD_SHARED=ON` | 构建 `libmimalloc.so`，供 `LD_PRELOAD` 加载。 |
| `MI_BUILD_STATIC=ON` | 同时构建静态库。 |
| `MI_BUILD_OBJECT=OFF`、`MI_BUILD_TESTS=OFF` | 不构建对象库与测试程序。 |
| `MI_OPT_ARCH=OFF` | 不启用架构专属优化。 |
| `MI_PROFILE=OFF`、`MI_STATS=OFF` | 关闭性能统计，避免额外开销。 |

## 使能

当前天数测试场景通过 `LD_PRELOAD` 使能 mimalloc，并设置 `MIMALLOC_PURGE_DELAY` 与 `MIMALLOC_ARENA_IS_NUMA_LOCAL`：

```bash
export HOST_TOOLKIT=/opt/host-toolkit
export INSTALL_TO_PATH=/opt/mimalloc

export LD_PRELOAD="$HOST_TOOLKIT/liblitehost.so:$INSTALL_TO_PATH/mimalloc-3.6.1/build/libmimalloc.so.3.6"
export MIMALLOC_PURGE_DELAY=5000
export MIMALLOC_ARENA_IS_NUMA_LOCAL=1
```

其中 `HOST_TOOLKIT` 为 LiteHost 工具包目录，提供 `liblitehost.so`；`INSTALL_TO_PATH` 为上一节的 mimalloc 安装根目录。`LD_PRELOAD` 中 `liblitehost.so` 在前、`libmimalloc.so.3.6` 在后。

以上变量需在启动 vLLM 服务前导出，Worker 等子进程会继承同样的环境；若启动脚本重置环境，需确认 `LD_PRELOAD` 与 `MIMALLOC_*` 未被清除。

## 判定使能成功

对 APIServer、EngineCore 与 Worker 进程分别检查：

```bash
PID=<目标进程 PID>
tr '\0' '\n' < /proc/$PID/environ | grep -E '^(LD_PRELOAD|MIMALLOC_)'
grep libmimalloc /proc/$PID/maps | head
```

通过条件：

- `/proc/<PID>/environ` 中可见 `LD_PRELOAD` 包含 `libmimalloc.so.3.6`；
- `/proc/<PID>/environ` 中存在 `MIMALLOC_PURGE_DELAY=5000` 与 `MIMALLOC_ARENA_IS_NUMA_LOCAL=1`；
- `/proc/<PID>/maps` 中存在 `libmimalloc.so.3.6` 的映射。

## 性能验证

对比版本：

- 基线：不使用 mimalloc。
- mimalloc：使能 `LD_PRELOAD` 并设置 `MIMALLOC_PURGE_DELAY=5000`、`MIMALLOC_ARENA_IS_NUMA_LOCAL=1`。

采用同目录 [Compact Greedy 与独立输出头小图](compact_greedy_token_graph.md) 中的 H+G 口径：H+G 是完整 worker span 扣除已截获同步 API 时间 S 的 wall 残差，包含间隙，不等于纯 CPU 时间或设备 kernel 时间。

| 指标 | 结果 |
| --- | ---: |
| H+G 平均提升 | **2%** |

在相同业务脚本与环境变量下对比，mimalloc 使 H+G 平均提升 2%。

## 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| 启动报 `cannot open shared object file: libmimalloc.so.3.6` | `LD_PRELOAD` 中 mimalloc 路径或版本号不正确，确认 `build/` 下的实际文件名。 |
| 启动报找不到 `liblitehost.so` | `HOST_TOOLKIT` 未设置或目录中不含 `liblitehost.so`。 |
| `/proc/<PID>/maps` 中没有 `libmimalloc` | 环境变量未导出或未被子进程继承，检查启动脚本是否清空环境。 |
| `MIMALLOC_*` 参数未生效 | 确认变量在启动进程前已 `export`，并与 `LD_PRELOAD` 同时设置。 |
| 需要回退默认分配器 | 取消 `LD_PRELOAD` 中的 `libmimalloc`，删除两个 `MIMALLOC_*` 变量后重启服务。 |

## 修订记录

| 日期 | 修订内容 |
| --- | --- |
| 2026-12-17 | 新增 mimalloc 调优项设计、构建、使能与验证文档。 |
