# CoreX 5.0.0 适配

本目录存放面向 vLLM CoreX 5.0.0 分发版的适配改动。

## 场景

CoreX 5.0.0 以已安装的 Python 包形式提供 vLLM，版本为
`vllm 0.23.0+corex.5.0.0`，配套 `torch 2.10.0+corex.5.0.0`。分发版中有厂商
新增的文件，例如 ILU attention 后端 `ilu_flash_attn.py`，这些文件在上游源码树
中不存在。

针对这些文件的改动以补丁形式交付：补丁应用到已安装的包，需要原生代码的特性
另带一个独立构建的扩展。所有特性默认关闭。

## 目录结构

```text
adaptations/CoreX-5.0.0/
├── README.md   本文件
├── docs/       各特性的设计、使用方式和自测结果
├── native/     原生扩展源码，独立 CMake 构建，只需要 CPython 头文件
├── patches/    应用到已安装 vLLM 包的补丁
└── tests/      CPU 回归测试
```

## 特性

| 特性 | 开关 | 补丁 | 原生扩展 | 文档 |
| --- | --- | --- | --- | --- |
| ILU attention 元数据主机侧快路径 | `VLLM_HOST_OPT_METADATA` | `patches/0001-corex-host-opt-metadata-ilu.patch` | `vllm._host_opt_meta_native` | [ILU Attention 元数据主机侧快路径](ilu_metadata.md) |

## 使用

以下步骤在应用外层补丁后生成的 adaptations/CoreX-5.0.0/ 目录下执行，使用实际运行 vLLM 的解释器。

### 构建并安装扩展

```bash
cmake -S native -B native/build -DPython_EXECUTABLE="$(command -v python)"
cmake --build native/build
cmake --install native/build
```

扩展安装进该解释器的 vLLM 包。扩展使用完整的 CPython API，一次构建对应一个
解释器次版本。支持 CPython 3.11 和 3.12，其他版本在 CMake 配置阶段被拒绝。

### 应用补丁

补丁路径相对于 vLLM 包所在的 `site-packages` 目录：

```bash
patch -p1 -d <site-packages> < patches/0001-corex-host-opt-metadata-ilu.patch
```

应用前后可用各特性文档中的 SHA256 核对目标文件。

### 开启特性

特性通过环境变量开启，取值为 `off`、`on` 或 `verify`。未设置时继承
`VLLM_HOST_OPT`，后者默认 `off`。各特性的开关和生效条件见对应文档。

`VLLM_HOST_OPT_DIAGNOSTICS` 未设置时默认为 `0`。设为 `0` 或 `off` 关闭显式诊断计数，设为 `1` 或 `on` 开启。`verify` 模式独立记录核验计数。性能测量使用 `on` 模式并关闭诊断计数。

### 运行测试

在已打补丁并安装扩展的 CoreX 环境中运行：

```bash
python -m pytest -q -c /dev/null --confcutdir=tests tests/
```

### 卸载

```bash
patch -R -p1 -d <site-packages> < patches/0001-corex-host-opt-metadata-ilu.patch
```

然后删除已安装的 `vllm/_host_opt_meta_native*.so`。把开关设为 `off` 可在保留
文件的情况下停用特性。

## 修订记录

| 日期 | 修订内容 |
| --- | --- |
| 2026-12-09 | 修正文档链接标题并补全诊断开关说明。 |
