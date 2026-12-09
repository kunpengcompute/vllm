# 主机侧优化使用说明


vLLM 可以减少 `GPUModelRunner` 在每个模型步前后的主机侧 Python 和 NumPy
工作。共有四项优化，默认全部关闭，开启后设备侧计算的值不变。

| 功能 | 作用 |
| --- | --- |
| `inputs` | 在结果未被使用的 decode 步上跳过一次 token gather。 |
| `arena` | 把四个逐请求元数据数组合并为一次上传。 |
| `bookkeeping` | 用一次原生调用记录整个 batch 的采样 token。 |
| `positions` | 在主机侧计算 position、序列长度和 slot mapping。 |

各项的工作原理见[设计文档](host_opt_design.md)。

## 使用条件

- 使用 GPU model runner。`CPUModelRunner` 和 `XPUModelRunner` 下四项功能保持
  关闭。
- `inputs` 在异步调度下、每个请求调度一个 token 的步上生效。
- `arena` 在 speculative decoding 和 elastic expert parallelism 下关闭，请求
  数超过 `VLLM_HOST_OPT_ARENA_MAX_REQS` 时也关闭。
- `bookkeeping` 需要 `vllm._host_opt_native` 扩展，vLLM 的源码构建会生成它。
  该扩展可用于 CPython 3.11 及之后的版本。
- `positions` 需要 `arena`，并要求 context-parallel world size 为 1。

条件未满足的功能保持关闭，引擎对它执行原代码。

## 开启

开启所有可运行的功能：

```bash
VLLM_HOST_OPT=on vllm serve <model>
```

只开启指定功能：

```bash
VLLM_HOST_OPT_ARENA=on VLLM_HOST_OPT_POSITIONS=on vllm serve <model>
```

## 开关

| 变量 | 取值 | 默认值 |
| --- | --- | --- |
| `VLLM_HOST_OPT` | `off` / `on` / `verify` | `off` |
| `VLLM_HOST_OPT_INPUTS` | `off` / `on` / `verify` | `VLLM_HOST_OPT` |
| `VLLM_HOST_OPT_ARENA` | `off` / `on` / `verify` | `VLLM_HOST_OPT` |
| `VLLM_HOST_OPT_BOOKKEEPING` | `off` / `on` / `verify` | `VLLM_HOST_OPT` |
| `VLLM_HOST_OPT_POSITIONS` | `off` / `on` / `verify` | `VLLM_HOST_OPT` |
| `VLLM_HOST_OPT_ARENA_MAX_REQS` | 正整数 | `2048` |
| `VLLM_HOST_OPT_DIAGNOSTICS` | `0` / `off` 关闭，`1` / `on` 开启 | `0`（关闭） |

单项开关优先于 `VLLM_HOST_OPT`。模式名不区分大小写。非法值或空值在 runner
解析配置时报错。

## 确认生效情况

只要请求了任一功能，runner 启动时会在日志中输出解析后的模式、已激活的功能，
以及每个未激活功能的原因。

`runner.host_opt.status()` 返回该 runner 的同样信息。
显式开启诊断计数后，状态中会加入逐次调用计数。`verify` 模式会独立记录对应功能的核验计数。

## 校验正确性

`verify` 在运行功能的同时与原代码对照，发现差异即抛出异常。更换模型或配置时，
建议先用 `verify` 跑通，再切换到 `on`。

`verify` 比 `off` 慢数倍。性能测量时需关闭 `verify` 和
`VLLM_HOST_OPT_DIAGNOSTICS`。

## 限制

目前的测量覆盖一种工作量、一个加速卡后端和 CPython 3.11.6。具体数字见[设计文档的验证一节](host_opt_design.md#验证)。

## 修订记录

| 日期 | 修订内容 |
| --- | --- |
| 2026-12-09 | 统一主机侧术语并补全诊断开关说明。 |
