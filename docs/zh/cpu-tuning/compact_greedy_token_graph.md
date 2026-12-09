# Compact Greedy 与独立输出头小图

本文面向使用 vLLM 部署推理服务的用户，介绍 Compact Greedy 与独立输出头小图的改动，说明如何通过公共接口按能力接入，以及两项优化的正确性要求和运行边界。

## 优化范围

compact greedy 和独立输出头小图在模型前向后运行，默认关闭。compact greedy 在各 TP rank 先选本地候选，再汇集候选分数与 token ID。小图在冷阶段捕获从 hidden states 到 token ID 的输出头计算，运行时按实际行数回放。使用 all_admitted 时，小图在满足准入条件的步骤上可独立于主干图回放。

## 改前与改后

| 优化点 | AS-IS | TO-BE |
| --- | --- | --- |
| compact greedy | 每 rank 计算本地 logits，TP 汇集完整词表，裁去 padding，执行原 soft-cap/scale 和通用 Sampler。 | 复用现有 `LogitsProcessor.get_top_tokens`，在本地应用必要处理并求候选，只汇集各 rank 的候选分数和 token ID，再选全局 token。严格限制请求和输出头能力，保持最终 greedy 结果。 |
| 独立输出头小图 | 主干图之后，输出头的 GEMM、局部选择和 TP 操作仍逐步下发；主干 mixed 步可能没有图。 | 冷阶段捕获完整 hidden-to-token callable；按精确行数复制输入、回放、克隆输出。`all_admitted` 在合同通过时可独立于本步主干是否命中图。 |

```mermaid
flowchart TD
    H[原路径准备输入与主干输出 sample hidden] --> B{冷绑定支持 compact?}
    B -->|否| F[原完整 logits + Sampler，执行一次]
    B -->|是| L[共享 SchedulerOutput 与生命周期缓存决定请求准入]
    L --> A{共享请求均支持?}
    A -->|否| F
    A -->|是| V{本地 hidden 与 metadata 合同仍满足?}
    V -->|否| E[抛错，由 worker/executor 终止；不回退重算]
    V -->|是| K{小图合同、scope、精确 key 均满足?}
    K -->|否| C[直接调用完整 compact 输出头]
    K -->|是| R[输入 copy → graph replay → 输出 clone]
    C --> T[一维 int64 token IDs]
    R --> T
    T --> O[原异步消费、discard 和记账]
    F --> O
```

compact 可单独启用。图不支持或未命中时仍可直接执行 compact；不会把任意请求改成 greedy。

## 按能力接入，不按模型名接入

`resolve_output_head` 在初始化或安全重载时完成两层检查，热路径使用已绑定的 callable。

1. **证明完整调用。** 检查实际 `compute_logits` 的受限源码与当前活动 code，识别静态 processor/head/bias 属性路径。支持原样继承和有限纯委托；字段不要求叫 `lm_head`，也不检查模型名称。无法取到源码、动态属性、未知分支、装饰器或额外变换时拒绝自动接入。
2. **检查公共算子能力。** `StandardOutputHeadAdapter` 检查真实 `LogitsProcessor`、输出头 GEMM 实现、Tensor 派发和 TP 分片元数据。方法/code/defaults 替换、活动 hooks 或未知实现均保守回退。模型主体量化不等于量化输出头自动支持。

新模型若完整输出头符合已知公共能力，可直接自动准入；不承诺所有架构自动支持。norm、mask、ID 重映射等特殊完整头可以通过公共 `register_output_head_adapter` 显式接入，adapter 必须保留全部语义，无须修改模型类。

| 公共接口 | 含义 |
| --- | --- |
| `compute_logits(hidden)` | 保留模型完整最终 logits/None 语义，作为参照。 |
| `supports_compact_greedy()` | 声明当前输出头及存储是否支持 compact。 |
| `output_head_contract()` | 非空、有限 JSON tuple，用于冷阶段 TP 合同协商。 |
| `compute_greedy_token_ids(hidden)` | 完整 hidden-to-token 计算，包括该头必要的 norm/bias/映射和平局顺序。 |
| `get_compact_greedy_cudagraph_input(hidden)` | 单 Tensor 图输入模板；返回 None 只拒绝图。 |
| 可选 `compact_greedy_cudagraph_contract()` | 声明 sample hidden 加冻结的 head/TP 状态构成跨阶段完整输入。 |

自动证明及实现检查属于冷阶段，不在每 token 上重新解析源码。运行中仍复核请求 metadata 和普通 Tensor 类型。模型原 `compute_logits` 的返回接口不变。

## 正确性与运行边界

- **请求准入：** 仅严格 greedy；请求 logprobs、penalty、grammar、自定义 token 修改等不支持特性时执行原路径。LoRA、spec、pooling、ubatching、weight transfer 等组合不扩大支持范围。
- **数学：** 复用原 helper，不新增 kernel；标准头检查 padding、连续 TP 分片、有限正 scale/soft-cap 和已知 unquantized GEMM。FP16/BF16/FP32 按实际能力检查。沿用 helper 的最小全局 token ID 平局顺序；float32 ID 打包要求词表小于 `2**24`。
- **TP 分支一致：** 冷态一次协商输出头、执行配置和 processor 合同；只接受已知 `LogitsProcessors` 容器及三个内置 processor 的确切类型和字段结构，自定义、子类、未知 schema 或 thinking-budget holder 保守关闭 compact。请求准入由广播的 `scheduled_new_reqs` 缓存，`finished_req_ids` 清理；streaming 替换及同 ID 重用重新判定，暂停/恢复保留同一请求合同。每步只按共享 `num_scheduled_tokens` 中所有请求的缓存和 grammar 标志选择 compact/full，无额外 CPU 队列、准入 all-reduce 或设备同步。缺失缓存/本地请求、参数对象被独立替换、batch ID 或已准入 hidden/metadata 合同改变均在评分前抛错；不允许单 rank 切换 collective 或捕获后重算。跨进程不比较 Python 对象 identity。
- **参数更新边界：** SamplingParams 的修改必须通过广播的新请求/streaming 事件；绕过该生命周期原地修改参数不受支持。热路径不重新执行完整参数 gate。仍检查实际 metadata 和内置 processor 活动；不符时抛错。支持范围是正常内置 processor 与共享请求生命周期，不保证任意运行时 monkeypatch 的正确性。请求过 prompt logprobs 的 ID 在 finished 前保留共享保守屏障，覆盖暂停及 streaming 遗留的 prompt-logprob 状态，因此期间其他已调度 greedy 请求也可能走原路径。
- **小图：** 默认 `decode` 保留原 uniform/query-length=1 条件；`all_admitted` 另需阶段无关合同，不能依赖可变 ForwardContext。全局 enforce_eager/body Graph NONE 仍不开图。使用精确行数 key、冷捕获及每 rank 内存预算，不在热路径捕获或按 padding 行数猜测命中。
- **生命周期：** 约束同一 producer thread/stream；返回独立 clone，后续回放不能覆盖待消费输出。权重更新前失效，待消费 typed 输出阻止更新；稀疏 patch 后回原路径直到安全重初始化。带活跃请求重载时，冷态协商保守关闭 compact，直到下一次无旧请求的冷态初始化；不从本地旧状态补造新 manager 的共享准入缓存。捕获失败或 rank 合同不一致不得公布部分可用状态。
- **异常退出：** 本地合同错误在评分前抛出，交由既有 worker/executor 错误处理。被 worker 捕获的 RuntimeError 不等于进程退出；非回复 rank 的错误可能要等设备 collective 或 RPC 超时后才被观察，再由引擎清理其他 worker，因此不承诺所有 rank 立即退出。独立小图的冷态 prepare/ready 共识保持原有协议。

## 配置与代码位置

启用示例，其他服务参数保持原配置：

```bash
vllm serve <model> --compilation-config '{"compact_greedy":true,"sample_logits_cudagraph":true,"sample_logits_cudagraph_scope":"all_admitted"}'
```

| 配置 | 默认值 |
| --- | --- |
| `compact_greedy` | `false` |
| `sample_logits_cudagraph` | `false` |
| `sample_logits_cudagraph_scope` | `"decode"`，可显式选 `"all_admitted"` |
| `sample_logits_cudagraph_capture_sizes` | `null`，继承主干捕获行数集合；实际使用精确 key |
| `sample_logits_cudagraph_max_bytes` | 每 rank 64 MiB |

| 代码 | 职责 |
| --- | --- |
| `layers/output_head.py`、`output_head_discovery.py` | 公共完整头接口、自动证明、标准实现与特殊 adapter 后备。 |
| `layers/logits_processor.py` | 公共能力锚点；保留原完整 logits 和 `get_top_tokens` 数学。 |
| `layers/compact_greedy_provider.py` | Runner 到公共输出头的薄桥。 |
| `worker/compact_greedy_backport.py` | 冷态 TP 合同、共享请求准入缓存、typed 输出消费及权重生命周期。 |
| `worker/compact_greedy_graph.py`、`worker/gpu/sample_logits_graph.py` | 小图捕获/回放、scope、key、合同和所有权。 |
| `worker/gpu_model_runner.py`、`config/compilation.py` | V1 调用点和默认关闭的配置。 |

路径分别位于 `vllm/model_executor/`、`vllm/v1/`、`vllm/`；该方案不修改模型类。

## 验证与历史观测

### 本次修订的验证记录

撤销输入准备优化后，生产代码和测试与 compact＋小图提交 9ed30a23d 一致。

- CoreX Linux，CPython 3.11.6，隐藏 GPU。**57 项通过**，包含真实的双进程 Gloo 测试。
- Windows CPU 环境 **56 项通过**。双进程 Gloo 在 Linux 执行。
- 本轮尚无实卡性能复测。

Linux 验证覆盖以下四个测试文件。

```bash
.venv/bin/python -m pytest --confcutdir=tests/v1/worker -q \
  tests/v1/worker/test_output_head.py \
  tests/v1/worker/test_compact_greedy.py \
  tests/v1/worker/test_independent_head_graph.py \
  tests/v1/worker/test_compact_greedy_tp.py
```

### 用户设计文档中的历史三组观测

以下原值保留用于历史追溯。它们的原始报告、源码批次和完整运行设置尚未绑定；无法确定其中是否启用了现已撤销的输入准备优化或其它 HostOpt。行名仅复述当时文档标签，不能视为已经核实的单变量对照，也不能代表本次修订的性能。

| 历史标签 | H+G（s） | S（s） | 业务墙钟（s） | 输出吞吐（token/s） | TTFT（ms） | TPOT（ms） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线 | 3.497 | 35.054 | 38.559 | 331.95 | 215.469 | 21.713 |
| compact greedy | 3.746（+7.12%） | 34.344（−2.03%） | 38.098（−1.20%） | 335.97（+1.21%） | 215.334（−0.06%） | 21.429（−1.31%） |
| compact greedy + 小图 `all_admitted` | 3.318（−5.11%） | 34.777（−0.79%） | 38.103（−1.18%） | 335.93（+1.20%） | 215.703（+0.11%） | 21.430（−1.30%） |
| 加开小图的历史差额 | −11.41% | +1.26% | +0.01% | −0.01% | +0.17% | +0.005% |

百分比按历史文档原值保留，表内数字已舍入。因运行设置未知，以上差额不能作为 compact 或小图独立贡献的证明；不据此声称六对同向、显著性、严格非劣或本次修订仍有相同收益。

H+G 是完整 worker span 扣除已截获同步 API 时间 S 的 wall 残差，包含间隙，不等于纯 CPU 时间或设备 kernel 时间。H+G、S 和端到端应分别解释，不沿用其它批次的置信区间、源码哈希或同步等待归因。

## 修订记录

| 日期 | 修订内容 |
| --- | --- |
| 2026-12-09 | 补充文档摘要与适用读者。 |
