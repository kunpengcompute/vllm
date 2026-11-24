# DeepSeek V4 CPU Prefill优化介绍

本文档介绍DeepSeek V4纯CPU Prefill优化补丁合集（vLLM 0.28.0），覆盖BF16与W8A8（INT8）两条精度路径，适用于需要在950 / 920B Pro服务器上部署DeepSeek V4纯CPU推理的用户。

## 最新消息

- [2026-11-18]：发布DeepSeek V4纯CPU Prefill优化补丁合集（vLLM 0.28.0），详见[《优化说明》](./docs/zh/dsv4_cpu_prefill_opt.md)。

## 项目介绍

本项目面向950 / 920B Pro服务器，基于社区版vLLM 0.28.0提供DeepSeek V4（DeepSeek-V4-Flash / Pro）模型纯CPU Prefill推理优化。优化内容包括平台与模型执行路径、MoE量化集成、NUMA绑核与路由调度等，覆盖BF16与W8A8（INT8）两条精度路径，用于提升Prefill吞吐。补丁的使用与验证方法详见[《优化说明》](./docs/zh/dsv4_cpu_prefill_opt.md)。

## 目录结构

```text
vllm/
├── patch                                                                    # 补丁文件目录
│   ├── 0008-vllm_0.28.0-dsv4-cpu-platform-and-model.patch                 # DeepSeek V4 CPU 平台与模型路径
│   ├── 0009-vllm_0.28.0-dsv4-cpu-moe-integration.patch                    # DeepSeek V4 CPU MoE/量化集成
│   ├── 0010-vllm_0.28.0-dsv4-cpu-tests.patch                              # DeepSeek V4 CPU 测试
│   ├── 0011-vllm_0.28.0-dsv4-cpu-scripts-and-tools.patch                  # DeepSeek V4 CPU 启动/验收/性能脚本
│   ├── 0012-vllm_0.28.0-dsv4-cpu-benchmarks-profiles-configs.patch        # DeepSeek V4 CPU profile/配置
│   └── 0013-vllm_0.28.0-dsv4-cpu-docs.patch                               # DeepSeek V4 CPU 设计与验证文档
├── docs
│   └── zh                                                                   # 中文文档目录
│       ├── dsv4_cpu_prefill_opt.md                                         # DeepSeek V4 CPU Prefill 优化说明
│       ├── menu_vllm.md                                                     # 文档指南
│       └── release_notes.md                                                # 每个发布版本的基础信息和特性更新信息
├── LICENSE                                                                  # 开源许可证文件
├── CC-BY                                                                    # 开源文档许可证文件
└── README.md                                                                # 项目说明文档
```

## 版本说明

本补丁合集的版本说明，具体请参见[《版本说明书》](./docs/zh/release_notes.md)。

## 学习文档

|  资源名称 |资源简介   |
| ------------ | ------------ |
|  [《版本说明书》](./docs/zh/release_notes.md)  | 提供每个发布版本的基础信息和特性更新信息。  |
|  [《优化说明》](./docs/zh/dsv4_cpu_prefill_opt.md) |  提供DeepSeek V4 CPU Prefill优化补丁的使用与验证说明。 |

## 贡献声明

欢迎大家为社区做贡献，如果使用过程中有任何问题/建议，或者需要反馈特性需求和bug报告，可以提交issues联系我们，具体贡献方法可参考[贡献指南](https://gitcode.com/boostkit/community/blob/master/docs/contributor/contributing.md)。同时也欢迎大家在[讨论专区](https://gitcode.com/boostkit/community/discussions)展开讨论交流。感谢您的支持。

## 许可证书

本项目采用Apache License 2.0，详见[LICENSE](./LICENSE)文件。
本项目文档适用CC-BY 4.0许可证，具体请参见[LICENSE](./docs/LICENSE)文件。

## 修订记录

|文档版本| 发布日期   | 修改说明         |
|----------| ---------- | ---------------- |
|01| 2026-11-18 | 第一次正式发布。 |
