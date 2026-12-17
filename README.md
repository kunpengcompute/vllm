# vLLM-ops介绍

## 最新消息

- [2026.12.30]：面向鲲鹏920新型号处理器，发布针对社区版vLLM 0.23.0及天数CoreX 5.0.0 vLLM 0.23的优化补丁合集。

## 项目介绍

vLLM 是面向鲲鹏920新型号处理器作为机头并搭载天数天垓150 GPU时进行的推理性能提升，采用了鲲鹏亲和性绑核、vLLM host 侧优化、ILU Attention 元数据主机侧快路径、Compact Greedy 与独立输出头小图、CPython 特定工作负载 PGO + LTO、mimalloc 内存分配器调优、代码段透明大页等手段。本项目针对社区版 vLLM 0.23.0 及天数 CoreX 5.0.0 vLLM 0.23 输出优化补丁与配套文档。

## 目录结构

```text
vllm/
├── patch
│   ├── 0001-vllm_0.23.0-optimize-host-paths.patch
│   ├── 0002-vllm_0.23.0-optimize-corex-ilu-metadata.patch
│   ├── 0003-vllm_0.23.0-optimize-compact-greedy-head-graph.patch
│   ├── 0004-vllm_0.23.0-add-kpaffinity-foundation.patch
│   ├── 0005-vllm_0.23.0-add-kpaffinity-integration.patch
│   └── 0006-vllm_0.23.0-add-kpaffinity-tests.patch
├── docs
│   ├── LICENSE
│   └── zh
│       └── cpu-tuning
│           ├── README.md
│           ├── compact_greedy_token_graph.md
│           ├── host_opt_design.md
│           ├── host_opt_usage.md
│           ├── hugetext.md
│           ├── ilu_metadata.md
│           ├── ilu_metadata_usage.md
│           ├── mimalloc.md
│           └── pgo_lto.md
├── CC-BY
├── LICENSE
└── README.md
```

## 学习文档

| 资源名称 | 资源简介 |
| --- | --- |
| [vLLM 0.23.0 CoreX CPU 优化转测指南](./docs/zh/cpu-tuning/README.md) | 补丁索引、应用步骤、配置验证与各项优化文档入口。 |
| [CPython 特定工作负载 PGO + LTO](./docs/zh/cpu-tuning/pgo_lto.md) | CPython 基于实际 vLLM 推理负载的 PGO + LTO 构建与验证。 |
| [mimalloc 内存分配器调优](./docs/zh/cpu-tuning/mimalloc.md) | mimalloc 的构建、使能与验证。 |
| [代码段透明大页（hugetext）](./docs/zh/cpu-tuning/hugetext.md) | 代码段透明大页的原理、使能与验证。 |

## 贡献声明

欢迎大家为社区做贡献，如果使用过程中有任何问题/建议，或者需要反馈特性需求和bug报告，可以提交issues联系我们，具体贡献方法可参考[这里](https://gitcode.com/boostkit/community/blob/master/docs/contributor/contributing.md)。同时也欢迎大家在[讨论专区](https://gitcode.com/boostkit/community/discussions)展开讨论交流。感谢您的支持。

## 免责声明

此代码仓计划参与vLLM开源组件，编码风格遵照原生开源软件，继承原生开源软件安全设计，不破坏原生开源软件设计及编码风格和方式，软件的任何漏洞与安全问题，均由相应的上游社区根据其漏洞和安全响应机制解决。请密切关注上游社区发布的通知和版本更新。鲲鹏计算社区对软件的漏洞及安全问题不承担任何责任。

## 许可证书

本项目采用Apache License 2.0，详见[LICENSE](./LICENSE)文件。
本项目文档适用CC-BY 4.0许可证，具体请参见[LICENSE](./docs/LICENSE)文件。

## 致谢

感谢来自社区的每一个PR，欢迎贡献vLLM！
