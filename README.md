# vLLM-ops介绍

## 最新消息

- [2026.12.30]：面向鲲鹏920新型号处理器，发布针对社区版vLLM 0.23.0及天数CoreX 5.0.0 vLLM 0.23的优化补丁合集。

## 项目介绍

vLLM-ops 是面向鲲鹏920新型号处理器作为机头并搭载天数天垓150 GPU的 vLLM 性能优化补丁与配套文档集合，采用了鲲鹏亲和性绑核、vLLM host 侧优化、ILU Attention 元数据主机侧快路径、Compact Greedy 与独立输出头小图、CPython 特定工作负载 PGO + LTO、mimalloc 内存分配器调优、代码段透明大页等手段。本项目针对社区版 vLLM 0.23.0 及天数 CoreX 5.0.0 vLLM 0.23 输出优化补丁与配套文档。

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
│       ├── menu.md
│       ├── feature_introduction.md
│       ├── release_notes.md
│       ├── quick_start.md
│       ├── installation_guide.md
│       └── faq.md
├── CC-BY
├── LICENSE
└── README.md
```

## 学习文档

| 资源名称 | 资源简介 |
| --- | --- |
| [vLLM 0.23.0 CoreX CPU 优化文档清单](./docs/zh/menu.md) | 特性介绍、版本说明书、快速入门、安装指南的统一入口。 |
| [特性介绍](./docs/zh/feature_introduction.md) | 七项优化特性的基本概念、软件架构、规格、应用场景与原理描述。 |
| [版本说明书](./docs/zh/release_notes.md) | 版本配套信息、兼容性说明、使用注意事项与特性变更信息。 |
| [快速入门](./docs/zh/quick_start.md) | 补丁应用、服务启动与优化特性验证的快速操作指导。 |
| [安装指南](./docs/zh/installation_guide.md) | 环境准备、补丁安装、组件构建、验证与卸载的完整操作指导。 |
| [常见问题](./docs/zh/faq.md) | 汇总安装、部署和使用过程中的高频问题与解答。 |

## 贡献声明

欢迎大家为社区做贡献，如果使用过程中有任何问题/建议，或者需要反馈特性需求和bug报告，可以提交issues联系我们，具体贡献方法可参考[这里](https://gitcode.com/boostkit/community/blob/master/docs/contributor/contributing.md)。同时也欢迎大家在[讨论专区](https://gitcode.com/boostkit/community/discussions)展开讨论交流。感谢您的支持。

## 免责声明

此代码仓计划参与vLLM开源组件，编码风格遵照原生开源软件，继承原生开源软件安全设计，不破坏原生开源软件设计及编码风格和方式，软件的任何漏洞与安全问题，均由相应的上游社区根据其漏洞和安全响应机制解决。请密切关注上游社区发布的通知和版本更新。鲲鹏计算社区对软件的漏洞及安全问题不承担任何责任。

## 许可证书

本项目采用Apache License 2.0，详见[LICENSE](./LICENSE)文件。
本项目文档适用CC-BY 4.0许可证，具体请参见[LICENSE](./docs/LICENSE)文件。

## 致谢

感谢来自社区的每一个PR，欢迎贡献vLLM！
