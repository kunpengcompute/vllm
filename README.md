# vLLM-ops介绍

本文档介绍vLLM-ops，针对社区版vLLM 0.11.0及沐曦版vLLM-metax 0.11.0-dev提供优化补丁合集，通过CPU侧Python代码优化、减少CPU与GPU间数据传输、OS侧调优等手段提升推理吞吐，适用于需要在鲲鹏920新型号处理器上优化vLLM推理性能的用户。

## 最新消息

- [2026.06.30]：面向鲲鹏920新型号处理器，发布针对社区版vLLM 0.11.0及沐曦版vLLM-metax 0.11.0-dev的优化补丁合集。

## 项目介绍

vLLM-ops面向以鲲鹏920新型号处理器作为机头、搭载沐曦曦云C500 GPU的部署场景进行推理性能提升，采用了CPU侧Python代码优化、减少CPU和GPU之间数据传输、OS侧调优等手段提升吞吐，并提供针对社区版vLLM 0.11.0及沐曦版vLLM-metax 0.11.0-dev的优化补丁合集。

## 目录结构

```text
vllm-ops/
├── patch                                                                     # 补丁文件目录               
│   ├── 0001-vllm_0.11.0-optimize-schedular.patch                             # 调度器优化。用于缓存频繁访问的属性、简化循环和请求状态更新。主要作用于调度和输出处理阶段。
│   ├── 0002-vllm_0.11.0-optimize-sched_yield_on_arm.patch                    # ARM线程角度。使用time.sleep(1e-5)替代sched_yield()。主要作用于框架调度阶段。
│   ├── 0003-vllm_0.11.0-optimize-JIT.patch                                   # 使用Numba JIT加速KV Cache SLot Mapping。主要用于Prefill输入准备阶段。
│   ├── 0004-vllm_0.11.0-optimize-batch_update_np_array.patch                 # 批量更新与异步处理NumPy批量更新、减少GPU-CPU同步、异步更新Token状态。主要用于Decode后处理阶段。
│   ├── 0005-vllm_0.11.0-refactor-extract_all_gather_for_cuda_graph.patch     # 多卡通信优化。拆分AllGather，为Inductor算子融合提供机会。主要用于GPU多卡计算阶段。
│   ├── 0006-vllm_0.11.0-optimize-reduce_numpy_split_operations.patch         # NumPy操作优化。用索引切片循环替代np.array_split。主要用于异步输出处理。
│   └── 0007-vllm_metax_0.11.0-dev-move_compute_to_gpu.patch                  # GPU计算迁移。将FlashAttention中序列长度的累计计算保留在GPU，避免D2H同步。主要用于Attention计算阶段。
├── docs
|   └── zh                                                                    # 中文文档目录
│      ├── feature_introduction.md                                            # 特性说明文档
│      ├── menu_vllm_ops.md                                                   # 文档指南
│      ├── release_notes.md                                                   # 每个发布版本的基础信息和特性更新信息
│      └── user_guide.md                                                      # 用户指南
├── LICENSE                                                                   # 开源许可证文件
├── CC-BY                                                                     # 开源文档许可证文件
└── README.md                                                                 # 项目说明文档
```

## 版本说明

vLLM-ops本身的版本说明，具体请参见《[版本说明书](./docs/zh/release_notes.md)》。

## 学习文档

|  资源名称 |资源简介   |
| ------------ | ------------ |
| [版本说明书](./docs/zh/release_notes.md)  | 提供vLLM-ops每个发布版本的基础信息和特性更新信息。  |
|  [特性介绍](./docs/zh/feature_introduction.md) |  提供vLLM-ops优化说明。 |
|  [用户指南](./docs/zh/user_guide.md) |  提供vLLM-ops优化使用说明。 |

## 贡献声明

欢迎大家为社区做贡献，如果使用过程中有任何问题/建议，或者需要反馈特性需求和bug报告，可以提交issues联系我们，具体贡献方法可参考[贡献指南](https://gitcode.com/boostkit/community/blob/master/docs/contributor/contributing.md)。同时也欢迎大家在[讨论专区](https://gitcode.com/boostkit/community/discussions)展开讨论交流。感谢您的支持。

## 免责声明

此代码仓计划参与vLLM和vLLM-metax开源组件，编码风格遵照原生开源软件，继承原生开源软件安全设计，不破坏原生开源软件设计及编码风格和方式，软件的任何漏洞与安全问题，均由相应的上游社区根据其漏洞和安全响应机制解决。请密切关注上游社区发布的通知和版本更新。鲲鹏计算社区对软件的漏洞及安全问题不承担任何责任。

## 许可证书

本项目采用Apache License 2.0，详见[LICENSE](./LICENSE)文件。
本项目文档适用CC-BY 4.0许可证，具体请参见[LICENSE](./docs/LICENSE)文件。

## 致谢

感谢来自社区的每一个PR，欢迎贡献vLLM-ops！

## 修订记录

|文档版本| 发布日期   | 修改说明         |
|----------| ---------- | ---------------- |
|01| 2026-06-30 | 第一次正式发布。 |
