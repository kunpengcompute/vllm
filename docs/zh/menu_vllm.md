# DSA KV 卸载文档导航

[项目介绍](../../README.md) · [特性介绍](./feature_introduction.md) · [版本说明书](./release_notes.md) · [使用指南](./user_guide.md) · [English](../en/menu_vllm.md)

| 任务 | 阅读章节 |
| --- | --- |
| 了解主机内存和卡上显存分别保存哪些 KV | [工作原理](./feature_introduction.md#工作原理) |
| 区分 LIDU、LIFetch 和 LIFetchV2 | [KVIP 算子补丁](./feature_introduction.md#kvip-算子补丁) |
| 确认框架版本、模型规格和内存预算 | [版本配套说明](./release_notes.md#版本配套说明)和[约束与限制](./feature_introduction.md#约束与限制) |
| 准备环境，应用两组补丁，选择 128 或 256 专家权重并启动服务 | [安装指南](./user_guide.md#环境准备)和[安装与启动](./user_guide.md#安装与启动) |
| 检查八卡响应、融合拆层、DDR 回取和 MTP3 计数 | [验证特性](./user_guide.md#验证特性) |
| 调整热区大小，对比分步取数和融合取数 | [配置参数](./user_guide.md#配置参数)和[调优建议](./user_guide.md#调优建议) |
| 排查回取计数为零或 KVAF 加载路径异常 | [常见问题](./user_guide.md#常见问题) |
