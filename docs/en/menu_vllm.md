# DSA KV offload documentation index

[Project introduction](../../README_en.md) · [Feature introduction](./feature_introduction.md) · [Release notes](./release_notes.md) · [User guide](./user_guide.md) · [简体中文](../zh/menu_vllm.md)

| Task | Sections |
| --- | --- |
| Understand which KV entries reside in host and device memory | [How it works](./feature_introduction.md#how-it-works) |
| Compare LIDU, LIFetch and LIFetchV2 | [KVIP operator patches](./feature_introduction.md#kvip-operator-patches) |
| Check framework versions, model requirements and memory budgets | [Version mapping](./release_notes.md#version-mapping) and [Requirements and limitations](./feature_introduction.md#requirements-and-limitations) |
| Prepare the environment, apply both patch sets, select a 128- or 256-expert checkpoint and start the services | [Installation](./user_guide.md#environment-setup) and [Installation and startup](./user_guide.md#installation-and-startup) |
| Verify all eight workers, fused fetching, next-layer prefetch, DDR traffic and MTP3 counters | [Verification](./user_guide.md#verification) |
| Size the hot cache and compare sequential and fused fetching | [Configuration parameters](./user_guide.md#configuration-parameters) and [Tuning recommendations](./user_guide.md#tuning-recommendations) |
| Investigate zero fetch counts or KVAF import path issues | [Troubleshooting](./user_guide.md#troubleshooting) |
