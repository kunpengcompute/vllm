# Release Notes

## Version Mapping

### Product Version Information

<a name="table62675726"></a>
<table><tbody><tr id="row41561572"><th class="firstcol" valign="top" width="42.17%" id="mcps1.1.3.1.1"><p id="p11044137"><a name="p11044137"></a><a name="p11044137"></a>Product Name</p>
</th>
<td class="cellrowborder" valign="top" width="57.830000000000005%" headers="mcps1.1.3.1.1 "><p id="p1597721693713"><a name="p1597721693713"></a><a name="p1597721693713"></a>Kunpeng BoostKit</p>
</td>
</tr>
<tr id="row41561572"><th class="firstcol" valign="top" width="42.17%" id="mcps1.1.3.1.1"><p id="p11044137"><a name="p11044137"></a><a name="p11044137"></a>Product Version</p>
</th>
<td class="cellrowborder" valign="top" width="57.830000000000005%" headers="mcps1.1.3.1.1 "><p id="p1597721693713"><a name="p1597721693713"></a><a name="p1597721693713"></a>26.1.RC1</p>
</td>
</tr>
<tr id="row1930811171892"><th class="firstcol" valign="top" width="42.17%" id="mcps1.1.3.3.1"><p id="p2030912172097"><a name="p2030912172097"></a><a name="p2030912172097"></a>Software Name</p>
</th>
<td class="cellrowborder" valign="top" width="57.830000000000005%" headers="mcps1.1.3.3.1 "><p id="p1730912179911"><a name="p1730912179911"></a><a name="p1730912179911"></a>vLLM-ops</p>
</td>
</tr>
<tr id="row5497143514612"><th class="firstcol" valign="top" width="42.17%" id="mcps1.1.3.4.1"><p id="p162251517551"><a name="p162251517551"></a><a name="p162251517551"></a>Software Package Version</p>
</th>
<td class="cellrowborder" valign="top" width="57.830000000000005%" headers="mcps1.1.3.4.1 "><p id="p6225131165519"><a name="p6225131165519"></a><a name="p6225131165519"></a>V1.1.0</p>
</td>
</tr>
</tbody>
</table>

### OS, Compiler, and CPU

|  OS| CPU | vLLM| vLLM-metax|
| ------------ | ------------ |------------ |------------ |
| openEuler 24.03 LTS SP1| New Kunpeng 920 processor model|0.11.0 |0.11.0-dev |
| openEuler 24.03 LTS SP1| Kunpeng 950 / 920B Pro processors|0.28.0 | N/A |

## V1.0.0

### Change Description

vLLM-ops is a performance improvement patch repository for large language model (LLM) inference based on the new Kunpeng 920 processor model and MetaX C500. It uses Python code optimization on the CPU side to reduce data transmission between the CPU and GPU, and OS-side optimization to improve throughput. This version works with vLLM 0.11.0 and MetaX vLLM-metax 0.11.0-dev, and is compatible with openEuler 24.03 LTS SP1. This is the first release with no upgrade risks.

New: vLLM-ops inference performance optimization (CPU-side Python code optimization, reduced CPU-GPU data transmission, and OS-side tuning) to improve inference throughput.

### Resolved Issues

None

### Known Issues

None

## V1.1.0

### Change Description

vLLM-ops provides DeepSeek V4 pure-CPU Prefill inference optimization for Kunpeng 950 / 920B Pro processors. This version works with the community vLLM 0.28.0 and is compatible with openEuler 24.03 LTS SP1. Compared with V1.0.0, it is a new patch collection with no upgrade risks.

New: DeepSeek V4 CPU pure-CPU Prefill optimization patch collection (vLLM 0.28.0), covering both BF16 and W8A8 (INT8) precision paths, including platform and model paths, MoE/quantization integration, NUMA binding and routing scheduling optimization, startup/acceptance scripts, tuning profiles, and test cases. For details, see "DeepSeek V4 CPU Prefill Optimization Description".

### Resolved Issues

None

### Known Issues

None

## Related Documentation

### V1.0.0 Documentation

| Document| Description| Delivery Mode|
| ------------ | ------------ | ---|
| Release Notes| Provides basic information and feature updates of each vLLM-ops version.| Open-source repository|
| User Guide|Provides vLLM-ops optimization usage description.| Open-source repository|
| Feature Description| Provides vLLM-ops optimization description.| Open-source repository|

### V1.1.0 Documentation

| Document| Description| Delivery Mode|
| ------------ | ------------ | ---|
| Release Notes| Provides basic information and feature updates of each vLLM-ops version.| Open-source repository|
| User Guide|Provides vLLM-ops optimization usage description.| Open-source repository|
| Feature Description| Provides vLLM-ops optimization description.| Open-source repository|
| Optimization Description| Provides the usage and verification description of the DeepSeek V4 CPU Prefill optimization patches.| Open-source repository|

### Obtaining Documentation

Visit the [open-source repository](https://gitcode.com/boostkit/vllm-ops) to view or download related documents.

## Revision Record

|Document Version| Release Date | Description |
|----------| ---------- | ---------------- |
|01| 2026-06-30 | First official release. |
|02| 2026-11-18 | Added the V1.1.0 version description and the DeepSeek V4 CPU pure-CPU Prefill optimization patch collection information. |
