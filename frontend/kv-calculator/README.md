# KV Cache 容量计算器（昇腾 NPU）

打开 `index.html` 即可使用。页面无构建依赖，首次获取模型配置和 safetensors 权重头需要访问 ModelScope。计算引擎及回归测试可在本地离线运行。

- 嵌入：`/kv-calculator/?embed=1&theme=light|dark`
- 助手：`frontend/query/kv_calculator.js` → `PA.query.get('memory')`（`get_context` / `estimate` / `apply`）
- 联动：父页 `postMessage({ type: 'pae-memory-init', action: 'refresh'|'cleared', …Profiling 非日志字段 })`，页内 `refreshPrefill` 预填表单
- **数据来源标注**：「选择模型」下一行状态 chips——挂载服务化日志或 Profiling 时显示对应来源，未挂载时显示 `模型参考默认`；只用于说明参数从哪来

日志和 Profiling 仅预填表单。同一配置的容量计算不读取日志里的实测显存或并发。

## 配置与权重

- 当前目录覆盖 85 个模型和 186 个权重仓库。依次选择厂商、模型和仓库。结构字段优先取当前仓库的 `config.json`，缺项使用对应变体快照和内置模型补全。切换仓库时重新读取投机解码能力、上下文长度和张量清单。
- 页面根据仓库确定量化与专家精度。助手的 `estimate` 只读，无法用同一份权重试算另一种权重量化。用 `apply` 选择对应仓库，等待权重就绪后再估算。改 KV 精度使用 `kv_cache_dtype`。
- 权重读取使用 Range 请求，检查索引、dtype、形状、偏移及重复和缺失张量。按张量实际存储字节切分，包含量化辅助张量。稠密层按 TP、路由专家按 EP，复制项按全量，CPU offload 项不计入设备显存。普通 GQA 的独立 K/V 投影除以 `min(TP, KV 头数)`，融合 QKV 逐部分计入。MLA、DSA CP 和线性注意力使用各自的规则。
- PP 默认按层分区。缓存有张量清单时按层、嵌入、输出和 draft 归属计算各级权重。也可直接传 `pp_stage_weights_gb` 指定各级每 rank 的 GiB。只有总权重时按结构估算，来源见 `runtime_meta.stage_weight_source`。
- DP × TP × PP 应等于卡数 × 每卡 die 数。A3 每卡两个 die。显式指定的 EP 必须整除 DP × TP。Q 头必须能按 TP 均分，普通 KV 头数与 TP 至少有一方能整除另一方。
- 请求长度包含模板增量、输入和输出。固定 `max_model_len` 超限会报错。传入 -1 时在模型上下文内寻找各级均可启动且能容纳当前请求的最大长度。

- **请求方式 / thinking**:两下拉合成模板 token 增量(只对 DSV4 模板成立)
  - 请求方式 `chat` + thinking `开`:`/v1/chat/completions` 默认行为,`+83` token = 1 BOS + 79 提示词 + 3 特殊 token
  - 请求方式 `chat` + thinking `关`:`enable_thinking=false`,只加 BOS + 两个角色标记 + `</think>`,`+4` token
  - 请求方式 `非 chat`:`/v1/completions`,不走模板,`+0`(此时 thinking 下拉自动置灰)
- 界面通过 MTP 选项开启投机解码。DSpark 仓库使用对应的 draft 层和槽位规则。`num_speculative_tokens` 是投机 token 数，draft 层数来自仓库结构。关闭投机解码后不计入对应权重。

## GLM-5.3-Flash

在 GLM 下选择 `GLM-5.3-Flash`。查询接口也识别 `glm5.3-flash`。图文请求在输入长度中填写文字和图像 token 总数，例如 4,096 加 1,024 填 5,120。视觉塔权重和激活另计，PP 只在首级计入。估算沿用按结构计算的视觉激活峰值，不根据图片尺寸自动换算。

| `weight_repo` | 分片 | 默认 KV 精度 |
| --- | ---: | --- |
| `Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8` | 79 | 950DT 使用 FP8，其余 auto |
| `Eco-Tech/GLM-5.3-Flash-w8a8` | 85 | A3 使用 INT8，其余 auto |
| `ZhipuAI/GLM-5.3-Flash` | 62 | auto |
| `ZhipuAI/GLM-5.3-Flash-BF16` | 120 | auto |

页面初选 950DT 和 W8A8-MXFP8。默认值参考 [vLLM-Ascend 部署示例](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.3-Flash.html)。手动选择的精度包括显式 `auto` 会保留到切换模型。两种 Eco-Tech 仓库共用量化分类 `w8a8`，切换请向 `apply` 传入完整的 `weight_repo`。其他组合用于容量估算，未验证算子或整机部署可用性。

四个仓库的索引和分片头已核对。W8A8 的张量偏移合计 331,637,823,356 B，比索引的 `total_size` 多 32 MiB，差额与独立的 `rot.weight` 大小相同。主干视觉投影已融合旋转，仅草稿路径计入该张量。磁盘合计和运行时驻留分开统计，后者考虑 KDA 卷积、FP32 参数以及索引投影加载后的精度。

主干有 34 层 KDA 和 11 层稀疏 MLA。KDA 按连续层数分为 12、11、11 层三组。MLA 和四倍压缩的 BF16 索引使用同一块表，尾部每请求另留一个私有块。按同池 MTP 估算，开启 1 至 7 个推测 token 时只增加一层 MLA 和索引，PP 时仅末级增加。前缀缓存开启时按 align 预留准入空间，每组 KDA 保守预留一个额外块，常驻按 1 加推测 token 数计算。未启用额外的预填充检查点。

TP8、无 MTP、20 GiB 手工池下，BF16 的有效块长为 640，每块 8,314,880 B，共 2,582 块。8 位 KV 的有效块长为 1,152，每块 8,110,080 B，共 2,647 块。两者都包含一个系统保留块。可运行 `node ../../test/kv-calculator/glm5_next.cjs` 单独核对。

## 每 rank 显存

以 GiB（2^30 字节）为单位。自动预算按下式计算。

```text
预算 = (HBM − OS 预留) × gpu_memory_utilization − 权重 − 激活峰值 − non_torch
物理余量 = HBM − OS 预留 − 权重 − 激活峰值 − non_torch − 图捕获 − 已分配池
```

- `non_torch` 包含 HCCL 和 CANN 等。MoE 的 MC2 缓冲深度固定按 64 估算，随模型维度与拓扑计算字节数。激活、通信、图捕获及系统预留存在估算误差。
- 负预算保留在 `runtime_meta.auto_budget_gib`，可分配池下限为零。手工池 `kv_cache_memory_gb` 覆盖规划预算。Step-5 默认非共享，自动池按物理步长折算，手工池直接用于规划。V2 runner 不会自动启用共享。确认运行时支持时才传 `shared_kv_backing: true`。
- `planner_bytes` 为规划预算，`allocated_bytes` 为块数乘物理步长。PP 对各级块数取最小值后重算各级容量。`pp_pool_binding_stage` 表示限制块数的级，`pp_binding_stage` 表示限制等效 token 容量的级。每级结果保留在 `pp_stages`。
- 显存构成只计一次物理池。P 驻留与 D 峰值是池内单请求占用。每 rank 页字节按 `bytes_per_block / block_size` 展示。混合层、压缩层和索引可能有不同页宽或固定状态，不能直接用模型逻辑字节乘 token 数代替实际分配。
- `runtime_meta.feasibility` 给出 `physical_fit`、`startup_fit`、`headroom_gib` 和失败原因。不可行时，返回的容量仅供理论试算。

## 显存最大并发

普通全注意力、线性混合、滑窗混合、GLM-5.3-Flash、V4 压缩和 V4.1 跨层共享分别确定块布局。扣除一个保留块和共享前缀后，设可用块数为 U，新请求额外准入块数为 A，每请求私有持有块数为 H。每个 DP 副本取同时满足下式的最大正整数 C，再乘以副本数。

```text
C × H ≤ U
(C − 1) × H + A ≤ U
```

无解返回 0。H 为 0 且准入成功时返回 `null`，表示显存没有有限上限。`max_num_seqs` 仅保留兼容元数据，对预算与并发均无影响。单步 token 预算影响分块和峰值，不直接限制驻留请求数。

| 结果 | 准入与持有口径 |
| --- | --- |
| P 节点 | 预填充准入和多 chunk 峰值，待传输驻留量 |
| D 节点 | 远端接收准入，固定输入下连续解码全程峰值 |
| 混部 | 本地准入和解码全程峰值，默认前缀命中率为 0 |

P、D 独立部署时各看对应容量，不能相加。混部读取 `max_concurrency_memory`。滑窗旧块回收会造成占用起伏，最长安全解码长度检查整个过程。投机槽位受最大长度限制。容量估算不预测吞吐量和延迟。

## 验证

在本目录用 Node.js 18 或更新版本执行。

```sh
npm test
node ../../test/kv-calculator/capacity.cjs
node ../../test/kv-calculator/golden.mjs --src /path/to/kv-cache-analyse
```

第一条运行全部离线测试，第二条单独运行容量与边界验证。第三条可选，用源项目直接对拍。默认 golden 使用 `test/kv-calculator/fixtures/golden.json`，按原有排除列表保留同版本 Python 快照中参与对拍的字段。已知超长的 GLM-5.2 样例验证拒绝超限。

统一算例使用固定权重或固定池，对照独立公式、逐 token 枚举、C 与 C+1 边界、四种设备及同步和异步模式。目录配置覆盖不代表逐仓验证了真实权重。

## 目录结构

```
index.html            入口(经典 script 引入,无模块/无 CDN)
assets/style.css      主题(浅/深双模式,CSS 变量)
js/engine/            计算引擎(与 Python 逐函数对译,零 DOM,Node 可 require)
js/models.js          内置模型库(与 visualizer_catalog.js / catalog.js 合并)
js/views/             KPI / 瀑布图 / 并发曲线 / 组合表 / 结构分解
js/app.js             表单编排(级联选择/重算)
../../test/kv-calculator/  自动化测试套件(capacity / glm5_next / golden / v4_formula / checkpoint / unit / ep_sync_sim / regression / catalog_audit / formula_verify / pa_memory_api)
```

## 维护纪律

- **改任何公式 → 必须重跑 `node ../../test/kv-calculator/golden.mjs`**(对拍即 golden 回归)
- 引擎输出 JSON 保持 Python 的 snake_case 字段名(对拍零转换);只有 UI 层用驼峰
- 图表配色/规范遵循 dataviz 方法(slot1 蓝 #2a78d6/#3987e5,扣减项 muted,数值标签用文本色)
