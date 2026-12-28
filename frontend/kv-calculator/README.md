# KV Cache 容量计算器(昇腾 NPU)

类似 [kvcache.ai KV cache size calculator](https://kvcache.ai/tools/kv-cache-size-calculator/) 的纯静态网页工具,计算引擎移植自 [kv-cache-analyse](../kv-cache-analyse)(vLLM-Ascend 结构推导口径)。**零依赖、零构建、离线可用**——双击 `index.html` 即可运行。

- 嵌入：`/kv-calculator/?embed=1&theme=light|dark`
- 助手：`frontend/query/kv_calculator.js` → `PA.query.get('memory')`（`get_context` / `estimate` / `apply`）
- 联动：父页 `postMessage({ type: 'pae-memory-init', action: 'refresh'|'cleared', …Profiling 非日志字段 })`，页内 `refreshPrefill` 预填表单
- **数据来源标注**：「选择模型」下一行状态 chips——挂载服务化日志或 Profiling 时显示对应来源，未挂载时显示 `模型参考默认`；只用于说明参数从哪来
- **服务化日志 / Profiling 预填**：唯一作用是把日志里的参数（模型名、TP/DP/EP、mml/mns/mnbt/util/block_size/spec/async 等）填进表单当默认值
  - 模型名只在当前模型白名单内匹配（含去量化/MTP 后缀的模糊命中），未命中则保持当前选择并在提示行标警告
  - 日志里的显存实测字段（`kv_avail_gib` / `weights_gb` / `mem_lines` / `kv_tokens` 等）**不参与任何计算**；页面数字与不挂日志时完全一致（同一套预算链与 KPI）
- 数据桥：`PA.memory.apply(args)` 读取数据(显式参数 / Profiling 上下文)传输给计算器预填表单并执行 kvcache 分析,同步返回精简结果;`estimate` 只算不动表单
- 回归：`node test/kv-calculator/unit.mjs`（仓库根，不访问网络）

## 使用

```
直接双击 index.html(或拖入浏览器)。
无需任何服务器、无需联网、无需安装任何东西。
```

- **选择模型**:左栏「模型」= 厂商 → 「模型选择」= 模型 → 「权重」= 量化仓库
  - 模型目录完整移植自 [`Eco-Sphere/infer-memory-visualizer`](https://github.com/Eco-Sphere/infer-memory-visualizer)：**10 个厂商 / 60 个模型 / 96 个权重变体**（DeepSeek、GLM、Hy、InternVL、Kimi、Ling、MiniMax、Qwen、Ring、Step），数据由 `js/visualizer_catalog.js`（生成物）内置：config.json 来自 ModelScope `Eco-Tech/<repo>`，权重总量 = safetensors 文件大小之和
  - 与内置模型库同名的模型优先用内置（结构推导 / 实测校准）条目，只借用目录的权重变体；其余模型用目录 config 动态生成条目
  - 权重列显示 `owner/仓库名`：每个模型同时列出**原始权重**（`deepseek-ai/`、`Qwen/`、`moonshotai/` …）与 **Eco-Tech 量化权重**，与 infer-memory-visualizer 的权重列表一致；切换权重即切换后续所有计算所用的量化（FP8/FP4 仓库临时切到 950PR，换回时恢复原设备）
  - 权重总量按引擎自身的分片比例缩放每卡权重（已校准的 v4/v41 结构口径与日志锚点不覆盖）
  - `js/models.js` 里其余模型仍在；无目录时回退到原白名单（DeepSeek-V4 系列）
- **量化格式 / 专家量化不再手填**：由所选权重仓库决定——原始仓库读 `config.json` 的 `quantization_config`（DeepSeek V3/V4 系列为 fp8 + `expert_dtype` fp4；多数开源模型无量化配置 → bf16），Eco-Tech 量化仓库的 config 不带量化字段，按仓库名判定（w4a8 / w8a8 / fp4 …）。Eco-Tech 仓库不采信 config 里残留的 `expert_dtype`（例如 0731-w8a8 实际全量 W8A8_DYNAMIC），按仓库量化格式跟随；结果按 owner/repo 缓存，见 `js/repo_meta.js`
  - **设备门禁**：FP8 / FP4（含混合）仅 **950PR / 950DT** 支持；选 A2 / A3 时这三个选项自动置灰，当前值无效会回退到 `w8a8`（引擎侧也会抛错，避免 API 绕过）
  - **字节口径**：bf16 = 2、w8a8 / fp8 = 1、w4a8 / fp4 = 0.5（fp4 结构推导用 0.537 = 4bit + 1/32 scale + padding；引擎 API 仍兼容 `fp4+fp8` 的 0.5125 混合口径）
  - **权重表口径**：w8a8 / fp8 / w4a8 / fp4 / fp4+fp8 / bf16 **全部走同一套逐模块结构推导**（模块 / 计算式 / 全模型 B / 分片 / 每卡 B），不再有 marketed 回退表
- **DP>1 的并发口径**：`max_num_seqs` 是每个 DP engine 的槽位；`Max Concurrency`、`max_concurrency_memory`、前缀命中率曲线的 `effective_concurrency` 现在都按 `Σ DP` 展示（`kpi.js` 用 `effective_concurrency.max_num_seqs = mns × DP` 封顶）。DP=1 时数值不变。
- **表单分组**：模型配置 → 芯片设置（芯片选择 + 芯片显存，各占一半宽度）→ 并行策略 → 服务参数 → 负载参数 → 运行时。**芯片显存**默认取所选芯片的标称 HBM（A2/A3 64、950PR 128、950DT 96 GiB），切换芯片时自动跟随，也可手改后作为预算基数；运行时含 **KV Cache Memory(GiB)**、**ACLGraph 个数**（默认 5 张，`0.251 GiB ÷ 5 张 × 个数`，上游经验值 0.27 GB 折合 GiB）和 **CANN + PTA + 算子预估（GiB）**（默认 1），后两者直接进入显存构成的 non-torch 与 KV Cache Memory 预算链
- **KV Cache Memory(手动指定,GiB/卡)**:标签带 `(GiB)` 单位;填值后**跳过预算链**,每卡可用 KV 直接取该值(等价 vLLM 的 `--kv-cache-memory`);留空 = 按 `(HBM − OS) × util − 权重 − 激活 − non-torch` 推导。填值后 KV Cache Memory 面板改为「手动指定」口径
- **默认值**:`gpu_memory_utilization` 固定默认 **0.9**;`max_model_len` 默认取模型 config.json 的 **`max_position_embeddings`**(DSV4 系列 = 1,048,576),都可在表单里改
- **请求方式 / thinking**:两下拉合成模板 token 增量(只对 DSV4 模板成立)
  - 请求方式 `chat` + thinking `开`:`/v1/chat/completions` 默认行为,`+83` token = 1 BOS + 79 提示词 + 3 特殊 token
  - 请求方式 `chat` + thinking `关`:`enable_thinking=false`,只加 BOS + 两个角色标记 + `</think>`,`+4` token
  - 请求方式 `非 chat`:`/v1/completions`,不走模板,`+0`(此时 thinking 下拉自动置灰)
  - 增量加在「输入长度」上再送进引擎(每请求 blocks / steady 页数 / 并发都跟着变)。取值依据:在 vllm-ascend v0.30.0 + DeepSeek-V4 容器里渲染空内容得到的固定 token 数,与用户内容无关
  - UI 自己会把增量折算进 `input_len`;走引擎 API 时也可以传**原始** `input_len` + `chat_template`(`chat-thinking` = +83、`chat-no-thinking` = +4、`none` = 0),由引擎统一补。transient 的 `min(prompt, async_depth×mnbts)` 在 +83 后仍会被 `2×8192=16,384` 封顶,所以 T 不变;+83 只抬高稳态的 L′
- **spec 方式 / spec tokens**（同一行）：选项按权重里**实际有没有 draft 权重**动态给出——config 带 `num_nextn_predict_layers`（或 checkpoint 里出现 `mtp.*` / `shared_head` / `eh_proj` / 层号 ≥ 主干层数）才出现 `MTP`，没有 draft 权重时只能选`不开 spec`（DSpark 选项已下线，历史 DSpark 模型默认按 MTP 处理）；spec tokens 是**投机 token 数**（`num_speculative_tokens`）。选了 MTP / DSpark 后，权重分片表与引擎权重都**计入 draft 权重**（0731 DP1TP8：开 DSpark 每卡 42,039,531,520 B = 39.1524 GiB，关了 40,147,831,808 B = 37.3906 GiB）；DSpark 的 **draft 层数由 checkpoint 决定**（0731 = 3 层）
  - `不开 spec`：不发投机旗标，spec tokens 输入框置灰（值按 0 送引擎）；draft 层既不计权重也不建 KV
  - `MTP`：deploy config 输出 `--speculative-config '{"num_speculative_tokens": N, "method": "mtp"}'`
  - `DSpark`：deploy config 输出 `--speculative-config '{"method": "dspark", "num_speculative_tokens": N, "enforce_eager": true}'`（与官方 0731 脚本一致；`dspark_block_size` 是模型 config 字段，不是 CLI 参数）
- 选完模型自动填入参考部署默认(设备/长度/TP/launch 参数/spec 方式与 token 数),**改任意参数即重算**；DSA `sfa_c8` / `li_c8` 不再提供勾选框，固定跟随模型条目的参考默认；**NPU 卡数不再输入**，由并行策略推导：world = DP×TP，卡数 = world ÷ 每卡 die 数（A3 每卡 2 die），DP 缺省时按模型参考卡数反推；**EP 默认等于总卡数**：未被手动修改时随 TP/DP 自动跟随（`EP = DP×TP`），手动改过 EP 后不再自动跟随；导入并行参数未带 EP 时恢复自动，带 EP 则视为手动指定
- **DSA CP / 权重分片口径**：`DSA CP` 默认「开」= `wq_b` 走 ReplicatedLinear、TP 复制（DSV4 的 vLLM 默认）；选「关」= `wq_b` 走 ColumnParallel、按 TP 切分，权重分片表对应行显示 `÷TP(N)`，引擎侧 additional-config 用 `{"enable_dsa_cp": false}`。其余口径：`wq_a/wkv/router gate/compressor/indexer/shared experts` 恒复制（全量）；`wo_a/wo_b`、`embed`、`lm_head` 恒 ÷TP；`routed experts` ÷EP；MXFP4/MXFP8 的 MTP/DSpark 混合；DP 每组复制一整套（每卡不变，整机 ×DP）。权重分片表的「分片」列统一为 `全量` / `÷TP(N)` / `÷EP(N)`（host 侧为 `host（CPU offload）`），模块名带层数（如 `wq_a（43 层）`、`DSpark wq_b（3 层）`）。DeepSeek-V4.1-Flash-1017 走 `layout_v41`：`wq_b`/`wo_a`/`wo_b`、DSpark 的 `wq_b`/`wo_a`/`wo_b`、`embed` 按 TP 切；`wq_a`/`wkv`（`fused_wqa_wkv` 是 ReplicatedLinear/`disable_tp`）、`compressor`（同样 `disable_tp`）、`indexer`、`shared/gate/hc/norms` 复制；`routed experts` 与 `DSpark routed` ÷EP；`engram` 走 host（依据 vLLM `models/deepseek_v41/attention.py` 与 checkpoint header 逐模块字节）
- **逐模块权重（所有模型）**：`js/checkpoint.js` 用 infer-memory-visualizer 的取数方式读 ModelScope——`resolve/master/<file>` 直链开放 CORS 且支持 Range，先拉 `*.safetensors.index.json` 得到分片清单与 张量→分片 映射（index 与 optional 权重探测并行发出），每个分片**一次 Range 预取 64 KiB**（8 字节长度 + header JSON；header 超长时才补拉剩余部分），不下载权重本体；分片并发自适应 8→16（遇到 429/503/超时会减半降级）；张量按模块归类（量化辅助张量并入所属模块），全模型 B 是 checkpoint 真实字节（dtype 表含 `F8_E8M0`/`F4_E2M1` 等块级缩放，V4.1 官方 checkpoint 的专家/engram 缩放张量按 1 B/元素计入），分片规则：routed experts ÷EP、attention/dense/shared ÷TP、稠密模型 embed/lm_head ÷TP、MoE 复制、norm/router 复制，MTP 张量按 spec tokens 取舍。每卡列直接按 `全模型 B ÷ 分片数` 计算（不做任何归一化），合计就是各行之和；与 KPI/显存构成的结构口径可能相差 <0.2%（两者独立计算，未使用任何实测锚点）。计算公式统一写成「字节函数 + 数字」，每个 signature（权重 / weight_scale / weight_offset / scale）各占一行、量化辅助张量单独计算；分片列取 `全量` / `÷TP(N)` / `÷EP(N)` / `host（CPU offload）`：`int8_bytes(6144 × 16384) × num_hidden_layers(78) + 156 个辅助张量`、`int8_bytes(2048 × 6144) × draft_layers(1) × n_routed_experts(256)`（只出现在部分层的模块用 `layers(N)`，MTP 行用 `draft_layers(N)`）。加载过程中 hero 下方显示进度条，结果区（hero / KPI / 显存构成 / 并发 / KV 预估）**沿用完成后的同一套结构、数值全部为 0**（不再有独立占位表格），完成后恢复真实值并显示 ACTIVE MODEL `owner/repo`（链接到 ModelScope 仓库）。Engram 表（`engram.embed` 等）按 signature 拆行，标 `host（CPU offload）`、每卡 0，只计入全模型字节。读取完成前显示引擎分片的同构表，失败则保留该表
- **单卡显存构成（移植 infer-memory-visualizer）**：原工具口径是「权重(safetensors header)+KV 需求(tokens×并发)+激活+HCCL+ACLGraph+CANN+OS」，本页按 vLLM worker 记账修正——
  - 权重：按 vLLM-Ascend 并行类逐模块推导（MLA 投影/共享专家复制；原工具按通用规则把 attention ÷TP，DSV4 单卡偏低约 4 GiB）
  - KV + Index Cache：按 visualizer 口径（131,072 tokens × 8 并发，KV/Index 各按精度计字节；KV ÷TP、Index 单 K head 每 rank 复制）。**只对支持集合内的模型计算与展示**，集合外的模型整块删除（不计算、不出卡片/堆叠条/分步框）：
    - 支持集合与 [infer-memory-visualizer 的 KV_MODEL_ID](https://github.com/Eco-Sphere/infer-memory-visualizer) 对齐，另补上游漏配的 **GLM-5.3**（与 GLM-5.2 同为 MLA + DSA indexer）和本工具自带的 **DeepSeek-V4.1** 系列
    - 公式族：DSV4 `compress_ratios`（ratio∈{2,4} 的层挂 indexer）、MLA/DSA-MLA（`kv_lora_rank + qk_rope_head_dim`，full indexer 层单独算 Index Cache）、Qwen3.5/3.6 `linear_attention + full_attention`（只算 full 层）、full + sliding 混合、MiniMax MSA（全层 KV + sparse 层 index）、Step-5（对齐容量 + 滑窗 + FP8 summary）、standard GQA；分步框把 **KV Cache** 与 **Index Cache** 分开列公式
  - KV 容量 / 并发：主流程仍用 vLLM 块池（`num_gpu_blocks × 每 block 字节`），不是「tokens × 并发」的需求口径
  - 激活：用引擎校准值（原公式漏 attention workspace / draft）
  - 非 torch：用引擎值（已含 CANN/HCCL），HCCL 的 DP/TP/EP/MC2 公式作为参考明细，不重复计入合计
  - 二者差异示例（0731/TP8/EP8）：权重 39.15 vs 34.79 GiB、KV 13.34 vs 1.00 GiB（默认 TP8 时 K/V 被 ÷TP）、激活 1.45 vs 0.31 GiB
  - 面板末尾给出 **prefix cache = 0** 的最大并发：`1 + ⌊(num_gpu_blocks − 在飞瞬态块) ÷ 稳态块/请求⌋`（V4）/ `⌊num_gpu_blocks ÷ 每请求块数⌋`（legacy），并与 `max_num_seqs` 封顶
- **prefix caching**：表单不再提供开关，统一按**开启**计算（deploy config 输出 `--enable-prefix-caching`；服务化日志里的前缀缓存状态只作为信息，不再回填表单）
- **并行字段(TP/DP/EP)相互独立、无自动联动**:改任何一个都不反推其它字段（world 与卡数随三者推导）;EP 须整除 DP×TP，否则计算报错提醒。空值走引擎缺省:DP=1、EP=TP×DP;EP=0 表示不开专家并行（`enable_expert_parallel=false`，引擎侧按 TP 切分 `ep=TP`，权重分片里 routed 专家按 TP 切分，ACTIVE MODEL 的 EP size 显示 0、本地专家数 = `专家总数 ÷ TP`）。导入数据(Profiling/查询层)原样回填；只带卡数时会反推 DP = 卡数×die ÷ TP。表单不提供 PP（固定按 1 处理；引擎/API 仍支持显式 PP 输入）
- **config.json 来源**:无需手工上传——目录模型的 config 直接读 ModelScope 仓库（`<owner>/<repo>/config.json`，随权重仓库自动切换），内置模型用 `models.js` 里的官方 config
- **并行组合对比**:勾选 TP 候选(自动取 world_size 因子,A3 双 die 自动 ×2),逐组合全链路评估
- 主题:嵌入平台时跟随壳的深浅切换(iframe `?theme=` + `pae-theme` 消息),独立打开跟随系统(`data-theme="auto"`),页内不提供切换
- 「重置」:有工作台挂载的 Profiling 时回到挂载预填状态(模型/DP/TP/EP),否则回到当前模型的参考默认

## 结果视图

| 区块 | 内容 |
|---|---|
| KPI 计算器 | hero 卡展示 **Estimated KV Cache Memory**（每卡 KV Cache 预估），下方 KPI 为 KV Cache Size / Per Token Size / Max Concurrency（池 token 数 = 准入并发 × max_model_len，与 vLLM 日志同一口径）。每卡权重的明细保留在「权重分片」面板，KPI 不再单列 |
| MEMORY MAP 计算过程 | 「显存构成」= 堆叠条/图例 + 权重分片子方框（放在原来的权重占用位置，标题右侧显示每卡合计）+ 各分量逐个子方框（标题 + 数值 + 百分比 + **分步计算** ①②③，每步带代入值与中间结果）；总量显示在面板标题右侧。分量包括：权重占用、KV + Index Cache（仅支持集合内的模型）、激活占用、HCCL buffer、ACLGraph、CANN、Device OS |
| 显存组成卡片 | 与四个 KPI（KV Cache Memory → Max Concurrency）合并进同一个 4 列栅格，Max Concurrency 之后依次是 **权重占用 / KV + Index Cache（仅支持模型）/ 激活占用 / HCCL buffer / ACLGraph 占用 / CANN + PTA + 算子 / Device OS / 可容纳最长token** 卡片（前七项为 GiB + 占总量百分比；最后一项显示 tokens）；数值与「显存构成」方框、权重分片合计一致 |
| ACTIVE MODEL | 权重清单加载完成后显示 `ACTIVE MODEL owner/repo`（链接到 ModelScope 仓库）及其结构信息：**Hidden size / 层数 / 专家总数 / MoE / TopK 专家 / EP size / TP × DP / 本地专家数** |
| 权重分片 | 并入「显存构成（MEMORY MAP）」卡片：堆叠条 + 构成表（**权重占用 / KV + Index Cache / 激活占用 / HCCL buffer / ACLGraph / CANN + PTA / Device OS**，与 infer-memory-visualizer 同口径）+ 逐模块权重表（模块 / 计算公式 / 模块权重 / 分片 / 每卡权重）。逐模块表分 **Main weight**（主干）与 **Spec weight**（MTP / DSpark draft）两块，默认折叠、点击展开，各自显示每卡 / 全模型合计。所有模型统一从 ModelScope 读 checkpoint 的 safetensors header 汇总真实字节（见下）；读不到仓库/失败才回退引擎分片表。Engram（n-gram 条件记忆表）照常统计全模型字节，但标 `host（CPU offload）`、每卡显存 0 |
| KV Cache Memory 预估 | 显存构成环形图(扇区/图例 hover 双向联动，KV Cache Memory 为 slot1 蓝)+ 最大并发预估（参数表：KV Cache block数 / 每请求 decode 占用 block 数 / 每请求 prefill 占用 block 数 / KV Cache 限制最大并发 / 实际最大并发；无 `v4_layout` 的模型为 KV Cache block数 / 每请求占用 block 数 / KV Cache 限制最大并发 / 实际最大并发；DP>1 时 `blocks_fit_per_rank × DP` 与 `max_num_seqs` 取小）；表格后附 **可容纳最长token**：`min(num_blocks(N) × block_size(B), max_model_len(M))`；预算链以一整条公式展示：`KV Cache Memory = (hbm_memory(64 GiB) − device_os_reserved(4.25 GiB)) × gpu_memory_utilization(0.9) − weight_per_npu(39.15 GiB) − non_torch(2.4 GiB) − peak_activation(0.31 GiB) = 11.91 GiB`，其中 `non_torch(2.4 GiB) = hccl(1.15 GiB) + aclgraph(0.25 GiB) + cann(1 GiB)` + KV 预估明细 |
| 命中率×并发曲线 | 11 档前缀命中率扫描,hover 看共享前缀 blocks / 私有长度 / 每请求 blocks |
| 预估明细 | Per Token Size 预估（逐架构公式代入：V4 层元组页/GLM full+shared 页/GQA 公式，含 c8/页对齐口径） |

| 单卡显存构成 | 移植 `Eco-Sphere/infer-memory-visualizer` 的显存台账（权重 / KV + Index Cache / 激活 / HCCL / ACLGraph / CANN + PTA / Device OS）+ 合计占比，并附 **prefix cache = 0** 的最大并发推导（num_gpu_blocks、稳态+瞬态块、max_num_seqs 封顶）。KV + Index Cache 只对支持集合内的模型计算/展示，集合外模型整块移除 |

## 计算 JS 引擎 vs Python 引擎:golden 对拍

公式以 [kv-cache-analyse](../kv-cache-analyse) 的 Python 引擎为准,JS 为逐函数对译,**11 个 golden case + 7 个合成边界 case 逐字段位级对拍(strict 模式零容差)**,含 profile 中间层 fixture。对拍覆盖三个架构分支(V4 结构 / GLM-DSA 结构 / GQA 单常数)、A3 双 die、A5(950PR/DT)、A5+c8 拒绝路径、hybrid 缺维度回退、marketed fallback。

```bash
# 对拍 + 单测(需 Node ≥ 18;--src 指向源仓库)
node ../../test/kv-calculator/golden.mjs --src D:/work/auto_tune/kv-cache-analyse
node ../../test/kv-calculator/unit.mjs

# 一键
npm test
```

## 内置数据说明

`js/models.js`、`js/visualizer_catalog.js`、`js/engine/data.js`、`js/presets.js` 均已直接维护（不再依赖离线生成脚本）。

**模型默认值口径**:每个模型的参考默认(设备/长度/TP/launch 参数/spec/c8/prefix)取自其典型部署配置,选中模型即复现该参考部署的数字。

## 口径说明(摘要)

- HBM 按 GiB=2^30;预算名义链 `(npu_hbm − os_reserved) × gpu_memory_utilization`,按 die/rank 口径(A3 每卡 2 die)
- 可用 KV = vLLM 预算 − 权重/每rank − 峰值激活 − non-torch;per-rank,不 × TP(MLA 复制、GQA 按 kv_heads/tp 分片)
- 并发三口径:vLLM(admission)、typical(实际占用)、memory(保守下界);有效并发扫描不与 max_num_seqs 取 min(仅提示)
- **V4 层元组(含 DSpark)**:`num_layer_tuples = 主层桶 gcd + draft 层数`。gcd 只拿**主层**的 `compress_ratios` 算——checkpoint 尾部多出的 draft 行(ratio 0)若参与 gcd，0731 的 22 会被推到 23，层元组 25 就错算成 24(pool 每 block 少 1/25、num_blocks 多 4%)。draft 层数 = `compress_ratios.length − num_hidden_layers`(普通 MTP 1 条、0731 DSpark 3 条)，spec 关闭时为 0
- **DSpark 权重**:draft 复用 target 层(`dspark_target_layer_ids`)的 MoE，新增的是 1 个 MTP 整层 + 3 层 attention(复制)+ `main_proj`(复制、量化)+ markov head(`markov_w1` BF16 / `markov_w2` 量化，**不切 TP**)+ 独立 embed/lm_head(÷TP)
- **V4 稳态(源码口径)**:逐组 `held = cdiv(L + 2·spec, bs) − ⌊(L − f − window)/bs⌋`(full-history 组不回收)。分配 token 是 `L+2spec`：`need=(L−1)+(1+spec)+spec`（decode pad 的 `num_new_tokens=1+spec` 已含 draft，lookahead 又加一遍）。`f=num_in_flight_tokens` 典型 `1+spec`(一个 batch 在飞；950DT 实测 f=6，977/977 decode 样本)，峰值 `2×(1+spec)`。不再使用 `base + draftReserve` 的经验项
- **V4 并发口径(以桌面推导文档为准)**:`transient = Σ_g ⌈min(prompt, async_depth × mnbts) / 组 block_size⌉`(6 组、每请求),`conc = 1 + ⌊(num_blocks − transient − shared(p)) / steady(L')⌋`(+1 = 正在 prefill 的请求)。命中率扫描里 `transient` 不随 p 下降(保守);最高是 `max_num_seqs` 封顶前的值。**golden 对拍**里 DSV4 的这些并发字段已按口径分歧跳过(源仓库 Python 仍是 v0.23 池级公式),由 `test/kv-calculator/v4_formula.mjs` 单独锁定
- **V4.1 并发口径(2026-11-13 修正)**:走 `full_sequence_must_fit` 准入,`admission_required_blocks = ⌈full_num_tokens/block_size⌉ + state(1) + 11 × ⌈min(window−1+max_in_flight_tokens, mml)/block_size⌉+1`(= 856)。**分母不是 steady(137)**,而是 running 集合的物理平均持有 `running_held = steady + ⌈max_in_flight_tokens/block_size⌉ × 0.25`(= 137 + 16 = 153)——终态 137 只是单个 manager 的逻辑值,11 个 SWA 组与 FullAttention 复用同一批 block id(不可相加);饱和时池里还有正在 chunked prefill 的请求,其未回收块(回收边界 = `computed − num_in_flight_tokens`)摊到整个 running 集合正好 +16。`conc = 1 + ⌊(N − 856 − shared(p)) / running_held⌋`,再按 `max_num_seqs` 封顶。2026-11-12 实测(8×950DT DP8/EP8 util 0.6):`pool = 3×131,072 + 69,632 = 462,848 B`(slot 3 = layer 20/ratio 1 无 state 页)、`num_blocks 6,567~6,624`、11 个 SWA 组 cap 66、准入边界 free=856、峰值 running **304 = 8×38**、KV 98.0%
  - **另外两个块数不能混用**:`prefill_chunk_blocks_per_request = ⌈min(prompt, mnbts)+lookahead⌉/bs × 12 + state`(= 397)是准入后首段落地的分配;`steady = ⌈(L+2spec)/bs⌉`(= 137)是终态的 FullAttention 组逻辑持有。三者用途见表格行
- **其他模型的并发口径**:单组全注意力(Qwen3 dense / Llama / GLM 单常数块模型)走 `⌊N / ⌈L/bs⌉⌋`;多组独立模型(V4-Flash 6 组、GLM-DSA 的 MLA+indexer)逐组求和后 `1 + ⌊(N−T)/S⌋`;带 Mamba/linear state 的 hybrid(Qwen3.5/3.6)在 `resolveBlockLayout` 加 `overhead_blocks`(`num_linear_groups × (1+spec)` 驻留,align 口径只在 sizing 预留)。判断分支看 `v41_layout` / `v4_layout` / `glm_dsa_layout` 三个字段哪个存在
- **与实测的已知偏差**:名义预算链与 vLLM profiling 的实测可用 KV 相差约 1%。2026-10-30 实测(V4-Flash/w8a8/A2/TP8/EP8/16k+1k):权重 38.56 GiB、num_gpu_blocks 17,799、chat 模板下并发 37、裸 prompt 峰值 38、per token 26,542 B。本页默认(自动预算,可用 KV 14.27)给 39;把「KV Cache Memory」填 **14.08** 后即与实测一致:chat 模板 37、裸 prompt 38
- **2026-11-02 实测(V4-Flash-**0731**/w8a8/A2/TP8/EP8 · block 128 · mml 755,200 · DSpark spec 7 · 16k+1k)**:权重 39.13 GiB、可用 KV 13.77、`num_gpu_blocks 4,002`、层元组 25(pool 3,692,800 B)、per token 28,850 B、**Running 24**、准入 0.92x / KV Cache Size 694,943。实测每请求稳态占块 50~52(4 个 decode 请求 ≈ 204 块、24 并发时 30.0% × 4,002 = 1,200 块)，模型按 vLLM 源码口径算 52(held=cdiv(L+2spec)−floor((L−f−window)/bs))。本页在「KV Cache Memory」填 **13.77** 时给出 num_blocks 4,003、**并发 23**(实测 Running 24，−4.2%)、KV Cache Size 695,117。自动预算(名义链 54.45)给 13.34 / 3,878 / 并发 20

- **2026-11-03 实测(V4-Flash-**0731**/fp8+FP4 experts/4×950DT/TP4/EP4 · block 32 · mml 1,048,576 · mnbts 16,384 · mns 256 · DSpark spec 5 · 16k+1k)**:权重 **42.67 GiB/卡**、可用 KV **34.005**、`num_gpu_blocks 61,674`、层元组 25、pool **592,000 B**、transient **13,515**、Running 峰值 **234**(Waiting 22 / KV usage 96.7%)、KV Cache Size 1,840,501。本页选 950DT + fp8 + expert auto(fp4)时给出相同链路(42.69 / 33.99 / 61,644 / 13,515 / 并发 239,均 ≤5%)

- **2026-11-04 修正口径**(对应 `v4_formula.mjs` 61 断言):
  - **A5 页表**:`get_dsv4_block_sizes()` 的 compressed 表修正为 `[4224, 19456]/[8448, 38912]/[16896, 77824]`(旧值 20,480 偏大);新增 **A5_BF16** 表(`[4224, 32768]…`)。V4 的 main/SWA/状态页直接取 `pad2`、indexer 取 `pad1`,不再用 `block×head_dim×2` 反推。UI 新增「KV 缓存精度」(auto/fp8/bf16)
  - **量化权重**:结构模型扩展为逐模块 dtype——`fp8`、`w8a8`、`fp4`(0.537 B/param = 4bit + 1/32 scale + padding)；`fp4+fp8` 混合仍由引擎 API 支持(attn=fp8、experts=fp4)，但 UI 不再提供该选项。**专家量化不设置 = 与量化格式相同**；界面已不再提供量化/专家量化输入，统一由所选权重仓库推导
  - **芯片内存**:950DT 名义 96 GiB，系统保留按设备表取 **4.25 GiB**（vLLM 可见 91.75 GiB），与 A2/A3 一样走名义链 `(HBM − os_reserved) × util`：`(96 − 4.25) × 0.9 = 82.58 GiB`（展示为 ① 96 → ② −4.25）；V4 峰值激活 **2.89**、non-torch **3.01**（设备表）。不再把 91.75 GiB 的预扣值当作「设备总显存」（2026-11-12 移除 `device_visible_hbm_gb`，预算链口径统一）
  - **并发**:稳态按源码 `cdiv(L+2spec, bs) − ⌊(L−f−window)/bs⌋`，`f=1+spec` 典型（950DT 实测 f=6，977/977 decode 样本；峰值 12）。950DT 0731 spec5 → S=202，`conc = 1 + ⌊(N−T)/S⌋` 给 **239**（实测 234，+2.1%；实测峰值对应 decode 中段 S≈197）。A2 37 配置（spec3，f=4）→ S=181、并发 36（实测 37，−2.7%）。`effective_concurrency` 统一 `min(max_num_seqs, …)` 并截断负值
  - **数据位置**:`js/engine/data.js` 直接维护设备默认参数（含 `os_reserved_gb_by_device` 中 `950DT`/`950PR = 4.25`、`A2`/`A3 = 3.5` 等）与模型参数量表。

- 结果为容量估算,实际部署以 vLLM 启动日志为准

## 目录结构

```
index.html            入口(经典 script 引入,无模块/无 CDN)
assets/style.css      主题(浅/深双模式,CSS 变量)
js/engine/            计算引擎(与 Python 逐函数对译,零 DOM,Node 可 require)
js/models.js          内置模型库(与 visualizer_catalog.js / catalog.js 合并)
js/views/             KPI / 瀑布图 / 并发曲线 / 组合表 / 结构分解
js/app.js             表单编排(级联选择/重算)
../../test/kv-calculator/  自动化测试套件(golden / v4_formula / checkpoint / unit / ep_sync_sim / regression / catalog_audit / formula_verify / pa_memory_api)
```

## 维护纪律

- **改任何公式 → 必须重跑 `node ../../test/kv-calculator/golden.mjs`**(对拍即 golden 回归)
- 引擎输出 JSON 保持 Python 的 snake_case 字段名(对拍零转换);只有 UI 层用驼峰
- 图表配色/规范遵循 dataviz 方法(slot1 蓝 #2a78d6/#3987e5,扣减项 muted,数值标签用文本色)
