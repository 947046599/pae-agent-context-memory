# 模型算子路径

页面 `/vllm-model-visualize` 按模型和版本画出 NPU 上的算子路径。图是对照 vllm-ascend 的 forward 手写进 `models/*.js` 的，浏览器不解析 Python，也不读 Profiling 耗时。

嵌入壳时每次渲染/切换模型、版本、分段或选中节点后，页面通过 `postMessage({ type: 'pae-page-ctx', source: 'model', ... })` 把当前选择报给宿主壳（`shell.js` 存入 `paePageCtx()`），供分析助手识别「模型结构分析」页并知道当前显示内容；独立打开时不发送。

`visualize.js` 是画图引擎。模型的算子和层内摆放都放在 `models/` 里。GLM5.2 和 GLM5.3 都是 `GlmMoeDsa` / `AscendGlmMoeDsaForCausalLM`，写在 `models/glm52.js`。

## 文件

| 文件 | 写什么 |
|------|--------|
| `models/<family>.js` | 版本表、层配方、模块、方框、边，以及这张图的 `layout(section, api)` |
| `visualize.js` | 颜色、卡片、连线、顶栏、侧栏、融合点开、首尾列布局。调用 `graph.layout`，按返回的 `frames` 和 `residuals` 画虚线框和残差箭头。不要把某个模型的名字写进这里 |
| `index.html` | 用 script 标签按顺序引入 `vendor/x6.js`、各个 `models/*.js`、`visualize.js` |
| `vendor/x6.js` | 已固定的 `@antv/x6` 2.18.1，不要重新生成 |
| `test/vllm-model-visualize/test.js` | 层数、模块、边、权重形状 |

一个模型族注册成 `window.PAE_VLLM_MODELS` 里的一项：`id`、`label`、`versions`、`graphs`。`versions[].graph` 指向 `graphs` 里的一张图。版本不同但路径相同就指向同一张图。

## 五种方框

每种方框一种颜色。名字写在卡片上，形状写在名字下面，点开卡片在侧栏看文件、符号和说明。

| kind | 画面 | 什么时候用 | 名字 | 形状 |
|------|------|------------|------|------|
| `tensor` | 绿 | 激活，沿着前向往下走 | 张量名，如 `hidden_states`、`q_li` | `[T, …]`，T 是这一步的 token 数 |
| `weight` | 褐 | 模块上的权重，参与一次矩阵乘或 RMSNorm | Linear / gamma 的模块名，如 `o_proj`、`input_layernorm` | 一律 `[入 → 出]`，见下文 |
| `op` | 黄 | 一次真实 kernel 启动：`torch_npu.npu_*`、`torch.ops` 或对应的设备核 | 算子名，如 `npu_quant_matmul`、`GatherV2` | 输出张量的形状 |
| `fusion` | 粉 | 一次调用里收进了多个真实 kernel，点开才能看到内部 | 这一次调用的名字，如 `npu_mla_prolog_v3` | 这次调用交出去的结果 |
| `cache` | 蓝 | 算子按 slot 写入、后面再读回来的 cache | `kv cache` | 写入的那几段，如 `k_nope, k_pe` |

`npu_lightning_indexer` 是一次启动，kind 用 `op`，不要给它做内部图。`npu_mla_prolog_v3` 和 `dispatch_ffn_combine` 是 `fusion`。

Linear 的模块名（`o_proj`、`q_a_proj`、`gate_up_proj`）是权重，放在 `weight` 上。旁边的黄框才是 `npu_quant_matmul` 或 `npu_grouped_matmul`。逻辑步骤名不要当成算子。

每个节点都要有 `file`、`symbol`、`shape`。`file` 用 vllm-ascend 仓库里的相对路径，`symbol` 写到函数。

## 权重形状

权重卡片下面那一行统一写成 `[入 → 出]`。

箭头左边是乘进来的特征宽度，右边是乘出去的特征宽度。`gate_up_proj` 的 `[hidden → 2 × intermediate]` 表示一次 `npu_quant_matmul` 把 hidden 投成拼在一起的 gate 和 up。`down_proj` 是 `[intermediate → hidden]`。

RMSNorm 的 gamma 按元素乘，宽度不变，写成 `[hidden → hidden]`。

一张卡片代表两块权重时，两段都写成这种形式，用逗号隔开。Indexer 的 `wk / wq_b` 是 `[hidden → 128 + 32], [q_lora → 32 × 128]`：前半是 `wk_weights_proj`（k_li 的 index_head_dim 128 再加 index_n_heads 32），后半是 `wq_b`。

点开卡片，侧栏用表格按这一张卡片里出现的符号作介绍。含义写在该模型的 `graph.shapeTerms` 里，引擎只负责按形状里的词去匹配。`T` 是这一步的 token 数。`64` 不直接写在 Indexer 卡片上：`qk_rope_head_dim` 和 `num_attention_heads` 的配置值是 64，Indexer 的头数是 `index_n_heads = 32`，头宽是 `index_head_dim = 128`。

层视图里的权重卡片宽 150px，形状最多两行，两行都要能看全。融合内部的卡片更宽，也只画两行。空的第二行保持一个空格，避免画出一个 `-`。

## 线

| 线 | 画法 | 表示 |
|----|------|------|
| 张量 | 深绿实线，实心箭头 | 激活从一张卡片进下一张 |
| 权重 | 褐金虚线，实心箭头 | 权重送进它参与的那次算子 |
| 残差 | 深绿实线，实心箭头 | 只从注意力后的 `npu_add_rms_norm_bias` 绕过 MLP，交到层尾的 residual |

虚线只表示权重，以及模块名字外面的淡虚线框。残差用实线。

同一条算子同时吃张量和权重时，两条线从卡片上沿分开进入，避免叠在一起。线、字和方块不要重叠。

## 虚线框

淡虚线框只用来把模块名和模块对上：Attention、Lightning Indexer、MoE 或 FFN。名字写在框的左上角。Lightning Indexer 是 Attention 外面的侧挂，单独一框。L4–L78 的框名是「Lightning Indexer · 仅 LI 层」。

框是浅色：亮色主题 `#d5ddd6`，暗色主题 `#3a453f`，线宽 1。它不能点开，也不要把每个算子再套一层框。

## 融合内部

点开粉色卡片，看到的是未融合时各自单独存在的那些算子，一层就停。内部说明以「这一步收在外面的融合核里，未融合时单独是这个算子。」开头。不要编造融合核里面的子核名字，也不要照搬别的模型的 indexer 内部。

外层卡片仍写那一次融合调用。W8A8 时融合调用前的 `npu_dynamic_quant` 写在外层说明里，不画进内部。

`dispatch_ffn_combine` 内部沿用外层的张量名 `topk_ids`、`topk_weights`。`probs`、`expert_idx` 是这次融合调用的参数名，不要做成卡片标题。`topk_ids` 同时进 dispatch 和 combine，`topk_weights` 进 combine。内部连线不要交叉。

## 一层怎么排

最外层是模型结构，两端是可点的 Embedding、Final Norm、LM Head，中间是两段同构的层，不要把后 75 层逐层标出来。

显示编号从 L1 起，用短横线连接，例如 L1–L3、L4–L78。数据里的 `from` / `to` 和 `layers[]` 仍从 0 计，界面显示时加 1。

GLM5.2 / GLM5.3 的 78 层注意力都走 `npu_sparse_flash_attention`。界面上两段都画 SFA。`modules.dsa` 留着给测试用，界面不要做 SFA/DSA 切换，也不要标出 DSA。

- L1–L3：后半是 FFN，三层都跑 Lightning Indexer。
- L4–L78：后半是 MoE。`index_topk_freq = 4`、`index_skip_topk_offset = 3`，每四层只有一层跑 LI，显示上是 L7、L11、…、L75。

`layers[]` 里仍用 `attn: 'dsa'` 记下真正跑 LI 的层，测试靠这个判断。

层的入口是上一层交来的 hidden 和 residual。第 1 层没有上一层的 residual，把 Embedding 的 hidden 抄成第一份，入口核是 `npu_rms_norm`；从第 2 层起入口核是 `npu_add_rms_norm_bias`。注意力之后再一次 `npu_add_rms_norm_bias`。量化描述里带 `norm.bias` 时，这两次 RMSNorm 和 Final Norm 后面各有一张 `Add`，把 bias 加到送进 Attention、MLP 或 LM Head 的 hidden 上；residual 不加这份 bias，绕到层尾。本层 MLP 的输出还没加回 residual，这个加法发生在下一层入口，最后一层则发生在 Final Norm。层尾因此有两个输出：MLP 的 hidden，和带下去的 residual。

## 先不放进图里的东西

通信算子先不画。Embedding 只保留 Index、词表范围掩码和 GatherV2，不画 `reduceScatter`。以后若要加，单独做成 `op`，不要写进现有卡片的说明里充数。

Cast 和单独的 quant（进 gate 之前的 `hidden_states.float()`、`npu_dynamic_quant` 这类）不画。它们夹在已经画出的核旁边，不单列卡片。

`npu_hc_pre` / `npu_hc_post` 属于 `Glm5NextForCausalLM`（GLM-5.3-Flash 的 mHC），不要画到 GLM5.2 / GLM5.3 这张图上。

形状用符号宽度（`hidden`、`q_lora_rank`、`intermediate`）。Indexer 的 32 和 128 来自配置里的 `index_n_heads` 和 `index_head_dim`，跟旁边 `q_li`、`k_li` 的形状一致。

## 加一个模型

1. 顺着该模型在 vllm-ascend 里的 forward，把算子、权重和形状写入 `models/<family>.js`。
2. 在同一文件里写 `graph.layout(section, api)`。`api.add` 放卡片，`api.link` 连线，`api.frame(ids, title)` 套模块名，`api.residual(from, to, into)` 画残差箭头。设好 `api.scene.height` 后返回 `api.scene`。首尾和融合内部不用写 layout，引擎按节点的 `col` / `row` 排。
3. 在 `index.html` 里于 `visualize.js` 之前加上这个 script。
4. 给 `test/vllm-model-visualize/test.js` 补上层数、模块和「每个 weight 的形状都含 `→`」。
5. 跑 `node test/vllm-model-visualize/test.js`。

层里的算子和位置只改这个模型文件。新的方框种类，或一条所有模型都要用的走线，才改 `visualize.js`。

静态页的 JS 由前端直接挂载，改完刷新即可。改了 `index.html` 或壳的挂载时要重启前端进程。
