/* checkpoint.mjs — 权重分片(逐模块)的纯函数单测:不联网,只喂合成张量清单。
 *
 * checkpoint.js 负责从 ModelScope 读取 safetensors header(见 js/checkpoint.js),
 * 这里锁定它最容易出错的纯逻辑:模块归类、MTP 识别、切分规则、辅助张量归并。
 *
 * 运行: node test/kv-calculator/checkpoint.mjs */
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "frontend", "kv-calculator");
const load = (rel) => require(path.join(root, rel));

["js/engine/util.js", "js/engine/data.js", "js/engine/common.js", "js/engine/device.js",
  "js/engine/profile.js", "js/engine/layout.js", "js/engine/layout_v4.js", "js/engine/layout_v41.js",
  "js/engine/layout_glm.js", "js/engine/layout_glm5_next.js", "js/engine/analysis.js", "js/engine/evaluate.js",
  "js/models.js", "js/visualizer_catalog.js", "js/repo_meta.js", "js/checkpoint.js", "js/format.js"].forEach(load);
const KVC = globalThis.KVC;
const CP = KVC.checkpoint;

let passed = 0, failed = 0;
function eq(actual, expected, msg) {
  if (Object.is(actual, expected)) { passed++; }
  else { failed++; console.error(`  FAIL ${msg}: got ${String(actual)}, want ${String(expected)}`); }
}

const DT = { BF16: 2, F32: 4, I8: 1, F8_E4M3: 1 };
function T(name, dtype, shape) {
  const numel = shape.reduce((a, b) => a * b, 1);
  return { name: name, dtype: dtype, shape: shape, bytes: numel * (DT[dtype] || 0) };
}

// ---------- 模块归类 ----------
console.log("模块归类:");
eq(CP.classifyTensor("model.layers.0.self_attn.q_a_proj.weight"), "attention", "q_a_proj → attention");
eq(CP.classifyTensor("model.layers.0.self_attn.o_proj.weight"), "attention", "o_proj → attention");
eq(CP.classifyTensor("model.layers.0.mlp.experts.17.gate_proj.weight"), "routed_expert", "routed 专家");
eq(CP.classifyTensor("model.layers.0.mlp.shared_experts.gate_proj.weight"), "shared_expert", "共享专家");
eq(CP.classifyTensor("model.layers.0.mlp.gate.weight"), "router", "router gate");
eq(CP.classifyTensor("model.layers.0.mlp.gate_proj.weight"), "dense_mlp", "dense mlp(3 层)");
eq(CP.classifyTensor("model.layers.0.input_layernorm.weight"), "norm", "layernorm");
eq(CP.classifyTensor("model.embed_tokens.weight"), "embedding", "embed");
eq(CP.classifyTensor("lm_head.weight"), "lm_head", "lm_head");
eq(CP.classifyTensor("model.layers.61.shared_head.head.weight"), "lm_head", "MTP 的 shared_head");
eq(CP.classifyTensor("model.vision_model.encoder.w"), "vision", "vision tower");

// ---------- MTP 识别 ----------
console.log("MTP 识别:");
eq(CP.isMtpTensor("model.layers.3.self_attn.q_proj.weight", 61), false, "主干层不算 MTP");
eq(CP.isMtpTensor("model.layers.61.self_attn.q_proj.weight", 61), true, "层号 ≥ 主干层数");
eq(CP.isMtpTensor("model.layers.61.eh_proj.weight", 61), true, "eh_proj");
eq(CP.isMtpTensor("model.layers.61.shared_head.head.weight", 61), true, "shared_head");
eq(CP.isMtpTensor("mtp.layers.0.self_attn.q_proj.weight", 0), true, "独立 mtp 命名");
eq(CP.isMtpTensor("model.layers.3.eh_proj.weight", 0), true, "eh_proj 无层数也能识别");

// ---------- 逐模块行 ----------
console.log("逐模块行:");
const tensors = [
  T("model.layers.0.self_attn.q_proj.weight", "BF16", [4096, 4096]),
  T("model.layers.1.self_attn.q_proj.weight", "BF16", [4096, 4096]),
  T("model.layers.0.self_attn.q_proj.weight_scale", "F32", [4096]),
  T("model.layers.0.mlp.experts.0.gate_proj.weight", "I8", [2048, 7168]),
  T("model.layers.0.mlp.experts.1.gate_proj.weight", "I8", [2048, 7168]),
  T("model.layers.0.mlp.shared_experts.gate_proj.weight", "I8", [2048, 7168]),
  T("model.layers.0.mlp.gate.weight", "BF16", [256, 7168]),
  T("model.layers.0.input_layernorm.weight", "BF16", [4096]),
  T("model.embed_tokens.weight", "BF16", [129280, 4096]),
  T("lm_head.weight", "F32", [129280, 4096]),
  T("model.layers.61.eh_proj.weight", "BF16", [4096, 8192]),
  T("model.layers.61.self_attn.q_proj.weight", "BF16", [4096, 4096]),
];
const opts = { tp: 8, ep: 8, isMoe: true, mainLayers: 61, enableMtp: false };
const noMtp = CP.rowsFromTensors(tensors, opts);
const row = (res, name) => res.rows.find((r) => r.module === name) || null;

const qproj = row(noMtp, "self_attn.q_proj");
eq(Boolean(qproj), true, "存在 self_attn.q_proj 行");
eq(qproj.shard, "÷TP8", "attention ÷TP");
eq(qproj.count, 2, "权重张量单独成行(2 层)");
eq(qproj.full_bytes, 2 * 4096 * 4096 * 2, "权重行全模型字节 = 2 层权重");
eq(qproj.per_bytes, 2 * 4096 * 4096 * 2 / 8, "每卡 = 模块权重 / TP");
eq(qproj.formula.indexOf("bf16_bytes(4096 × 4096)") === 0, true, "公式带字节函数名");
eq(qproj.formula.indexOf("layers(2)") > 0, true, "只出现在部分层 → layers(N)");
// 辅助张量单独成行
const qScale = row(noMtp, "self_attn.q_proj.weight_scale");
eq(Boolean(qScale), true, "weight_scale 单独一行");
eq(qScale.formula.indexOf("fp32_bytes(4096)") === 0, true, "辅助张量有自己的公式");
eq(qScale.full_bytes, 4096 * 4, "辅助张量单独计数");

const routed = row(noMtp, "mlp.experts.*.gate_proj");
eq(routed.shard, "÷EP8", "routed 专家 ÷EP");
eq(routed.full_bytes, 2 * 2048 * 7168, "专家按 EP 切分前是全模型字节");
eq(routed.formula.indexOf("n_routed_experts(2)") > 0, true, "专家行带专家数具名倍数");
eq(routed.per_bytes, 2 * 2048 * 7168 / 8, "专家每卡 = 全模型 / EP");

const shared = row(noMtp, "mlp.shared_experts.gate_proj");
eq(shared.shard, "÷TP8", "共享专家 ÷TP");

eq(row(noMtp, "mlp.gate").shard, "全量", "router gate 全量");
// embedding/lm_head 恒按词表维 ÷TP（VocabParallelEmbedding 语义），与是否 MoE 无关
eq(row(noMtp, "embed_tokens").shard, "÷TP8", "MoE 的 embedding ÷TP（VPP 按词表切分）");
eq(row(noMtp, "lm_head").shard, "÷TP8", "MoE 的 lm_head ÷TP（ParallelLMHead 同上）");
eq(row(noMtp, "input_layernorm").shard, "全量", "norm 全量");

eq(row(noMtp, "MTP·eh_proj"), null, "spec=0 时剔除 MTP");
eq(row(noMtp, "MTP·self_attn.q_proj"), null, "spec=0 时剔除 MTP attention");
const withMtp = CP.rowsFromTensors(tensors, Object.assign({}, opts, { enableMtp: true }));
eq(Boolean(row(withMtp, "MTP·eh_proj")), true, "spec>0 时保留 MTP");
eq(row(withMtp, "MTP·self_attn.q_proj").shard, "÷TP8", "MTP 非专家 ÷TP");
eq(withMtp.totalFullBytes > noMtp.totalFullBytes, true, "MTP 计入全模型总量");

// engram:n-gram 条件记忆表 → host 内存(全模型计数、每卡 0)
const eng = CP.rowsFromTensors([
  T("layers.14.engram.embed.weight", "F8_E4M3", [1000, 256]),
  T("model.layers.0.self_attn.q_proj.weight", "BF16", [4096, 4096]),
], { tp: 8, ep: 8, isMoe: true, mainLayers: 40, enableMtp: false });
const engRow = row(eng, "engram.embed");
eq(CP.classifyTensor("layers.14.engram.embed.weight"), "engram", "engram 张量归类");
eq(Boolean(engRow), true, "有 engram 行");
eq(engRow.shard, "host（CPU offload）", "engram 标 host");
eq(engRow.per_bytes, 0, "engram 不计每卡显存");
eq(engRow.full_bytes, 1000 * 256, "engram 全模型字节照常统计");
eq(eng.totalFullBytes, 1000 * 256 + 4096 * 4096 * 2, "全模型合计包含 engram");

// 稠密模型:embedding/lm_head ÷TP
const dense = CP.rowsFromTensors([
  T("model.embed_tokens.weight", "BF16", [32000, 4096]),
  T("lm_head.weight", "BF16", [32000, 4096]),
], { tp: 4, ep: 4, isMoe: false, mainLayers: 32, enableMtp: false });
eq(row(dense, "embed_tokens").shard, "÷TP4", "稠密模型 embedding ÷TP");
eq(row(dense, "lm_head").shard, "÷TP4", "稠密模型 lm_head ÷TP");

// TP=1 时仍显示 ÷TP1（语义上是按 TP 切分，只是当前 TP=1），不能与「全量」混淆
const tp1 = CP.rowsFromTensors([
  T("embed.weight", "BF16", [32000, 4096]),
  T("head.weight", "BF16", [32000, 4096]),
], { tp: 1, ep: 8, isMoe: true, mainLayers: 40, enableMtp: false, modelType: "deepseek_v41" });
eq(row(tp1, "embed").shard, "÷TP1", "TP=1 的 embedding 标签是 ÷TP1（不是全量）");
eq(row(tp1, "embed").per_bytes, 32000 * 4096 * 2, "÷TP1 时每卡 = 全量数值");

// ---------- attention 子模块按模型族分片（Bug 2） ----------
// 源码：vllm_ascend/models/deepseek_v41/model.py:397-441
//   wq_a/wkv = ReplicatedLinear（复制）；wq_b = ReplicatedLinear if enable_dsa_cp；
//   wo_a = ColumnParallel、wo_b = RowParallel（÷TP）
//   indexer.wq_b/weights_proj/wk、compressor.wkv/wgate = 复制
const v41AttnT = [
  T("layers.0.attn.wq_a.weight", "BF16", [1280, 5120]),
  T("layers.0.attn.wkv.weight", "BF16", [512, 5120]),
  T("layers.0.attn.wq_b.weight", "BF16", [32768, 1280]),
  T("layers.0.attn.wo_a.weight", "BF16", [8192, 65536]),
  T("layers.0.attn.wo_b.weight", "BF16", [5120, 8192]),
  T("layers.0.attn.indexer.wq_b.weight", "F8_E4M3", [4096, 1280]),
  T("layers.0.attn.indexer.weights_proj.weight", "BF16", [32, 5120]),
  T("layers.0.attn.indexer.wk.weight", "BF16", [128, 512]),
  T("layers.0.attn.compressor.wkv.weight", "BF16", [512, 5120]),
];
const v41Base = { tp: 8, ep: 8, isMoe: true, mainLayers: 40, enableMtp: false,
  modelType: "deepseek_v41" };
const v41Cp = CP.rowsFromTensors(v41AttnT, Object.assign({}, v41Base, { dsaCp: true }));
eq(row(v41Cp, "attn.wq_a").shard, "全量", "V4.1 wq_a = ReplicatedLinear → 复制");
eq(row(v41Cp, "attn.wkv").shard, "全量", "V4.1 wkv = ReplicatedLinear → 复制");
eq(row(v41Cp, "attn.wq_b").shard, "全量", "DSA CP 开 → wq_b 复制");
eq(row(v41Cp, "attn.wo_a").shard, "÷TP8", "wo_a = ColumnParallel → ÷TP");
eq(row(v41Cp, "attn.wo_b").shard, "÷TP8", "wo_b = RowParallel → ÷TP");
eq(row(v41Cp, "attn.indexer.wq_b").shard, "全量", "indexer.wq_b 复制");
eq(row(v41Cp, "attn.indexer.weights_proj").shard, "全量", "indexer.weights_proj 复制");
eq(row(v41Cp, "attn.indexer.wk").shard, "全量", "indexer.wk 复制");
eq(row(v41Cp, "attn.compressor.wkv").shard, "全量", "compressor.wkv 复制");
// 每卡字节与分片标签一致
eq(row(v41Cp, "attn.wq_a").per_bytes, 1280 * 5120 * 2, "wq_a 每卡 = 全量（不切）");

const v41NoCp = CP.rowsFromTensors(v41AttnT, Object.assign({}, v41Base, { dsaCp: false }));
eq(row(v41NoCp, "attn.wq_b").shard, "÷TP8", "DSA CP 关 → wq_b ÷TP");
eq(row(v41NoCp, "attn.wq_a").shard, "全量", "关 DSA CP 不影响 wq_a");

// V4 与 V4.1 共用同一套 attention 构造
const v4Attn = CP.rowsFromTensors([
  T("layers.0.attn.wq_a.weight", "BF16", [1024, 4096]),
  T("layers.0.attn.wq_b.weight", "BF16", [32768, 1024]),
], { tp: 4, ep: 8, isMoe: true, mainLayers: 43, enableMtp: false,
  modelType: "deepseek_v4", dsaCp: true });
eq(row(v4Attn, "attn.wq_a").shard, "全量", "V4 wq_a 复制");
eq(row(v4Attn, "attn.wq_b").shard, "全量", "V4 DSA CP 开 → wq_b 复制");

// GLM-5.3-Flash 模拟原厂与 Eco-Tech 张量。磁盘 dtype 与加载后的驻留宽度分开核对。
{
  const tensor = (i, n, shape) => T("model.language_model.layers." + i + "." + n, "BF16", shape);
  const tensors = [
    T("model.visual.downsample.weight", "BF16", [4096, 1024, 2, 2]),
    tensor(0, "self_attn.forget_gate.f_a_proj.weight", [128, 4096]),
    tensor(0, "self_attn.g_b_proj.weight", [8192, 128]),
    tensor(0, "self_attn.q_conv1d.weight", [8192, 1, 4]),
    tensor(3, "self_attn.indexer.index_kpool_compress_ape", [4, 128]),
    { name: "model.language_model.layers.3.self_attn.indexer.wk.weight",
      dtype: "F8_E4M3", shape: [128, 4096], bytes: 524288 },
    T("model.language_model.layers.3.self_attn.indexer.wk.weight_scale_inv", "F32", [1, 32]),
    tensor(3, "mlp.experts.0.gate_proj.weight", [2048, 4096]),
    tensor(45, "self_attn.indexer.wq_b.weight", [4096, 1536]),
    T("rot.weight", "BF16", [4096, 4096]),
  ];
  const opts = { tp: 8, ep: 16, isMoe: true, mainLayers: 45, modelType: "glm5_next_text", ppPartition: [3, 42] };
  const r = CP.rowsFromTensors(tensors, opts);
  eq(r.rows.find(t => t.module.includes("downsample")).category, "vision", "downsample is visual");
  eq(r.stageBytes[0], 33554432 + 1048576 + 262144 + 24576, "vision + replicated f_a + TP g_b + convolution");
  eq(r.stageBytes[1], 2048 + 1048576 + 1048576, "FP32 APE, BF16 wk, EP16 expert");
  eq(r.rows.filter(t => t.category === "MTP").length, 0, "draft-only rotation excluded");
  const draft = CP.rowsFromTensors(tensors, { ...opts, enableMtp: true });
  eq(draft.stageBytes[1] - r.stageBytes[1], 12582912 + 33554432, "MTP loaded once on last stage");
  eq(draft.stageBytes.reduce((a, b) => a + b), draft.rows.reduce((a, t) => a + t.per_bytes, 0), "stage sum");
}

// GLM：wq_b / kv_a_proj_with_mqa 是 ReplicatedLinear
const glmAttn = CP.rowsFromTensors([
  T("layers.0.attn.wq_b.weight", "BF16", [4096, 4096]),
  T("layers.0.attn.kv_a_proj_with_mqa.weight", "BF16", [576, 5120]),
  T("layers.0.attn.q_b_proj.weight", "BF16", [8192, 4096]),
], { tp: 8, ep: 8, isMoe: true, mainLayers: 40, enableMtp: false, modelType: "glm_moe_dsa" });
eq(row(glmAttn, "attn.wq_b").shard, "全量", "GLM wq_b 复制");
eq(row(glmAttn, "attn.kv_a_proj_with_mqa").shard, "全量", "GLM kv_a_proj_with_mqa 复制");
eq(row(glmAttn, "attn.q_b_proj").shard, "÷TP8", "GLM q_b_proj 未登记 → ÷TP");

// 未登记模型族 → 退回旧行为（全部 ÷TP），保证向后兼容
const unknownFam = CP.rowsFromTensors([
  T("layers.0.attn.wq_a.weight", "BF16", [1024, 4096]),
], { tp: 8, ep: 8, isMoe: true, mainLayers: 40, enableMtp: false, modelType: "qwen3_5" });
eq(row(unknownFam, "attn.wq_a").shard, "÷TP8", "未登记族 → attention ÷TP（向后兼容）");
const noModelType = CP.rowsFromTensors([
  T("layers.0.attn.wq_a.weight", "BF16", [1024, 4096]),
], { tp: 8, ep: 8, isMoe: true, mainLayers: 40, enableMtp: false });
eq(row(noModelType, "attn.wq_a").shard, "÷TP8", "缺 modelType → ÷TP");

// 排序:attention 在 routed 之前,MTP 永远在最后
const order = withMtp.rows.map((r) => r.module);
eq(order.indexOf("self_attn.q_proj") < order.indexOf("mlp.experts.*.gate_proj"), true,
  "attention 排在 routed 专家之前");
eq(order[order.length - 1].indexOf("MTP·") === 0, true, "MTP 行排在最后");

// dtype 字节(漏掉 E8M0 会把 V4.1 官方 checkpoint 少算 ~4.6%)
eq(CP.dtypeBytes("BF16"), 2, "BF16 = 2 B");
eq(CP.dtypeBytes("I8"), 1, "I8 = 1 B");
eq(CP.dtypeBytes("F8_E4M3"), 1, "FP8 E4M3 = 1 B");
eq(CP.dtypeBytes("F8_E8M0"), 1, "E8M0 块缩放 = 1 B");
eq(CP.dtypeBytes("F4_E2M1"), 0.5, "FP4 E2M1 = 0.5 B");
eq(CP.dtypeBytes("NOPE"), 0, "未知 dtype = 0");

// resolve 直链(owner 来自权重下拉:原始仓库或 Eco-Tech)
eq(CP.resolveUrl("Eco-Tech", "DeepSeek-V3.2-w8a8-mtp-QuaRot", "config.json"),
  "https://modelscope.cn/models/Eco-Tech/DeepSeek-V3.2-w8a8-mtp-QuaRot/resolve/master/config.json",
  "ModelScope resolve 直链");
eq(CP.resolveUrl("deepseek-ai", "DeepSeek-V4-Flash-0731", "config.json"),
  "https://modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731/resolve/master/config.json",
  "原始权重仓库 resolve 直链");

// ---------- 仓库 → 量化格式(repo_meta.js,纯函数) ----------
console.log("仓库量化推导:");
const R = KVC.repo;
eq(R.quantFromConfig({ quantization_config: { quant_method: "fp8" }, expert_dtype: "fp4" }).quant,
  "fp8", "config: fp8");
eq(R.quantFromConfig({ quantization_config: { quant_method: "fp8" }, expert_dtype: "fp4" }).expertDtype,
  "fp4", "config: expert fp4");
eq(R.quantFromConfig({ text_config: { quantization_config: { quant_method: "w8a8" } } }).quant,
  "w8a8", "config: text_config 里的 w8a8");
eq(R.quantFromConfig({}).quant, null, "无 quantization_config → null");
eq(R.quantFromConfig(null).quant, null, "无 config → null");
eq(R.quantFromRepoName("DeepSeek-V4-Flash-0731-w8a8"), "w8a8", "仓库名 w8a8");
eq(R.quantFromRepoName("GLM-5.1-w4a8c8"), "w4a8", "仓库名 w4a8c8 → w4a8");
eq(R.quantFromRepoName("GLM-5.1-w4a4c8-mxfp4"), "fp4", "仓库名 mxfp4 → fp4");
eq(R.quantFromRepoName("Qwen3-32B"), "bf16", "无量化后缀 → bf16");
eq(R.normalizeQuant("W8A8"), "w8a8", "目录 quant 归一化");
eq(R.normalizeQuant("w4a8"), "w4a8", "w4a8 归一化");
eq(R.normalizeQuant(""), null, "空 quant → null");

// ---------- MTP / DSpark 能力检测 ----------
console.log("MTP/DSpark 能力:");
eq(R.capsFromConfig({ num_nextn_predict_layers: 1 }).mtp, true, "config nextn=1 → MTP");
eq(R.capsFromConfig({ num_nextn_predict_layers: 0 }).mtp, false, "config nextn=0 → 无 MTP");
eq(R.capsFromConfig({}).mtp, false, "空 config → 无 MTP");
eq(R.capsFromConfig({ text_config: { dspark_target_layer_ids: [37, 38, 39] } }).dspark, true,
  "text_config 里的 dspark_target_layer_ids → DSpark");
eq(R.capsFromConfig({ dspark_block_size: 5 }).dspark, true, "dspark_block_size → DSpark");
eq(R.capsFromConfig({ num_nextn_predict_layers: 1 }).dspark, false, "普通 MTP 不算 DSpark");
eq(CP.capabilitiesFromTensors([
  T("model.layers.0.self_attn.q_proj.weight", "BF16", [4096, 4096]),
], 61).mtp, false, "只有主干张量 → 无 MTP");
eq(CP.capabilitiesFromTensors([
  T("model.layers.61.eh_proj.weight", "BF16", [4096, 8192]),
], 61).mtp, true, "eh_proj/layer≥主干 → MTP");
eq(CP.capabilitiesFromTensors([
  T("model.layers.0.self_attn.q_proj.weight", "BF16", [4096, 4096]),
  T("model.layers.61.mlp.experts.0.gate_proj.weight", "I8", [2048, 7168]),
], 61).mtp, true, "draft 层专家 → MTP");
eq(CP.capabilitiesFromTensors([
  T("model.layers.61.markov_w1.weight", "BF16", [256, 4096]),
], 61).dspark, true, "markov head → DSpark");

// ---------- self_attn / DSpark / MTP / Engram / SP 分片回归测试 ----------
console.log("self_attn / DSpark / Engram 分片回归:");
{
  const hfTensors = [
    T("model.layers.0.self_attn.q_a_proj.weight", "BF16", [1536, 7168]),
    T("model.layers.0.self_attn.kv_a_proj_with_mqa.weight", "BF16", [576, 7168]),
    T("model.layers.0.self_attn.indexer.wq_b.weight", "BF16", [64, 1536]),
    T("model.layers.0.self_attn.o_proj.weight", "BF16", [7168, 4096]),
    T("model.layers.0.mlp.shared_experts.gate_proj.weight", "BF16", [2048, 7168]),
    T("model.layers.1.engram.embeddings.weight", "I8", [1000000, 128]),
    T("model.layers.1.engram.wkv.weight", "BF16", [20480, 1280]),
    T("model.layers.1.engram.q_weight", "BF16", [4, 5120]),
    T("model.layers.61.markov_w1.weight", "BF16", [129280, 256]),
    T("model.layers.61.markov_w2.weight", "BF16", [256, 129280]),
    T("model.layers.61.confidence_head.proj.weight", "F32", [1, 5376]),
    T("model.layers.61.e_proj.weight", "BF16", [5120, 5120]),
    T("model.layers.61.h_proj.weight", "BF16", [5120, 5120]),
  ];
  const r1 = CP.rowsFromTensors(hfTensors, {
    tp: 8, ep: 8, isMoe: true, mainLayers: 61, enableMtp: true, modelType: "deepseek_v32", dsaCp: true,
  }).rows;
  const byMod = (substr) => r1.find((r) => r.module.includes(substr));
  eq(byMod("q_a_proj").shard, "全量", "HF .self_attn.q_a_proj 全量复制");
  eq(byMod("kv_a_proj_with_mqa").shard, "全量", "HF .self_attn.kv_a_proj_with_mqa 全量复制");
  eq(byMod("indexer.wq_b").shard, "全量", "HF .self_attn.indexer.wq_b 全量复制");
  eq(byMod("o_proj").shard, "÷TP8", "HF .self_attn.o_proj 按 TP8 切分");
  eq(byMod("shared_experts.gate_proj").shard, "÷TP8", "shared_expert 默认按 TP8 切分");
  eq(byMod("engram.embeddings").host, true, "engram.embeddings 放 host (per_bytes=0)");
  eq(byMod("engram.embeddings").per_bytes, 0, "engram.embeddings 不占显存");
  eq(byMod("engram.wkv").host, undefined, "engram.wkv 留在 NPU 显存");
  eq(byMod("engram.wkv").shard, "全量", "engram.wkv 全量复制");
  eq(byMod("engram.q_weight").shard, "全量", "engram.q_weight 全量复制");
  eq(byMod("markov_w1").shard, "全量", "DSpark markov_w1 全量复制");
  eq(byMod("markov_w2").shard, "全量", "DSpark markov_w2 全量复制");
  eq(byMod("confidence_head.proj").shard, "全量", "DSpark confidence_head 全量复制");
  eq(byMod("MTP·e_proj").shard, "全量", "MTP e_proj ReplicatedLinear 全量复制");
  eq(byMod("MTP·h_proj").shard, "全量", "MTP h_proj ReplicatedLinear 全量复制");

  const rSp = CP.rowsFromTensors([
    T("model.layers.0.mlp.shared_experts.gate_proj.weight", "BF16", [2048, 7168]),
  ], { tp: 8, ep: 8, isMoe: true, mainLayers: 61, modelType: "deepseek_v41", useSequenceParallelMoe: true }).rows;
  eq(rSp[0].shard, "全量", "use_sequence_parallel_moe=true 时 shared_expert 全量复制");

  // MiniMax-M3 (minimax_m3_vl): indexer_proj 按 TP 切分，index_q_norm/index_k_norm 全量复制
  const mm3R = CP.rowsFromTensors([
    T("model.layers.3.self_attn.indexer_proj.weight", "BF16", [1024, 6144]),
    T("model.layers.3.self_attn.index_q_norm.weight", "BF16", [128]),
    T("model.layers.3.self_attn.index_k_norm.weight", "BF16", [128]),
  ], { tp: 8, ep: 8, isMoe: true, mainLayers: 60, modelType: "minimax_m3_vl" }).rows;
  eq(mm3R.find((r) => r.module.includes("indexer_proj")).shard, "÷TP8", "MiniMax-M3 indexer_proj 按 TP8 切分");
  eq(mm3R.find((r) => r.module.includes("index_q_norm")).shard, "全量", "MiniMax-M3 index_q_norm 全量复制");
  eq(mm3R.find((r) => r.module.includes("index_k_norm")).shard, "全量", "MiniMax-M3 index_k_norm 全量复制");

  // 未显式登记 model_type 但传正交特征 attnSharding="dsa_mla" 时，按 DSA-MLA 规则分片
  const traitR = CP.rowsFromTensors([
    T("model.layers.0.self_attn.q_a_proj.weight", "BF16", [1536, 7168]),
    T("model.layers.0.self_attn.indexer.wq_b.weight", "BF16", [64, 1536]),
    T("model.layers.0.self_attn.o_proj.weight", "BF16", [7168, 4096]),
  ], { tp: 8, ep: 8, isMoe: true, mainLayers: 61, modelType: "future_dsa_model", attnSharding: "dsa_mla" }).rows;
  eq(traitR.find((r) => r.module.includes("q_a_proj")).shard, "全量", "attnSharding=dsa_mla q_a_proj 全量复制");
  eq(traitR.find((r) => r.module.includes("indexer.wq_b")).shard, "全量", "attnSharding=dsa_mla indexer.wq_b 全量复制");
  eq(traitR.find((r) => r.module.includes("o_proj")).shard, "÷TP8", "attnSharding=dsa_mla o_proj 按 TP 切分");
}

console.log(`\ncheckpoint: ${passed} passed, ${failed} failed`);
if (failed) process.exitCode = 1;
