/* unit.mjs — 纯函数边界单测(不依赖源仓库与生成物)。
   运行: node test/kv-calculator/unit.mjs */
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "frontend", "kv-calculator");
const load = (rel) => require(path.join(root, rel));

load("js/engine/util.js");
load("js/engine/common.js");
load("js/engine/device.js");
load("js/format.js");
load("js/latex.js");
const { cdiv, roundN, dget, fmtPct } = globalThis.KVC.util;
const KVC = globalThis.KVC;

let passed = 0, failed = 0;
function eq(actual, expected, msg) {
  const ok = Object.is(actual, expected);
  if (ok) { passed++; } else { failed++; console.error(`  FAIL ${msg}: got ${String(actual)}, want ${String(expected)}`); }
}
function ok(cond, msg) {
  if (cond) { passed++; } else { failed++; console.error(`  FAIL ${msg}`); }
}
function throwsMsg(fn, msg, wantIncludes) {
  try { fn(); failed++; console.error(`  FAIL ${msg}: 未抛出异常`); }
  catch (e) { if (String(e.message).includes(wantIncludes)) { passed++; } else { failed++; console.error(`  FAIL ${msg}: 异常文案不符: ${e.message}`); } }
}

// ---------- roundN:Python round(x,d) 半偶对译 ----------
console.log("roundN:");
eq(roundN(0.15625, 4), 0.1562, "round(0.15625,4) 精确 tie 半偶→偶");
eq(roundN(-0.15625, 4), -0.1562, "round(-0.15625,4)");
eq(roundN(0.15635, 4), 0.1563, "round(0.15635,4) double 实际 0.15634…→1563");
eq(roundN(2.675, 2), 2.67, "round(2.675,2) 经典陷阱(double 实际 2.6749…)");
eq(roundN(0.225, 2), 0.23, "round(0.225,2) double 实际高于 tie→进位");
eq(roundN(0.125, 2), 0.12, "round(0.125,2) 精确 tie→偶 12");
eq(roundN(0.135, 2), 0.14, "round(0.135,2) double 实际 0.1349…→13?"); // 0.135 double = 0.134999…→ 0.13!
eq(roundN(1.00005, 4), 1.0001, "round(1.00005,4) double 高于 tie→进位");
eq(roundN(1.00015, 4), 1.0002, "round(1.00015,4) double 高于 tie→进位");
eq(roundN(60.96005, 4), 60.9601, "round(60.96005,4) double 高于 tie→进位");
eq(roundN(123.456, 6), 123.456, "round(123.456,6) 位数超出→原值");
eq(roundN(2.5, 0), 2, "round(2.5,0) tie→偶");
eq(roundN(3.5, 0), 4, "round(3.5,0) tie→偶");
eq(roundN(-2.5, 0), -2, "round(-2.5,0) tie→偶");
eq(roundN(0, 4), 0, "round(0,4)");
eq(roundN(-0.000001, 4), -0, "round(-1e-6,4) → -0.0");

// ---------- cdiv ----------
console.log("cdiv:");
eq(cdiv(10, 3), 4, "cdiv(10,3)=4");
eq(cdiv(9, 3), 3, "cdiv(9,3)=3");
eq(cdiv(-10, 3), -3, "cdiv(-10,3)=-3(Python -(-(-10)//3))");
eq(cdiv(15769.6, 128), 124, "cdiv(15769.6,128)=124 浮点安全");
eq(cdiv(0, 5), 0, "cdiv(0,5)=0");
eq(cdiv(7, 0), 0, "cdiv(7,0)=0 守卫");

// ---------- dget ----------
console.log("dget:");
eq(dget({ a: 1 }, "a", 9), 1, "dget 存在键");
eq(dget({ a: null }, "a", 9), null, "dget 显式 null 原样返回(≠??)");
eq(dget({}, "a", 9), 9, "dget 缺失键用 fallback");
eq(dget(null, "a", 9), 9, "dget null 对象用 fallback");

// ---------- fmtPct ----------
console.log("fmtPct:");
eq(fmtPct(0.9), "90%", 'f"{0.9:.0%}"');
eq(fmtPct(0.125), "12%", 'f"{0.125:.0%}" tie→偶');
eq(fmtPct(0.145), "14%", 'f"{0.145:.0%}"(double 14.4999…)');
eq(fmtPct(0.8765, 1), "87.6%", 'f"{0.8765:.1%}"(double 87.6499…)'  );

// ---------- common.normalizeModelKey / kvBytesPerToken ----------
console.log("common:");
const C = KVC.common;
eq(C.normalizeModelKey("Eco-Tech/Qwen3.5-27B_w8a8"), "qwen3.5-27b-w8a8", "normalizeModelKey 去org前缀+下划线");
eq(C.normalizeModelKey("  DeepSeek-V4-Flash "), "deepseek-v4-flash", "normalizeModelKey strip");
eq(C.GIB, 1073741824, "GIB=2^30");
eq(C.DEVICE_HBM_GB["950DT"], 96, "DEVICE_HBM_GB 950DT=96 GiB");
eq(C.DEVICE_HBM_GB["950PR"], 128, "DEVICE_HBM_GB 950PR=128 GiB");

// MLA / DSA-MLA 结构推导(原 override 表已删除)
const defaults = {
  kv_dtype_bytes_default: 2,
  kv_page_alignment_factor: 1.0,
};
let r;
// 纯 MLA:layers × (kv_lora_rank + qk_rope_head_dim) × dtype
r = C.kvBytesPerToken({ num_hidden_layers: 61, kv_lora_rank: 512, qk_rope_head_dim: 64 },
  "Kimi-K2.6", defaults, 0, "auto");
eq(r.bpt, 61 * (512 + 64) * 2, "MLA 结构 = 61 × 576 × 2");
eq(r.source.indexOf("mla_structural") === 0, true, "MLA 结构 source");
// DSA-MLA:再加 indexer 项(full indexer 层 × index_head_dim × index_num_key_heads × dtype)
r = C.kvBytesPerToken({ num_hidden_layers: 61, kv_lora_rank: 512, qk_rope_head_dim: 64,
  index_topk: 2048, index_head_dim: 128, index_num_key_heads: 64 },
  "DeepSeek-V3.2", defaults, 0, "auto");
eq(r.bpt, 61 * 576 * 2 + 61 * 128 * 64 * 2, "DSA-MLA 结构 = MLA + indexer");
// indexer_types 有 shared 层时只算 full 层
r = C.kvBytesPerToken({ num_hidden_layers: 4, kv_lora_rank: 512, qk_rope_head_dim: 64,
  index_topk: 2048, index_head_dim: 128, index_num_key_heads: 1,
  indexer_types: ["full", "shared", "full", "shared"] },
  "GLM-X", defaults, 0, "auto");
eq(r.bpt, 4 * 576 * 2 + 2 * 128 * 1 * 2, "indexer 只算 full 层(2/4)");
// 显式 fp8:MLA 与 indexer 同时减半
r = C.kvBytesPerToken({ num_hidden_layers: 10, kv_lora_rank: 512, qk_rope_head_dim: 64 },
  "X", defaults, 0, "fp8");
eq(r.bpt, 10 * 576 * 1, "MLA + fp8 → 每 token 576 B");

// 公式路径
const prof = { num_kv_layers: 38, num_hidden_layers: 40, num_key_value_heads: 8, head_dim: 128, mtp_num_layers: 1, has_linear_attention: false };
r = C.kvBytesPerToken(prof, "some-model", defaults, 0);
eq(r.bpt, 2 * 38 * 8 * 128 * 2 * 1.0, "mha_formula 数值");
eq(r.source, "mha_formula", "mha_formula source(spec=0)");
r = C.kvBytesPerToken(prof, "some-model", defaults, 3);
eq(r.bpt, 2 * 39 * 8 * 128 * 2 * 1.0, "spec>0 计入 MTP 层");
eq(r.source, "mha_formula_full_attn+mtp", "mtp source");
// hybrid 路径 source
const profHy = Object.assign({}, prof, { has_linear_attention: true });
r = C.kvBytesPerToken(profHy, "some-model", defaults, 0);
eq(r.source, "mha_formula(raw,page_align_per_combo)", "hybrid source");
// fallback
r = C.kvBytesPerToken({ num_hidden_layers: 4 }, "x", {}, 0);
eq(r.bpt, 131072.0, "fallback 128KiB");
eq(r.source, "fallback_default_128KiB", "fallback source");

// ---------- KV + Index Cache(visualizer 口径)----------
console.log("kvIndex:");
load("js/engine/kv_index.js");
const KI = KVC.kvIndex;
ok(KI, "kvIndex 模块已加载");
// 支持集合:覆盖全部模型（不再限制 33 模型白名单）
for (const n of ["GLM-5", "GLM-5.1", "GLM-5.2", "GLM-5.3", "Hy4-preview", "DeepSeek-V3.2",
  "Kimi-K2.5", "MiniMax-M3", "Qwen3-32B", "Qwen3.5-27B", "Step-5-Preview",
  "DeepSeek-V4.1-Flash-1017", "Ling-2.5-1T", "Ring-2.5-1T", "GLM-4.7",
  "Kimi-K3", "DeepSeek-Math-V2", "Qwen3.8-2B", "Step-3.5-Flash"]) {
  ok(KI.supports(n), `${n} 应支持 KV + Index`);
}

// 正交架构分类（5 大 KV 族 + 显存/分片特征）
{
  const cV41 = C.classifyArchitecture({ model_type: "deepseek_v41", kv_source_layer_ids: [2, 8], n_routed_experts: 384, vision_config: {} });
  eq(cV41.kv_family, "v41_cross_layer", "classifyArchitecture V4.1");
  eq(cV41.mem_traits.modality, "vl", "classifyArchitecture V4.1 VL");
  const cV4 = C.classifyArchitecture({ compress_ratios: [0, 4], n_routed_experts: 256 });
  eq(cV4.kv_family, "v4_compressed", "classifyArchitecture V4");
  const cSwa = C.classifyArchitecture({ model_type: "step5", sliding_window: 512, layer_types: ["full_attention", "sliding_attention"], moe_num_experts: 384 });
  eq(cSwa.kv_family, "swa_hybrid", "classifyArchitecture SWA hybrid");
  eq(cSwa.kv_traits.indexer, "step5_summary", "classifyArchitecture Step5 summary");
  const cLin = C.classifyArchitecture({ model_type: "bailing_hybrid", kv_lora_rank: 512, qk_rope_head_dim: 64, num_experts: 256 });
  eq(cLin.kv_family, "linear_hybrid", "classifyArchitecture LinearHybrid MLA");
  eq(cLin.kv_traits.attn_type, "mla", "classifyArchitecture LinearHybrid attn_type=mla");
  const cFull = C.classifyArchitecture({ model_type: "qwen3", hidden_size: 5120, num_attention_heads: 64, num_key_value_heads: 8 });
  eq(cFull.kv_family, "single_group_full", "classifyArchitecture Standard GQA");
  eq(cFull.mem_traits.ffn_type, "dense", "classifyArchitecture Dense FFN");
  eq(cFull.mem_traits.modality, "text", "classifyArchitecture Text");
}

// Kimi-K3 / Ling-2.5 (LinearHybrid-MLA) & Step-3.5-Flash (SWA) & V4.1 A2 非 packed
{
  const k3kvi = KI.compute({
    model_type: "kimi_linear", num_hidden_layers: 93, kv_lora_rank: 512, qk_rope_head_dim: 64,
    linear_attn_config: { kda_layers: Array.from({ length: 70 }, (_, i) => i), full_attn_layers: Array.from({ length: 23 }, (_, i) => 70 + i) },
  }, { tokens: 1024, sequences: 2, tp: 8, kvBytesPerElem: 2 });
  eq(k3kvi.family, "linear_mla_hybrid", "Kimi-K3 kvIndex 走 linear_mla_hybrid");
  eq(k3kvi.kvBytes, 2 * 1024 * 23 * 576 * 2, "Kimi-K3 仅计 23 个 full MLA 层");

  const s35kvi = KI.compute({
    model_type: "step3p5", num_hidden_layers: 45, head_dim: 128, sliding_window: 512,
    layer_types: Array.from({ length: 45 }, (_, i) => (i % 4 === 0 ? "full_attention" : "sliding_attention")),
  }, { tokens: 1024, sequences: 1, tp: 4, kvBytesPerElem: 2 });
  eq(s35kvi.family, "mixed_full_sliding_gqa", "Step-3.5-Flash kvIndex 走 mixed_full_sliding_gqa");
  // kvh=8, TP=4 -> local_kv_heads=2; full=12, sw=33
  eq(s35kvi.kvBytes, 1 * 2 * 2 * 128 * 2 * (12 * 1024 + 33 * 512), "Step-3.5-Flash resolveKvHeads=8");

  const v41A2 = KI.compute({
    model_type: "deepseek_v41", num_hidden_layers: 4, head_dim: 512, sliding_window: 128,
    compress_ratios: [0, 2, 0, 1], kv_source_layer_ids: [1, 3], index_head_dim: 128, candidate_source_layer_id: 3,
  }, { tokens: 1024, sequences: 2, tp: 8, kvBytesPerElem: 1, deviceFamily: "A2" });
  eq(v41A2.kvBytes, 2 * (4 * 128 * 1024 + (512 + 1024) * 1024), "V4.1 A2 deviceFamily 强制走非 packed BF16 (1024B)");
  eq(v41A2.indexBytes, 2 * (512 + 1024) * 130, "V4.1 A2 非 packed Index 130B/state（无 folded）");
}
const T = 131072, S = 8;
// DSA/MLA:GLM-5.2 结构(78 层,21 个 full indexer)
const glmCfg = {
  num_hidden_layers: 78, kv_lora_rank: 512, qk_rope_head_dim: 64,
  index_head_dim: 128, index_num_key_heads: 1,
  indexer_types: Array.from({ length: 78 }, (_, i) => (i < 21 ? "full" : "shared")),
};
let kr = KI.compute(glmCfg, { tokens: T, sequences: S, tp: 8, modelName: "GLM-5.2" });
eq(kr.family, "dsa_mla", "GLM 走 DSA/MLA");
eq(kr.kvBytes, S * T * 78 * 656, "GLM KV = 8×131072×78×656 (MLA 不除以 TP)");
eq(kr.indexBytes, S * T * 21 * 256, "GLM Index = 8×131072×21×256");
eq(kr.total, S * T * (78 * 656 + 21 * 256), "GLM KV + Index 合计");
// 无 indexer_types 时按全 full(与 layout_glm.py 一致)
kr = KI.compute({ num_hidden_layers: 61, kv_lora_rank: 512, qk_rope_head_dim: 64,
  index_head_dim: 128 }, { tokens: T, sequences: S, tp: 8, modelName: "DeepSeek-V3.2" });
eq(kr.family, "dsa_mla", "DSV3.2 走 DSA/MLA");
eq(kr.indexBytes, S * T * 61 * 256, "DSV3.2 index 层数 = 全部层(默认 BF16)");
// 纯 MLA(无 index_head_dim)
kr = KI.compute({ num_hidden_layers: 61, kv_lora_rank: 512, qk_rope_head_dim: 64 },
  { tokens: T, sequences: S, tp: 8, modelName: "DeepSeek-V3" });
eq(kr.family, "mla", "DSV3 走 MLA");
eq(kr.indexBytes, 0, "MLA 无 index cache");
// V4 结构:ratio∈{2,4} 的层挂 indexer
kr = KI.compute({ num_hidden_layers: 4, head_dim: 512, sliding_window: 128,
  compress_ratios: [0, 4, 128, 2], index_head_dim: 128 },
  { tokens: T, sequences: S, tp: 8, modelName: "DeepSeek-V4-Flash" });
eq(kr.family, "deepseek_v4_hybrid", "V4 走 compress_ratios");
eq(kr.kvBytes, S * (4 * 128 + 32768 + 1024 + 65536) * 512, "V4 KV 元素 (MLA 不除以 TP)");
eq(kr.indexBytes, S * (32768 + 65536) * (128 + 4), "V4 index = rate2 + rate4 层(含 scale)");

// V4.1 kv_source_layer_ids (含 r=1/r=2, A5 packed: SWA=544B/tok, MLA=320B/state, Index=68B/state)
kr = KI.compute({
  model_type: "deepseek_v41",
  num_hidden_layers: 4, head_dim: 512, sliding_window: 128,
  compress_ratios: [0, 2, 0, 1], kv_source_layer_ids: [1, 3], index_source_layer_ids: [0, 1, 2, 3],
  index_head_dim: 128,
}, { tokens: 1024, sequences: 2, tp: 8, modelName: "DeepSeek-V4.1-Flash-1017" });
eq(kr.kvBytes, 2 * (4 * 128 * 544 + (512 + 1024) * 320), "V4.1 A5 packed: SWA 544B/tok + MLA 320B/state（仅 kv_source_layer_ids）");
eq(kr.indexBytes, 2 * (512 + 1024) * 68, "V4.1 A5 packed: 仅 owns_k=kv_source_layer_ids 持有物理 Index 68B/state（不重复计非 source 层）");

// Hybrid block size + GLM-DSA effBpt + layerSplit 回归验证
load("js/engine/layout.js");
load("js/engine/layout_glm.js");
load("js/engine/layout_glm5_next.js");
load("js/engine/profile.js");
{
  const q27 = {
    linear_num_value_heads: 48, linear_value_head_dim: 128,
    linear_key_head_dim: 128, linear_num_key_heads: 16, linear_conv_kernel_dim: 4,
    head_dim: 256, num_key_value_heads: 4, mamba_ssm_dtype: "float32",
  };
  const [hbs, , align] = KVC.layout.resolveHybridBlockSize(q27, 2, defaults, 0, "auto");
  eq(hbs, 896, "Qwen3.5-27B TP=2 hybrid block_size = 896 (conv+ssm, K+V)");
  eq(align, 1.0, "hybrid pad alignment = 1.0");

  const glmLay = KVC.layoutGlm.glmDsaLayout({
    model_type: "glm_moe_dsa", kv_lora_rank: 512, qk_rope_head_dim: 64,
    index_head_dim: 128, num_hidden_layers: 78, mtp_num_layers: 1,
  }, defaults, 128, 17408, { maxModelLen: 131072, runtimeSpecTokens: 0, enableSparseLiC8: true });
  eq(glmLay.effective_bytes_per_token, 78 * ((512 + 64) * 2 + 128 + 2),
    "GLM-DSA effective_bytes_per_token 不再错除 effLayers");

  const [qnKv, qnLin] = KVC.profile.layerSplit({ model_type: "qwen3_next" }, 48);
  eq(qnKv, 12, "Qwen3-Next 缺省 full_attention_interval=4 → 12 full 层");
  eq(qnLin, 36, "Qwen3-Next → 36 linear 层");
}
// Qwen3.5 linear + full:只有 full 层计 per-token KV
kr = KI.compute({ num_hidden_layers: 64, num_key_value_heads: 4, head_dim: 256,
  layer_types: Array.from({ length: 64 }, (_, i) => (i % 4 === 0 ? "full_attention" : "linear_attention")) },
  { tokens: T, sequences: S, tp: 8, modelName: "Qwen3.5-27B" });
eq(kr.family, "qwen_linear_full_hybrid", "Qwen3.5 走 linear+full");
eq(kr.kvBytes, S * T * 16 * 2 * 1 * 256, "Qwen3.5 只计 16 个 full 层");
// MiniMax MSA:全层 KV + sparse 层 index
kr = KI.compute({ num_hidden_layers: 60, num_key_value_heads: 4, head_dim: 128,
  sparse_attention_config: { use_sparse_attention: true, sparse_index_dim: 128,
    sparse_attention_freq: [0, 0, 0].concat(Array(57).fill(1)) } },
  { tokens: T, sequences: S, tp: 8, modelName: "MiniMax-M3" });
eq(kr.family, "minimax_msa", "MiniMax M3 走 MSA");
eq(kr.kvBytes, S * T * (57 + 3 * 2) * 2 * 1 * 128, "M3 KV 密集层保留 BF16");
eq(kr.indexBytes, S * T * 57 * 128, "M3 index = 57 个 sparse 层");
// standard GQA
kr = KI.compute({ num_hidden_layers: 64, num_key_value_heads: 8, head_dim: 128 },
  { tokens: T, sequences: S, tp: 8, modelName: "Qwen3-32B" });
eq(kr.family, "standard_gqa", "Qwen3-32B 走 GQA");
eq(kr.kvBytes, S * T * 64 * 2 * 1 * 128, "GQA KV");
eq(kr.indexBytes, 0, "GQA 无 index cache");
// 嵌套 config(text_config)兼容
kr = KI.compute({ text_config: { num_hidden_layers: 4, num_key_value_heads: 2, head_dim: 64 } },
  { tokens: 100, sequences: 2, tp: 1 });
eq(kr.family, "standard_gqa", "text_config 解包");
eq(kr.kvBytes, 2 * 100 * 4 * 2 * 2 * 64, "嵌套 config GQA KV");

// ---------- device ----------
console.log("device:");
const D = KVC.device;
eq(D.normalizeDeviceFamily("A2"), "A2", "family A2");
eq(D.normalizeDeviceFamily("Atlas 800I A3"), "A3", "family Atlas 800I A3");
eq(D.normalizeDeviceFamily("a5"), "A5", "family a5→A5");
eq(D.normalizeDeviceFamily("950PR"), "A5", "family 950PR→A5");
eq(D.normalizeDeviceFamily("A5-DT"), "A5", "family A5-DT→A5");
eq(D.normalizeDeviceFamily("npu"), null, "family 未识别→null");
eq(D.deviceHbmKey("A2"), "A2", "hbmKey A2(显示名)");
eq(D.deviceHbmKey("a3"), "A3", "hbmKey a3→A3");
eq(D.deviceHbmKey("950PR"), "950PR", "hbmKey 950PR");
eq(D.deviceHbmKey("950DT"), "950DT", "hbmKey 950DT");
eq(D.deviceHbmKey("A5 DT"), "950DT", "hbmKey 'A5 DT' 空格剥离→950DT");
eq(D.diesPerCard("A3"), 2, "A3 双 die");
eq(D.diesPerCard("A2"), 1, "A2 单 die");
eq(D.diesPerCard(null), 1, "未知设备单 die");
let w = D.resolveWorldSize(8, "Atlas 800I A3");
eq(w.world_size, 16, "A3×8卡→world 16");
eq(w.dies_per_card, 2, "A3 dies=2");
w = D.resolveWorldSize(8, "a2");
eq(w.world_size, 8, "A2×8卡→world 8");
throwsMsg(() => D.resolveWorldSize(0, "a2"), "卡数≤0 抛错", "num_cards must be positive");

// ---------- chat 模板 token 增量 ----------
// 按模型族（model_type）分表；未登记的族返回 null（未校准），none 恒 0。
//   DeepSeek-V4：thinking 开 83、关 4（2026-10-30 实测）
//   DeepSeek-V4.1：thinking 开 30（bench 反算 16,414 − 16,384）、关未校准 → null
eq(C.chatTemplateTokens("none", "deepseek_v4"), 0, "模板 none → 0（V4）");
eq(C.chatTemplateTokens("none", "deepseek_v41"), 0, "模板 none → 0（V4.1）");
eq(C.chatTemplateTokens("none", "qwen3_5"), 0, "模板 none → 0（任意族）");
eq(C.chatTemplateTokens("chat-thinking", "deepseek_v4"), 83, "V4 chat-thinking → 83");
eq(C.chatTemplateTokens("chat-no-thinking", "deepseek_v4"), 4, "V4 chat-no-thinking → 4");
eq(C.chatTemplateTokens("chat-thinking", "deepseek_v41"), 30, "V4.1 chat-thinking → 30");
eq(C.chatTemplateTokens("chat-no-thinking", "deepseek_v41"), null,
  "V4.1 chat-no-thinking 未校准 → null");
eq(C.chatTemplateTokens("chat-thinking", "qwen3_5"), null,
  "未登记族 chat-thinking → null（不再误用 DSV4 的 83）");
eq(C.chatTemplateTokens("chat-thinking", ""), null, "空族名 → null");
eq(C.chatTemplateTokens("", "deepseek_v4"), 0, "空模板模式 → 0");
eq(C.chatTemplateTokens(undefined, "deepseek_v4"), 0, "undefined 模式 → 0");
eq(C.chatTemplateTokens("unknown-mode", "deepseek_v4"), null, "未知模式 → null");
eq(C.CHAT_TEMPLATE_TOKENS.deepseek_v4["chat-thinking"], 83, "V4 常量 thinking=83");
eq(C.CHAT_TEMPLATE_TOKENS.deepseek_v41["chat-thinking"], 30, "V4.1 常量 thinking=30");

// ---------- latex: 离线 LaTeX 数学渲染器 ----------
console.log("latex:");
{
  const L = KVC.latex;
  const htmlFrac = L.render(String.raw`\left\lfloor \frac{N_{\text{可用}} - B_P}{B_R} \right\rfloor \times \text{DP}`);
  const visFrac = htmlFrac.replace(/data-tex="[^"]*"/g, "");
  ok(htmlFrac.includes('class="kvc-math"') && htmlFrac.includes("data-tex="), "latex.render 包含 kvc-math 与 data-tex");
  ok(visFrac.includes('class="m-frac"') && visFrac.includes('class="m-num"') && visFrac.includes('class="m-den"'), "latex.render 渲染分数");
  ok(visFrac.includes("m-delim m-tall") && visFrac.includes("⌊") && visFrac.includes("⌋"), "latex.render 渲染自适应 floor 定界符");
  ok(visFrac.includes("×") && visFrac.includes("DP"), "latex.render 渲染乘法与中文/罗马文文本");
  ok(!/\\[A-Za-z]+/.test(visFrac), "latex.render 可见 HTML 无未解析的反斜杠命令残留");

  const htmlLim = L.render(String.raw`\sum_{g=1}^{6} x_g^2 + \max_{L \in [1, 100]} B(L)`, { display: true });
  const visLim = htmlLim.replace(/data-tex="[^"]*"/g, "");
  ok(htmlLim.includes("kvc-math-block") && visLim.includes("m-op-limits") && visLim.includes("∑") && visLim.includes("max"),
    "latex.render display 模式渲染 sum/max 上下标限");
  ok(visLim.includes("m-subsup"), "latex.render 同时带下标与上标时渲染 m-subsup");

  const htmlEsc = L.render(String.raw`\text{<script> & "} \le a < b`);
  const visEsc = htmlEsc.replace(/data-tex="[^"]*"/g, "");
  ok(!visEsc.includes("<script>") && visEsc.includes("&lt;script&gt;") && visEsc.includes("&amp;"),
    "latex.render 对特殊字符正确做 HTML 转义");
}

console.log(`\nunit: ${passed} passed, ${failed} failed`);
process.exit(failed ? 1 : 0);
