/* formula_verify.mjs — 100% 纯源码公式与多架构数学推导验证（零实测拟合）。
   覆盖：
     1. pool_solver 统一五步表（V4 / V4.1 Async 与 Sync 精确逐位对账）
     2. 锯齿生命周期峰值（V4.1: 171 @ L=17,412; V4: 204 @ L=17,463）
     3. V4 多 Chunk 峰值（13,518 > Check① 13,515）与 Decode-1 并发槽位挤占（869 块 @ 75 Decode）
     4. 启动指标 kv_cache_size 使用完整 N（V4.1 N=6,566 → 708,459; V4 N=28,391 → 462,364）
     5. layout_v4 in_flight_tokens = asyncDepth × mnbts 与 evalV4Branch 一致
     6. GLM-DSA index_topk_freq / index_topk_pattern / FP8 4B scale / MTP Indexer
     7. MiniMax-M3 MSA 复制索引（不除以 TP）
     8. Step-5 FP8 Index Summary 与 Ascend V2 共享多组物理池
     9. LinearHybrid launchBlockSize > 128 与 mamba_cache_mode="all" 对齐
    10. checkpoint.js 新增 4 个 MLA 模型复制规则与 useSequenceParallelMoe
    11. solveMaxSingleSeqLen 精确单请求最长上下文求解

   运行: node test/kv-calculator/formula_verify.mjs */
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "frontend", "kv-calculator");
const load = (rel) => require(path.join(root, rel));

[
  "js/engine/util.js",
  "js/engine/data.js",
  "js/engine/common.js",
  "js/engine/device.js",
  "js/engine/profile.js",
  "js/engine/layout.js",
  "js/engine/pool_solver.js",
  "js/engine/layout_v4.js",
  "js/engine/layout_v41.js",
  "js/engine/layout_glm.js", "js/engine/layout_glm5_next.js",
  "js/engine/kv_index.js",
  "js/engine/analysis.js",
  "js/engine/pp.js",
  "js/engine/evaluate.js",
  "js/checkpoint.js",
  "js/mem_model.js",
  "js/models.js",
  "js/visualizer_catalog.js",
  "js/catalog.js",
].forEach(load);

const KVC = globalThis.KVC;
const PS = KVC.poolSolver;
KVC.catalog.installOfficialVariants();
KVC.catalog.patchGeneratedModels();

let passed = 0, failed = 0;
function eq(actual, expected, msg) {
  if (Object.is(actual, expected)) passed++;
  else { failed++; console.error(`  FAIL ${msg}: got ${String(actual)}, want ${String(expected)}`); }
}
function ok(cond, msg) {
  if (cond) passed++;
  else { failed++; console.error(`  FAIL ${msg}`); }
}

// 1. V4 统一五步表（block_size=32, spec=5）
console.log("1. V4 统一五步表 & 锯齿峰值 & Chunk-2 & Decode-1:");
{
  const sdV4 = { mla_block: 32, swa_block: 32, c4_block: 2, c128_block: 4, window: 128, c4_window: 8, c128_window: 128 };
  const groupsV4 = PS.buildV4Groups(sdV4);
  eq(PS.evalGroupsHeldAt(groupsV4, 16467, 5, true, 0).total, 194, "V4 Async L=16,467 held = 194");
  eq(PS.evalGroupsHeldAt(groupsV4, 16979, 5, true, 0).total, 198, "V4 Async L=16,979 held = 198");
  eq(PS.evalGroupsHeldAt(groupsV4, 17000, 5, true, 0).total, 197, "V4 Async L=17,000 held = 197");
  eq(PS.evalGroupsHeldAt(groupsV4, 17491, 5, true, 0).total, 202, "V4 Async L=17,491 held = 202");
  eq(PS.evalGroupsHeldAt(groupsV4, 17491, 5, false, 0).total, 198, "V4 Sync  L=17,491 held = 198 (need=17501, proc=17490)");

  const lifeV4 = PS.evalDecodeLifetimeStats(groupsV4, 16467, 1024, 5, true, 0);
  // Last prompt position only reserves draft lookahead. For async decode
  // the final pending step has 5 placeholders in addition to its sample.
  const at = (need, done) => {
    const sw = (bs, win) => Math.ceil(need / bs) - Math.floor((done - win + 1) / bs);
    return Math.ceil(need / 128) + Math.ceil(need / 4096)
      + 2 * sw(32, 128) + sw(2, 8) + sw(4, 128);
  };
  eq(lifeV4.start_held, at(16467 + 5, 16466), "V4 remote prefill");

  eq(lifeV4.end_held, at(17490 + 5 + 5 + 5, 17488), "V4 final asynchronous verification");
  eq(lifeV4.peak_held, 204, "V4 周期锯齿峰 peak_held = 204");
  eq(lifeV4.sawtooth_delta, 0, "V4 final verification reaches the peak");

  // Chunk-2 peak (13,518 > Check① 13,515) & Decode-1 @ 75 decodes (869 blocks)
  const admIdle = PS.evalAdmissionAndChunkPeak(groupsV4, 16467, 0, {
    inFlightCap: 32768, maxModelLen: 500000, mnbts: 16384, draftSlots: 4, spec: 5, asyncOn: true, runningDecodes: 0,
  });
  eq(admIdle.check1, 13515, "V4 Check① = 13,515");
  eq(admIdle.multi_chunk_peak, 13518, "V4 Chunk-2 peak = 13,518 (+3 over Check①)");
  eq(admIdle.required, 13518, "V4 admission required = 13,518");

  const adm75 = PS.evalAdmissionAndChunkPeak(groupsV4, 16467, 0, {
    inFlightCap: 32768, maxModelLen: 500000, mnbts: 16384, draftSlots: 4, spec: 5, asyncOn: true, runningDecodes: 75,
  });
  eq(adm75.decode1_peak, 869, "V4 Decode-1 @ 75 running decodes = 869 blocks (scheduler.py:808 槽位挤占)");

  // 单请求最长 token 精确反求（N=28,391 → ~213k，不再误报 500,000）
  const smV4 = PS.solveMaxSingleSeqLen(groupsV4, 28390, {
    maxModelLen: 500000, spec: 5, asyncOn: true, inFlightCap: 32768,
  });
  ok(smV4.max_tokens > 200000 && smV4.max_tokens < 230000,
    `V4 N=28,391 单请求最长 token ≈ 213k (算得 ${smV4.max_tokens}，远小于旧误报 500,000)`);

  // 启动日志 kv_cache_size 用完整 N = 28,391 (kv_cache_utils.py:1094)
  const flash0731 = KVC.MODELS.families.find((f) => f.name === "DeepSeek")
    .models.find((m) => m.name === "DeepSeek-V4-Flash-0731");
  const v4ExactN = KVC.evaluate.evaluateFromConfig({
    model: flash0731.name, quantization: "fp8", device_type: "950DT", num_npus: 4,
    input_len: 16467, output_len: 1024, chat_template: "none",
    kv_cache_dtype: "fp8", kv_cache_memory_gb: (28391 * 592000 + 1024) / (1024 ** 3),
    serving: { tp: 4, ep: 4, max_model_len: 500000, max_num_seqs: 128, max_num_batched_tokens: 16384,
      block_size: 32, num_speculative_tokens: 5, async_scheduling: true },
    model_config: flash0731.model_config, spec_method: "dspark", checkpoint_weight_gb_per_npu: 42.67,
  }, {}).combinations[0];
  eq(v4ExactN.num_blocks, 28391, "V4 给定 N=28,391");
  eq(v4ExactN.kv_cache_size, 462364, "V4 kv_cache_size 使用完整 N=28,391 → 462,364 tokens (0 token 误差)");
  eq(v4ExactN.v4_layout.in_flight_tokens, 32768, "layout_v4.in_flight_tokens = asyncDepth(2) × 16,384 = 32,768");
}

// 2. V4.1 锯齿峰值、防抢占边界与启动 kv_cache_size
console.log("2. V4.1 锯齿峰值 & N=6,566 kv_cache_size & N=6,450 抢占边界:");
{
  const groupsV41 = PS.buildV41Groups(128, 128, 11, true);
  const lifeV41 = PS.evalDecodeLifetimeStats(groupsV41, 16414, 1024, 5, true, 0);
  eq(lifeV41.start_held, 152, "V4.1 start_held = 152");
  eq(lifeV41.end_held, 160, "V4.1 end_held = 160");
  eq(lifeV41.peak_held, 171, "V4.1 peak_held = 171");
  eq(lifeV41.sawtooth_delta, 11, "V4.1 sawtooth_delta = 11");

  // N=6,450, mnbts=2048: 38×171 = 6,498 > 6,449 → 锯齿安全并发必 ≤ 37（不能误报 38）
  const adm6450 = PS.evalAdmissionAndChunkPeak(groupsV41, 16414, 0, {
    inFlightCap: 4096, maxModelLen: 131072, mnbts: 2048, draftSlots: 4, spec: 5, asyncOn: true,
  });
  const tiers6450 = PS.solveConcurrencyTiers(6449, adm6450.required, 0, lifeV41, 80);
  ok(tiers6450.eff_sawtooth_safe <= 37, `V4.1 N=6,450 锯齿安全并发(${tiers6450.eff_sawtooth_safe}) ≤ 37（拦截 38×171 抢占）`);
  eq(tiers6450.eff_admission_wave1, 37, "V4.1 N=6,450 Wave-1 受 ⌊6449/171⌋=37 封顶");

  // 启动日志 kv_cache_size 使用完整 N=6,566 (mml=500,000, mnbts=4,096) → 708,459 tokens
  const v41 = KVC.MODELS.families.find((f) => f.name === "DeepSeek")
    .models.find((m) => m.name === "DeepSeek-V4.1-Flash-1017");
  const v41ExactN = KVC.evaluate.evaluateFromConfig({
    model: v41.name, quantization: "fp8", device_type: "950DT", num_npus: 8,
    input_len: 16414, output_len: 1024, chat_template: "none",
    kv_cache_memory_gb: (6566 * 462848 + 1024) / (1024 ** 3),
    serving: { tp: 1, dp: 8, ep: 8, max_model_len: 500000, max_num_seqs: 80,
      max_num_batched_tokens: 4096, block_size: 128, num_speculative_tokens: 5, async_scheduling: true },
    model_config: v41.model_config, spec_method: "dspark", checkpoint_weight_gb_per_npu: 44.904,
  }, {}).combinations[0];
  eq(v41ExactN.num_blocks, 6566, "V4.1 给定 N=6,566");
  eq(v41ExactN.kv_cache_size, 708459, "V4.1 kv_cache_size 使用完整 N=6,566 → 708,459 tokens (0 token 误差)");
  // 单请求最长 token 须扣除 1 state + 11×swaCap（远小于 6566×128 = 840,448）
  eq(v41ExactN.single_max_tokens, 500000, `V4.1 N=6,566 (mml=500k) single_max = ${v41ExactN.single_max_tokens}`);
  const smSmallV41 = PS.solveMaxSingleSeqLen(groupsV41, 500, {
    maxModelLen: 500000, spec: 5, asyncOn: true, inFlightCap: 8192,
  });
  ok(smSmallV41.max_tokens < 500 * 128 / 2,
    `V4.1 小池 U=500 精确计入 11 组 SWA，最长 token=${smSmallV41.max_tokens}（非 64,000）`);
}

// 3. GLM-DSA: index_topk_freq / pattern / FP8 scale / MTP Indexer
console.log("3. GLM-DSA index_topk_freq & FP8 scale & MTP Indexer:");
{
  const defaults = KVC.common.loadMemoryDefaults();
  // index_topk_freq=4, offset=3 on 78 layers → layers 0,1,2,6,10,...,74 → 21 full layers (matches GLM-5.2)
  const cntFreq = KVC.common.countDsaIndexerLayers({ index_topk_freq: 4, index_skip_topk_offset: 3 }, 78);
  eq(cntFreq.full, 21, "index_topk_freq=4, offset=3 (78 层) → 21 full 层");
  eq(cntFreq.source, "index_topk_freq", "source = index_topk_freq");

  const cntPat = KVC.common.countDsaIndexerLayers({ index_topk_pattern: "FFSSFFSS" }, 8);
  eq(cntPat.full, 4, "index_topk_pattern FFSSFFSS → 4 full 层");

  // Ascend 量化 latent 每 128 维保存一个 FP32 scale，主缓存与索引精度独立。
  const layFp8 = KVC.layoutGlm.glmDsaLayout({
    model_type: "glm_moe_dsa", kv_lora_rank: 512, qk_rope_head_dim: 64,
    index_head_dim: 128, num_hidden_layers: 10, mtp_num_layers: 1,
  }, defaults, 128, 17408, { kvCacheDtype: "fp8", runtimeSpecTokens: 2 });
  eq(layFp8.main_per_token_bytes, 512 + 64 * 2 + 4 * 4, "C8 主缓存保留 RoPE 和 FP32 scale");
  eq(layFp8.indexer_scale_per_token_bytes, 0, "默认索引不跟随主缓存量化");
  eq(layFp8.effective_bytes_per_token, 11 * (656 + 256), "FP8 主缓存与 BF16 索引独立计费");
}

// 4. MiniMax-M3 MSA 复制索引（不除以 TP）
console.log("4. MiniMax-M3 MSA 复制索引 (TP 不切分):");
{
  const m3Cfg = {
    architectures: ["MiniMaxM3SparseForCausalLM"], model_type: "minimax_m3_vl",
    hidden_size: 6144, num_hidden_layers: 60, num_attention_heads: 64,
    num_key_value_heads: 4, head_dim: 128, vocab_size: 200064,
    intermediate_size: 3072, num_local_experts: 128, n_shared_experts: 1, num_experts_per_tok: 4,
    max_position_embeddings: 1048576,
    sparse_attention_config: {
      use_sparse_attention: true,
      sparse_index_dim: 128,
      sparse_attention_freq: [0, 0, 0].concat(Array(57).fill(1)),
    },
  };
  const evTp4 = KVC.evaluate.evaluateFromConfig({
    model: "MiniMax-M3", quantization: "w8a8", device_type: "950DT", num_npus: 4,
    input_len: 16384, output_len: 1024, chat_template: "none", kv_cache_memory_gb: 20,
    serving: { tp: 4, ep: 4, max_model_len: 131072, block_size: 128, num_speculative_tokens: 0 },
    model_config: m3Cfg, checkpoint_weight_gb_per_npu: 40,
  }, {}).combinations[0];
  // GQA per rank: 60 * 2 * (4/4) * 128 * 2 = 30,720 B/tok; MSA index replicated: 57 * 1 * 128 * 2 = 14,592 B/tok
  eq(evTp4.runtime_meta.msa_sparse_layers, 57, "MiniMax-M3 sparse layers = 57");
  eq(evTp4.runtime_meta.msa_index_bpt_per_rank, 57 * 128 * 2, "MiniMax-M3 MSA index = 57×128×2 = 14,592 B (TP复制)");
  eq(evTp4.bytes_per_block, 128 * (30720 + 14592), "MiniMax-M3 bytes_per_block = 128 × (GQA/TP + MSA_idx)");
}

// 5. V2 runner 本身不能决定共享条件。
console.log("5. Step-5 FP8 Summary & 多组预算:");
{
  const step5 = KVC.catalog.visibleFamilies().flatMap((f) => f.models).find((m) => m.name === "Step-5-Preview");
  const evaluate = (overrides) => KVC.evaluate.evaluateFromConfig({
    model: step5.name, quantization: "fp8", device_type: "950DT", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none",
    serving: { tp: 8, ep: 8, max_model_len: 65536, block_size: 128, num_speculative_tokens: 0 },
    model_config: step5.model_config, checkpoint_weight_gb_per_npu: 40,
    ...overrides,
  }, {}).combinations[0];
  const auto = evaluate({});
  const manual = evaluate({kv_cache_memory_gb: 20});
  const separate = evaluate({kv_cache_memory_gb: 20, shared_kv_backing: false});
  eq(auto.runtime_meta.step5_summary_bpt_per_rank, 23 * 32, "Step-5 FP8 summary = 23 × 32");
  eq(auto.runtime_meta.sliding_window.kv_backing_mode, "shared_backing", "默认共享池");
  const stride = 23 * 128 * (192 * 4 + 32);
  eq(manual.bytes_per_block, stride, "Full + summary 共用 id");
  eq(manual.num_blocks, Math.floor(20 * 2 ** 30 / stride), "手动池容量");
  eq(manual.runtime_meta.allocated_bytes, manual.num_blocks * stride, "物理池按最大组计费");
  eq(manual.runtime_meta.feasibility.physical_fit, true, "无重复物理开销");
  eq(separate.runtime_meta.sliding_window.kv_backing_mode, "per_layer_scaled", "非共享池单独折算");
  eq(separate.runtime_meta.physical_bytes_per_block, stride + (69 + 23) * 128 * 768,
    "非共享时计入 69 层滑窗和 23 层环形页");
  ok(separate.num_blocks < manual.num_blocks, "非共享布局池容量较少");
  ok(separate.runtime_meta.allocated_bytes <= 20 * 2 ** 30, "手动预算也约束非共享物理池");
}

// 6. LinearHybrid launchBlockSize & mambaCacheMode="all" & BailingV2_5 ssm_only
console.log("6. LinearHybrid block_size 对齐 (interface.py:895-929):");
{
  const defaults = KVC.common.loadMemoryDefaults();
  const q27 = {
    linear_num_value_heads: 48, linear_value_head_dim: 128,
    linear_key_head_dim: 128, linear_num_key_heads: 16, linear_conv_kernel_dim: 4,
    head_dim: 256, num_key_value_heads: 4, mamba_ssm_dtype: "float32",
  };
  const [bs256] = KVC.layout.resolveHybridBlockSize(q27, 2, defaults, 0, "auto", { launchBlockSize: 256 });
  eq(bs256, 1024, "launchBlockSize=256 对齐 → 4 × 256 = 1,024 (原写死 K=128 得出 896)");
  const [bsAll] = KVC.layout.resolveHybridBlockSize(q27, 2, defaults, 0, "auto", { mambaCacheMode: "all", mambaChunkSize: 256 });
  eq(bsAll, 1024, "mambaCacheMode='all' (chunk=256) → lcm(256,128)=256 对齐 = 1,024");

  const b25Bf16 = {
    linear_num_value_heads: 64, linear_value_head_dim: 128,
    linear_key_head_dim: 128, linear_num_key_heads: 64, linear_conv_kernel_dim: 0,
    kv_lora_rank: 512, qk_rope_head_dim: 64,
  };
  const [bsB25Bf16, srcB25Bf16] = KVC.layout.resolveHybridBlockSize(b25Bf16, 8, defaults, 0, "auto");
  ok(srcB25Bf16.includes("ssm_only"), `BailingV2_5 ck=0 走 ssm_only (${srcB25Bf16})`);
  eq(bsB25Bf16, 256, "BailingV2_5 TP8 bf16(默认) ssm_only block_size = 256");
  const [bsB25Fp32] = KVC.layout.resolveHybridBlockSize(
    Object.assign({}, b25Bf16, { mamba_ssm_dtype: "float32" }), 8, defaults, 0, "auto");
  eq(bsB25Fp32, 512, "BailingV2_5 TP8 显式 float32 ssm_only block_size = 512");
}

// 7. checkpoint.js: 4 个 MLA 模型分片 + useSequenceParallelMoe
console.log("7. checkpoint.js MLA 分片 & useSequenceParallelMoe:");
{
  const CP = KVC.checkpoint;
  for (const mt of ["kimi_k2", "kimi_linear", "bailing_hybrid", "hy_v4"]) {
    const r = CP.rowsFromTensors([
      { name: "model.layers.0.self_attn.q_a_proj.weight", dtype: "BF16", shape: [64, 64], bytes: 8192 },
      { name: "model.layers.0.self_attn.kv_a_proj_with_mqa.weight", dtype: "BF16", shape: [32, 64], bytes: 4096 },
      { name: "model.layers.0.self_attn.o_proj.weight", dtype: "BF16", shape: [128, 64], bytes: 16384 },
    ], { tp: 8, ep: 8, isMoe: true, mainLayers: 1, modelType: mt });
    const qRow = r.rows.find((x) => String(x.module || x.mod || "").includes("q_a_proj"));
    const kvRow = r.rows.find((x) => String(x.module || x.mod || "").includes("kv_a_proj_with_mqa"));
    const oRow = r.rows.find((x) => String(x.module || x.mod || "").includes("o_proj"));
    eq(qRow.per_bytes, 8192, `${mt} q_a_proj 复制 (全量 8192 B)`);
    eq(kvRow.per_bytes, 4096, `${mt} kv_a_proj_with_mqa 复制 (全量 4096 B)`);
    eq(oRow.per_bytes, 2048, `${mt} o_proj 按 TP8 切分 (2048 B)`);
  }
  const spOff = CP.rowsFromTensors([{ name: "model.layers.0.mlp.shared_experts.gate_proj.weight", dtype: "BF16", shape: [64, 64], bytes: 8192 }],
    { tp: 8, ep: 8, isMoe: true, mainLayers: 1, modelType: "deepseek_v41", useSequenceParallelMoe: false });
  const spOn = CP.rowsFromTensors([{ name: "model.layers.0.mlp.shared_experts.gate_proj.weight", dtype: "BF16", shape: [64, 64], bytes: 8192 }],
    { tp: 8, ep: 8, isMoe: true, mainLayers: 1, modelType: "deepseek_v41", useSequenceParallelMoe: true });
  eq(spOff.rows[0].per_bytes, 1024, "useSequenceParallelMoe=false → shared_experts ÷TP8");
  eq(spOn.rows[0].per_bytes, 8192, "useSequenceParallelMoe=true → shared_experts 复制 (全量)");
}

// 8. Phase 1 修复回归：V4.1 A2 非 packed、pool_solver 超长 chunk 峰值、D_adm k×bs+1 边界、PP 频率偏移、Dense/VL 激活
console.log("8. V4.1 A2/A3 + pool_solver 边界 + PP 偏移 + Dense/VL 激活:");
{
  // 8.1 DeepSeek-V4.1-Flash 在 A2 + auto 与 950DT + bf16 均走非 packed BF16 (540,928 B), 仅 950DT + auto 走 packed (462,848 B)
  const v41 = KVC.catalog.visibleFamilies().flatMap((f) => f.models).find((m) => m.name === "DeepSeek-V4.1-Flash");
  const evalV41 = (dev, kvDt) => KVC.evaluate.evaluateFromConfig({
    model: v41.name, quantization: "w8a8", device_type: dev, num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none", kv_cache_dtype: kvDt,
    serving: { tp: 8, ep: 8, max_model_len: 131072, block_size: 128, num_speculative_tokens: 0 },
    model_config: v41.model_config, checkpoint_weight_gb_per_npu: 25,
  }, {}).combinations[0];
  const rA2Auto = evalV41("A2", "auto");
  const rA5Auto = evalV41("950DT", "auto");
  const rA5Bf16 = evalV41("950DT", "bf16");
  eq(rA2Auto.bytes_per_block, 540928, "V4.1 A2 w8a8 auto → 非 packed BF16 页 540,928 B");
  eq(rA2Auto.v41_layout.uses_a5_packed_cache, false, "V4.1 A2 uses_a5_packed_cache = false");
  eq(rA5Auto.bytes_per_block, 462848, "V4.1 950DT w8a8 auto → A5 packed 页 462,848 B");
  eq(rA5Auto.v41_layout.uses_a5_packed_cache, true, "V4.1 950DT auto uses_a5_packed_cache = true");
  eq(rA5Bf16.bytes_per_block, 462848, "V4.1 950DT 强制 packed");
  eq(rA5Bf16.v41_layout.uses_a5_packed_cache, true, "V4.1 950DT bf16 uses_a5_packed_cache = true");

  // 8.2 pool_solver 超长 prompt (500k) + 小 mnbts (192) → chunks=2605, 不再在 1024 截断
  const groupsSwa = PS.buildV41Groups(128, 128, 10, true);
  const longAdm = PS.evalAdmissionAndChunkPeak(groupsSwa, 500000, 0, {
    inFlightCap: 384, maxModelLen: 1048576, mnbts: 192, draftSlots: 0, spec: 0, asyncOn: true,
  });
  const longRes = PS.evalPrefillResidentBlocks(groupsSwa, 500000, 0);
  eq(longAdm.chunks, 2605, "pool_solver 500k/192 chunks = 2,605 (不被 maxIters=1024 截断)");
  ok(longAdm.multi_chunk_peak >= longRes.total,
    `multi_chunk_peak(${longAdm.multi_chunk_peak}) >= resident(${longRes.total})`);

  // 8.3 evalDecodeRemoteAdmBlocks 有状态模型 L_in = k*bs + 1 边界用 extLen = L_in - 1
  const linG = PS.buildLinearOrSwaGroups(128, 1, 0, 0, 5);
  const remEdge = PS.evalDecodeRemoteAdmBlocks(linG, 1281, 1280, 0);
  eq(remEdge.full_blocks, 10, "needTruncate 时 L_in=1281 (ext=1280) 远端 full 准入为 10 块（非 11 块）");
  eq(remEdge.total, 15, "remote_adm total = 10 + 5 = 15");

  // 8.4 PP=2 下 index_topk_freq=4, offset=3 对 78 层两级之和精确等于 21
  const profGlm = {
    num_hidden_layers: 78, index_topk_freq: 4, index_skip_topk_offset: 3,
    kv_lora_rank: 512, qk_rope_head_dim: 64, index_head_dim: 128,
  };
  const part2 = KVC.pp.resolvePartition(null, 78, 2);
  const views2 = KVC.pp.stageViews(profGlm, part2);
  const c0 = KVC.common.countDsaIndexerLayers(views2[0], views2[0].num_hidden_layers).full;
  const c1 = KVC.common.countDsaIndexerLayers(views2[1], views2[1].num_hidden_layers).full;
  eq(c0 + c1, 21, `PP=2 全局步长切片 full indexer 之和 (${c0}+${c1}) === 21`);

  // 8.5 Dense FFN & VL 视觉激活建模，mnbts=0 仍归 0
  const mDense = KVC.memModel.activationParts({ hidden: 5120, intermediateSize: 25600, tp: 4, mnbts: 8192, isMoe: false });
  ok(mDense.ffnBytes === 2 * 2 * (25600 / 4) * 8192, "Dense FFN 中间激活字节精确等于 2×2×(inter/TP)×mnbts");
  const mVl = KVC.memModel.activationParts({ hidden: 5120, intermediateSize: 25600, tp: 4, mnbts: 8192, isMoe: false, visionHidden: 1152, visionInter: 4304, visionHeads: 16, visionTokens: 1024 });
  ok(mVl.visionBytes > 0 && mVl.total > mDense.total, "VL 视觉激活使 peak_activation 高于纯文本 Dense");
  const mZero = KVC.memModel.activationParts({ hidden: 5120, intermediateSize: 25600, tp: 4, mnbts: 0, isMoe: false, visionHidden: 1152 });
  eq(mZero.total, 0, "mnbts=0 时含 Dense/VL 参数的激活仍严格归 0");
}

console.log(`\nformula_verify: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
