/* catalog_audit.mjs — 全量 84 模型（12 家族）纯仿真完整性与防退化门禁测试。
   遍历 KVC.catalog.visibleFamilies() 中所有模型，验证配置完整性、Async/Sync 双模式无异常、
   单请求最长 token 边界、锯齿安全并发单调性，以及各架构家族的关键源码修复。

   运行: node test/kv-calculator/catalog_audit.mjs */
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
  "js/engine/layout_glm.js",
  "js/engine/kv_index.js",
  "js/engine/analysis.js",
  "js/engine/pp.js",
  "js/engine/evaluate.js",
  "js/mem_model.js",
  "js/models.js",
  "js/visualizer_catalog.js",
  "js/repo_meta.js",
  "js/catalog.js",
].forEach(load);

const KVC = globalThis.KVC;
KVC.catalog.installOfficialVariants();
KVC.catalog.patchGeneratedModels();

let passed = 0, failed = 0;
function ok(cond, msg) {
  if (cond) passed++;
  else { failed++; console.error(`  FAIL ${msg}`); }
}
function eq(actual, expected, msg) {
  if (Object.is(actual, expected)) passed++;
  else { failed++; console.error(`  FAIL ${msg}: got ${String(actual)}, want ${String(expected)}`); }
}

const families = KVC.catalog.visibleFamilies();
const allModels = families.flatMap((f) => f.models);
console.log(`== 全量模型遍历审计: ${families.length} 家族, ${allModels.length} 模型 ==`);
ok(allModels.length >= 80, `目录应包含 ≥ 80 个模型 (实有 ${allModels.length})`);

const byName = new Map(allModels.map((m) => [m.name, m]));

// 1) 遍历全部 84 模型：Async / Sync 双模式全链路仿真不抛错、无 NaN、单调合法
let evalCount = 0;
for (const m of allModels) {
  const cfg = KVC.catalog.activeModelConfig(m, null) || m.model_config || {};
  const inner = KVC.util.innerConfig(cfg);
  const d = m.defaults || {};
  const s = d.serving || {};
  const quantRaw = String(m.quantization_default || d.quantization || "bf16").toLowerCase();
  const isFpQuant = quantRaw === "fp8" || quantRaw.startsWith("fp4");
  const dev = isFpQuant ? "950DT" : (d.device_type || "950DT");
  const tp = Math.max(1, Math.trunc(s.tp || 8));
  const numNpus = Math.max(tp, Math.trunc(d.num_npus || tp));
  const mml = Math.max(32768, Math.trunc(s.max_model_len || inner.max_position_embeddings || 131072));
  const spec = Math.max(0, Math.trunc(s.num_speculative_tokens || 0));

  for (const asyncOn of [true, false]) {
    const res = KVC.evaluate.evaluateFromConfig({
      model: m.compute_name || m.name,
      quantization: quantRaw === "bf16" || quantRaw === "w8a8" || quantRaw === "w4a8" || isFpQuant ? quantRaw : "bf16",
      device_type: dev,
      num_npus: numNpus,
      input_len: 16384,
      output_len: 1024,
      chat_template: "none",
      kv_cache_memory_gb: 20,
      spec_method: m.spec_method || null,
      serving: {
        tp: tp,
        max_model_len: mml,
        max_num_seqs: Math.max(64, Math.trunc(s.max_num_seqs || 64)),
        max_num_batched_tokens: Math.trunc(s.max_num_batched_tokens || 8192),
        num_speculative_tokens: spec,
        async_scheduling: asyncOn,
        ...(s.block_size ? { block_size: s.block_size } : {}),
      },
      model_config: cfg,
      checkpoint_weight_gb_per_npu: 25,
    }, {});

    const c = res.combinations[0];
    const tag = `${m.name}[${asyncOn ? "async" : "sync"}]`;
    ok(Number.isFinite(res.kv_bytes_per_token) && res.kv_bytes_per_token > 0, `${tag} kv_bytes_per_token > 0`);
    ok(Number.isFinite(c.num_blocks) && c.num_blocks > 0, `${tag} num_blocks > 0`);
    ok(Number.isFinite(c.bytes_per_block) && c.bytes_per_block > 0, `${tag} bytes_per_block > 0`);
    ok(Number.isFinite(c.single_max_tokens) && c.single_max_tokens > 0 && c.single_max_tokens <= mml,
      `${tag} single_max_tokens(${c.single_max_tokens}) ∈ (0, mml=${mml}]`);
    const sw0 = c.effective_concurrency && c.effective_concurrency.sweep && c.effective_concurrency.sweep[0];
    ok(Boolean(sw0), `${tag} has sweep[0]`);
    if (sw0) {
      ok(Number.isFinite(sw0.effective_concurrency) && sw0.effective_concurrency >= 0, `${tag} eff_conc >= 0`);
      const peakH = sw0.peak_held_blocks != null ? sw0.peak_held_blocks : sw0.steady_blocks;
      const endH = sw0.running_held_blocks != null ? sw0.running_held_blocks : sw0.steady_blocks;
      ok(peakH >= endH, `${tag} peak_held(${peakH}) >= end_held(${endH})`);
      if (sw0.steady_end_concurrency != null) {
        ok(sw0.effective_concurrency <= sw0.steady_end_concurrency,
          `${tag} sawtooth_safe(${sw0.effective_concurrency}) <= steady_end(${sw0.steady_end_concurrency})`);
      }
      if (sw0.admission_wave1_concurrency != null && sw0.steady_end_concurrency != null) {
        ok(sw0.effective_concurrency <= sw0.admission_wave1_concurrency,
          `${tag} sawtooth_safe(${sw0.effective_concurrency}) <= wave1(${sw0.admission_wave1_concurrency})`);
      }
    }
    evalCount++;
  }
}
console.log(`  已遍历评估 ${evalCount} 组合 (${allModels.length} 模型 × Async/Sync)`);

// 2) 关键模型配置与架构家族专项门禁
console.log("== 关键模型专项门禁 ==");
{
  // DeepSeek-V4-Pro-0813: 61 主层 + 3 draft = 64 compress_ratios
  const pro0813 = byName.get("DeepSeek-V4-Pro-0813");
  ok(Boolean(pro0813), "DeepSeek-V4-Pro-0813 存在");
  eq(pro0813.model_config.compress_ratios.length, 64, "DeepSeek-V4-Pro-0813 保留 64 条 compress_ratios (61+3 draft)");

  // DeepSeek-V4.1-Flash-1017: 保留 engram_layer_ids 与 vision_config
  const v41 = byName.get("DeepSeek-V4.1-Flash-1017");
  ok(Boolean(v41 && Array.isArray(v41.model_config.engram_layer_ids) && v41.model_config.engram_layer_ids.length > 0),
    "DeepSeek-V4.1-Flash-1017 非破坏性合并保留 engram_layer_ids");
  ok(Boolean(v41 && v41.model_config.vision_config), "DeepSeek-V4.1-Flash-1017 保留 vision_config");

  // Hy4-preview: 进入 GLM-DSA 分支，78 层全部建 Indexer，且 kvIndex 支持
  const hy4 = byName.get("Hy4-preview");
  ok(Boolean(hy4), "Hy4-preview 存在");
  ok(KVC.kvIndex.supports("Hy4-preview"), "kvIndex 支持 Hy4-preview");
  const hy4Res = KVC.evaluate.evaluateFromConfig({
    model: hy4.name, quantization: "w8a8", device_type: "950DT", num_npus: 8,
    input_len: 16384, output_len: 1024, chat_template: "none", kv_cache_memory_gb: 30,
    serving: { tp: 8, ep: 8, max_model_len: 131072, max_num_seqs: 64, num_speculative_tokens: 0 },
    model_config: hy4.model_config, checkpoint_weight_gb_per_npu: 40,
  }, {});
  ok(Boolean(hy4Res.glm_dsa_structural && hy4Res.glm_dsa_structural.is_glm_dsa), "Hy4-preview 走 DSA-MLA 分支");
  eq(hy4Res.glm_dsa_structural.indexer_counts.full, 78, "Hy4-preview 78 层 full indexer");
  eq(hy4Res.kv_bytes_per_token, 78 * (576 * 2 + 128 * 2), "Hy4-preview BPT = 78×(1152+256) = 109,824 B");

  // Ling-2.5/2.6 & Ring-2.5 (BailingMoeV2_5): 无 conv1d 状态 (ck=0); Ling-3.0 (BailingMoeV3): KDA (ck=4)
  for (const bName of ["Ling-2.5-1T", "Ling-2.6-1T", "Ring-2.5-1T"]) {
    const bm = byName.get(bName);
    const bp = KVC.profile.buildModelProfile(bm.name, "w4a8", bm.model_config, 0);
    eq(bp.linear_conv_kernel_dim, 0, `${bName} (BailingMoeV2_5) linear_conv_kernel_dim = 0（无 conv1d 状态）`);
  }
  const l3 = byName.get("Ling-3.0-flash");
  const pL3 = KVC.profile.buildModelProfile(l3.name, "w4a8", l3.model_config, 0);
  eq(pL3.linear_conv_kernel_dim, 4, "Ling-3.0-flash (BailingMoeV3) KDA conv_kernel = 4");

  // Qwen3.5-397B-A17B spec=0: kv_group_size = 15, kv_padding_waste = 0 (不混入 MTP)
  const q397 = byName.get("Qwen3.5-397B-A17B");
  const pQ397s0 = KVC.profile.buildModelProfile(q397.name, "w8a8", q397.model_config, 0);
  eq(pQ397s0.kv_group_size, 15, "Qwen3.5-397B spec=0 kv_group_size = 15");
  eq(pQ397s0.kv_padding_waste, 0, "Qwen3.5-397B spec=0 kv_padding_waste = 0");
  const pQ397s3 = KVC.profile.buildModelProfile(q397.name, "w8a8", q397.model_config, 3);
  eq(pQ397s3.kv_group_size, 16, "Qwen3.5-397B spec=3 (15+1 MTP) kv_group_size = 16");

  // 设备 OS 预留口径（用户确认决策 1）: 950DT / 950PR = 4.25 GiB; A2 / A3 = 3.5 GiB
  const q32 = byName.get("Qwen3-32B");
  for (const [dev, wantOs] of [["950DT", 4.25], ["950PR", 4.25], ["A2", 3.5], ["A3", 3.5]]) {
    const ev = KVC.evaluate.evaluateFromConfig({
      model: q32.name, quantization: "bf16", device_type: dev, num_npus: 4,
      input_len: 4096, output_len: 1024, chat_template: "none",
      serving: { tp: 4, max_model_len: 32768, max_num_seqs: 64, num_speculative_tokens: 0 },
      model_config: q32.model_config, checkpoint_weight_gb_per_npu: 16,
    }, {});
    eq(ev.combinations[0].os_reserved_gb, wantOs, `设备 ${dev} os_reserved_gb = ${wantOs} GiB`);
  }

  // EP=0 且 DP=8, TP=1 时 moeBytes 不应按 dp/ep 放大 8 倍
  const actEpOn = KVC.memModel.activationParts({ hidden: 5120, topk: 6, dp: 8, tp: 1, ep: 8, mnbts: 2048, enableEp: true });
  const actEpOff = KVC.memModel.activationParts({ hidden: 5120, topk: 6, dp: 8, tp: 1, ep: 1, mnbts: 2048, enableEp: false });
  eq(actEpOff.moeBytes, actEpOn.moeBytes, "DP8/TP1/EP=0 本地 MoE 激活与 DP8/EP8 均摊量一致（不再膨胀 8×）");
  ok(actEpOff.total < 1.5, `DP8/TP1/EP=0 peak activation (${actEpOff.total.toFixed(3)} GiB) < 1.5 GiB`);
}

console.log(`\ncatalog_audit: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
