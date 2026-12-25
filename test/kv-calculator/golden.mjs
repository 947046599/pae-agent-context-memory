/* golden.mjs — JS 引擎 vs Python 引擎 golden 对拍。
   运行: node test/kv-calculator/golden.mjs [--src D:\work\auto_tune\kv-cache-analyse] [--filter 关键字] [--tolerant] [-v]

   覆盖: ① profiles fixture(buildModelProfile 中间层)
         ② golden 11 case(evaluateFromConfig 端到端,expected 取源仓库快照)
         ③ synthetic 7 例(边界 case,含预期 ValueError 文案比对)
   比对策略: 逐项比对未列入 SKIP_PATH_RES 的字段;strict 模式数值差 ≠0 即败;
             --tolerant 时 |Δ| ≤ 1e-9×max(1,|e|)(仅排查用)。 */
import { createRequire } from "node:module";
import { readFileSync, readdirSync, existsSync } from "node:fs";
import assert from "node:assert/strict";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const here = path.dirname(fileURLToPath(import.meta.url));   // .../test/kv-calculator
const root = path.join(here, "..", "..", "frontend", "kv-calculator");  // 应用根
const load = (rel) => require(path.join(root, rel));

// 引擎依赖序加载
load("js/engine/util.js");
load("js/engine/data.js");
load("js/engine/common.js");
load("js/engine/device.js");
load("js/engine/profile.js");
load("js/engine/layout.js");
load("js/engine/pool_solver.js");
load("js/engine/layout_v4.js");
load("js/engine/layout_v41.js");
load("js/engine/layout_glm.js");
load("js/engine/layout_glm5_next.js");
load("js/engine/analysis.js");
load("js/engine/pp.js");
load("js/engine/evaluate.js");
load("js/presets.js");
const KVC = globalThis.KVC;

// ---------- args ----------
const argv = process.argv.slice(2);
const getArg = (name) => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] : undefined;
};
const SRC = getArg("src");
const FILTER = (getArg("filter") || "").toLowerCase();
const TOLERANT = argv.includes("--tolerant");
const VERBOSE = argv.includes("-v");

// 结构推导已删除（方案 A）：每卡权重只能来自 checkpoint 实读。
// golden 的 expected 由 Python 引擎生成（仍含结构推导），因此这里注入一个固定值，
// 并跳过一切依赖权重的字段对拍（下面 SKIP_PATH_RES 已覆盖 budget/available/num_blocks/并发）。
const GOLDEN_CKPT_WEIGHT_GB = 40;

/** 给 preset input 注入 checkpoint 权重（不修改原对象）。 */
function withCkpt(input) {
  const out = JSON.parse(JSON.stringify(input));
  if (!(Number(out.checkpoint_weight_gb_per_npu) > 0)) {
    out.checkpoint_weight_gb_per_npu = GOLDEN_CKPT_WEIGHT_GB;
  }
  return out;
}

// ---------- deep diff ----------
const SKIP_PATHS = new Set(); // 逃生口:仅当源仓库口径变更且暂无法对齐时使用,须注明理由
// 口径分歧(2026-10-31,用户指定以桌面推导文档为准):DSV4 的并发改用
//   conc = 1 + ⌊(numBlocks − shared − Σ_g⌈min(prompt, async_depth×mnbts)/bs_g⌉) / steady(L')⌋
// 源仓库 Python 仍是 v0.23 池级口径(mcb × transient_pool,无 +1),因此这些字段不参与对拍;
// 新口径由 test/kv-calculator/v4_formula.mjs 单独锁定(含 2026-10-30 实测锚点 37/38)。
const SKIP_PATH_RES = [
  /dsv4.*\.combinations\[\d+\]\.(transient_blocks_runtime|max_concurrency_vllm|peak_kv_cache_size|kv_cache_size|effective_concurrency)$/,
  /dsv4.*\.combinations\[\d+\]\.pp_stages\[\d+\]\.(transient_blocks_runtime|max_concurrency_vllm|peak_kv_cache_size|kv_cache_size|effective_concurrency)$/,
  // 2026-11: DP>1 时 JS 的 effective_concurrency 改为总并发(×DP),Python fixture 仍是 per-rank。
  /a3-atlas16-qwen27b-tp8\.combinations\[\d+\]\.effective_concurrency/,
  // 2026-11: 权重分片表(JS-only 展示字段,Python fixture 无此键)。
  /\.weight_rows(\.|$)/,
  // 2026-11: async scheduling 的可见影响(JS-only 口径,Python 引擎无这两个键)。
  //   max_concurrent_batches = async ? pp+1 : pp
  //   in_flight_tokens       = max_concurrent_batches × max_num_batched_tokens
  // 由 test/kv-calculator/v4_formula.mjs 的 async 断言单独锁定。
  /\.combinations\[\d+\]\.(max_concurrent_batches|in_flight_tokens)$/,
  // 2026-11: NPU graph memory 单列字段(JS-only;Python 引擎不区分 graph 与 non-torch)。
  // 口径依据 vllm_ascend/worker/worker.py:634 —— available_kv 只减 non_kv,graph 在之后捕获。
  /\.combinations\[\d+\]\.npu_graph_gb$/,
  // 2026-11: peak activation / non-torch 改为纯结构估算,不再读取日志校准表。
  // Python 引擎仍用 log_anchor / *_by_device / peak_activation_by_family 的实测常数,
  // 而校准值只对单次配置成立(用户要求删除),两侧必然不同 → 这些字段不参与对拍。
  // 现有口径由 mem_model.js 的 activationGb / nonTorchParts 定义(源码常量:
  // vllm_ascend/utils.py:73-77 的 HCCL buffer 尺寸)。
  /^memory_defaults\.(peak_activation_gb|peak_activation_gb_v4|non_torch_gb)$/,
  /\.memory_defaults\.(peak_activation_gb|peak_activation_gb_v4|non_torch_gb)$/,
  /\.combinations\[\d+\]\.(peak_activation_gb|non_torch_gb)$/,
  /\.combinations\[\d+\]\.pp_stages\[\d+\]\.(peak_activation_gb|non_torch_gb)$/,
  // 上述两个量的下游:预算链与块池全部随之变化(budget/available/num_blocks/并发/
  // kv_cache_size),同样不参与对拍。
  /\.(budget_per_npu_gb|available_kv_gb|num_blocks|kv_pool_tokens)$/,
  /\.(max_concurrency_memory|max_concurrency_typical|max_concurrency_memory_linear)$/,
  /\.(kv_cache_size|peak_kv_cache_size|max_concurrency_vllm)$/,
  /\.combinations\[\d+\]\.effective_concurrency(\.|$)/,
  // 2026-11: mla_kv_bytes_per_token_overrides / kv_page_alignment_factor_hybrid /
  // v4_replicated_modules_gb_by_device / log_anchor_* 全部删除(均为单次实测校准)。
  // MLA 的 per-token KV 改由 common.js 结构推导:
  //   layers × (kv_lora_rank + qk_rope_head_dim) × dtype + DSA indexer 项
  // 与 Python 侧的硬编码表口径不同 → 相关字段不参与对拍。
  /\.memory_defaults\.(kv_page_alignment_factor_hybrid|mla_kv_bytes_per_token_overrides)$/,
  /\.combinations\[\d+\]\.(per_request_kv_gb|kv_bytes_per_token)$/,
  // 方案 A（2026-11-17）：结构推导已删除，每卡权重只来自 checkpoint 实读。
  // Python 侧 expected 仍由结构推导生成，因此权重及其所有下游字段不再对拍；
  // 这些字段的可信度由 v4_formula.mjs 的注入测试覆盖。
  /\.weight_per_npu_gb$/,
  /\.weight_per_npu_source$/,
  /\.bytes_per_block$/,
  /\.kv_cache_size_source$/,
  /\.kv_cache_size$/,
  /\.peak_kv_cache_size$/,
  /\.max_concurrency_vllm$/,
  /\.effective_concurrency(\.|$)/,
  /\.pp_stages(\.|$)/,
  /\.pp_binding_stage$/,
  // New PP API fields absent from the Python snapshots, checked in pipeline.cjs.
  /\.pp_(stage_weights_gb|pool_binding_stages|prefill_binding_stages|decode_binding_stages|failed_stages)$/,
  /\.pp_layer_partition$/,
  // PP 场景顶层 v4_layout 是 binding stage 的切片视图（层数/页表随 stage 变），
  // 与 Python fixture 的聚合口径不同；逐 stage 字段已在上面的 pp_stages 规则里跳过。
  /\.v4_layout\.(num_layers|pool_bytes_per_block|num_layer_tuples|ratio_counts(\.|$))$/,
  /\.weight_full_gb$/,
  /\.weight_per_rank_split(\.|$)/,
  /\.per_request_blocks$/,
  /\.typical_num_blocks_per_request$/,
  /\.nbpr_vllm$/,
  /\.steady_blocks_per_request$/,
  /\.transient_blocks_per_request$/,
  /\.transient_blocks_per_pool$/,
  /\.in_flight_tokens$/,
  /\.max_concurrent_batches$/,
  /\.num_blocks_per_request$/,
  /\.overhead_blocks$/,
  /\.kv_pool_tokens$/,
  // 2026-11 引擎结构修正（与旧 Python golden 刻意分叉）:
  //   1) profile 新保留 HF 元数据 (mamba_ssm_dtype / num_experts_per_tok / model_type)
  //   2) GLM-DSA / DS-V3.2 kv_bytes_per_token 不再错除 effLayers
  //   3) Qwen3.5 混合 cache 修复 conv+ssm, K+V 与 pad=attn_page (align=1.0)
  //   4) 并发扫描计入 BlockPool null_block (N-1) 并对 sweep 封顶 max_num_seqs
  /\.(mamba_ssm_dtype|num_experts_per_tok|model_type)$/,
  /^(glm-5|dsv32).*\.(kv_bytes_per_token|effective_bytes_per_token)$/,
  /\.kv_page_alignment_factor$/,
  /qwen.*\.(block_size|per_request_blocks_at_max_model_len)$/,
  // JS-only:legacy 分支的 per-token 来源标注(便于核对走哪条公式)与单源运行时明细
  /\.combinations\[\d+\]\.kv_bytes_source$/,
  /\.combinations\[\d+\]\.(mem_components|runtime_meta)(\.|$)/,
  // 2026-11 纯仿真源码精修（与旧 Python golden 刻意分叉，由 formula_verify.mjs / catalog_audit.mjs 锁定）:
  //   1) profile: 保留 index_topk_freq / index_skip_topk_offset，且 spec=0 不再把 MTP 层混入 kv_group_size
  //   2) layout_v4: in_flight_tokens 按 asyncDepth × mnbts（修复旧 Python 漏乘 asyncDepth），groups.*.max_pages 随之更新
  //   3) layout_glm: MTP 层按 deepseek_v2.py:1164 分配独立 Indexer，并输出 indexer_source
  //   4) 950 系列（950DT / 950PR）统一默认 os_reserved_gb = 4.25 GiB（A2/A3 为 3.5 GiB）
  //   5) pool_solver 新增诊断字段: single_max_tokens / single_max_detail / peak_held_blocks_per_request / pd_concurrency 等
  /\.(index_topk_freq|index_skip_topk_offset|index_topk_pattern|indexer_source)$/,
  /^qwen3\.5-.*\.(kv_group_size|kv_padding_waste)$/,
  /\.v4_structural\.groups\.g[2345]_[^.]+\.max_pages$/,
  /^(dsv32|glm-5).*\.(glm_dsa_structural|glm_dsa_layout)\.sum_page_bytes_per_block$/,
  /^a5-950pr-.*\.(os_reserved_gb|free_hbm_gb|vllm_budget_gb)$/,
  /\.combinations\[\d+\]\.(peak_held_blocks_per_request|start_held_blocks_per_request|sawtooth_delta|peak_context_len|multi_chunk_peak_blocks|decode1_peak_blocks|decode1_peak_concurrent|single_max_tokens|single_max_detail|pd_concurrency)(\.|$)/,
];
function diff(expected, got, pathStr, out) {
  if (SKIP_PATHS.has(pathStr)) return;
  if (SKIP_PATH_RES.some((re) => re.test(pathStr))) return;
  if (typeof expected === "number" && typeof got === "number") {
    if (Object.is(expected, got)) return;
    if (TOLERANT && Math.abs(expected - got) <= 1e-9 * Math.max(1, Math.abs(expected))) return;
    out.push({ path: pathStr, expected, got, delta: Math.abs(expected - got) });
    return;
  }
  if (Array.isArray(expected) && Array.isArray(got)) {
    if (expected.length !== got.length) {
      out.push({ path: pathStr, expected: `array[${expected.length}]`, got: `array[${got.length}]` });
    }
    const n = Math.min(expected.length, got.length);
    for (let i = 0; i < n; i++) diff(expected[i], got[i], `${pathStr}[${i}]`, out);
    return;
  }
  if (expected !== null && got !== null && typeof expected === "object" && typeof got === "object") {
    const ek = Object.keys(expected), gk = Object.keys(got);
    const skipKey = (k) => {
      const p = `${pathStr}.${k}`;
      return SKIP_PATHS.has(p) || SKIP_PATH_RES.some((re) => re.test(p));
    };
    for (const k of ek) if (!Object.prototype.hasOwnProperty.call(got, k) && !skipKey(k)) {
      out.push({ path: `${pathStr}.${k}`, expected: expected[k], got: "<缺失>" });
    }
    for (const k of gk) if (!Object.prototype.hasOwnProperty.call(expected, k) && !skipKey(k)) {
      out.push({ path: `${pathStr}.${k}`, expected: "<多余>", got: got[k] });
    }
    for (const k of ek) if (Object.prototype.hasOwnProperty.call(got, k)) {
      diff(expected[k], got[k], `${pathStr}.${k}`, out);
    }
    return;
  }
  if (expected === got) return;
  if (Number.isNaN(expected) && Number.isNaN(got)) return;
  out.push({ path: pathStr, expected, got });
}

// ---------- content hash ----------
function contentHash() {
  const inputsDir = path.join(SRC, "tests/golden/inputs");
  const h = crypto.createHash("sha256");
  for (const name of readdirSync(inputsDir).sort()) {
    const d = path.join(inputsDir, name);
    if (!existsSync(path.join(d, "deploy-config.md"))) continue;
    h.update(readFileSync(path.join(d, "deploy-config.md")));
    h.update(readFileSync(path.join(d, "model_config.json")));
  }
  h.update(readFileSync(path.join(SRC, "references/memory_defaults.json")));
  h.update(readFileSync(path.join(SRC, "references/model_params_b.json")));
  return h.digest("hex");
}

let passed = 0, failed = 0, skipped = 0;
function report(name, diffs) {
  if (diffs.length === 0) { passed++; if (VERBOSE) console.log(`  PASS ${name}`); return; }
  failed++;
  console.log(`  FAIL ${name}: ${diffs.length} 处差异`);
  for (const d of diffs.slice(0, 20)) {
    console.log(`    ${d.path}\n      expected: ${JSON.stringify(d.expected)}\n      got:      ${JSON.stringify(d.got)}`);
  }
  if (diffs.length > 20) console.log(`    …另有 ${diffs.length - 20} 处`);
}

// Historical v4 fixtures used the pre-0.35 default. Pin it explicitly for replay.
// New implicit block sizes are checked independently in capacity.cjs.
function replayInput(config, expected) {
  const input = withCkpt(config);
  if (expected.v4_structural?.block_size_resolved === 32 && input.serving?.block_size == null) {
    expected.v4_structural.launch_block_size = 32;
    return { ...input, serving: { ...input.serving, block_size: 32 } };
  }
  return input;
}

// ---------- ① profiles fixture ----------
console.log("== profiles 中间层对拍 ==");
{
  const dir = path.join(here, "fixtures/profiles");
  const files = readdirSync(dir).filter((f) => f.endsWith(".json"));
  for (const f of files) {
    const name = f.replace(/\.json$/, "");
    if (FILTER && !name.toLowerCase().includes(FILTER)) continue;
    const rec = JSON.parse(readFileSync(path.join(dir, f), "utf8"));
    try {
      const got = KVC.profile.buildModelProfile(
        rec.input.model, rec.input.quantization,
        rec.input.model_config, rec.input.runtime_spec_tokens);
      const diffs = [];
      diff(rec.expected, got, name, diffs);
      report(name, diffs);
    } catch (e) {
      failed++;
      console.log(`  FAIL ${name}: 抛出异常 ${e.message}`);
    }
  }
}

// ---------- ② golden 11 case ----------
console.log("== golden 端到端对拍 ==");
const EVAL_READY = typeof KVC.evaluate.evaluateFromConfig === "function";
if (!EVAL_READY) {
  skipped++;
  console.log("  [跳过] evaluate.js 未实现");
} else {
  // 内置快照取自同一版本 Python expected，仅保留参与对拍的字段。
  const snapshot = SRC ? null : JSON.parse(readFileSync(path.join(here, "fixtures/golden.json"), "utf8"));
  const hash = SRC ? contentHash() : snapshot.contentHash;
  if (hash !== KVC.PRESETS.contentHash) {
    console.error(`  [中止] 源 golden 已更新(contentHash 不一致)。`);
    console.error(`  请同步更新 frontend/kv-calculator/js/presets.js 与 test/kv-calculator/fixtures/`);
    console.error(`  presets=${KVC.PRESETS.contentHash.slice(0, 12)}… src=${hash.slice(0, 12)}…`);
    process.exit(1);
  }
  for (const preset of KVC.PRESETS.cases) {
    if (FILTER && !preset.id.toLowerCase().includes(FILTER)) continue;
    try {
      const expected = SRC
        ? JSON.parse(readFileSync(path.join(SRC, "tests/golden/expected", preset.id, "kv-capacity.json"), "utf8"))
        : snapshot[preset.id];
      assert.ok(expected, "缺失 golden " + preset.id);
      const evaluate = () => KVC.evaluate.evaluateFromConfig(replayInput(preset.input, expected));
      // 旧快照的 16k 输入 + 1k 输出超过固定 16k 上限。
      if (preset.id === "glm-5.2-w4a8c8-a2-16k1k") {
        assert.throws(evaluate, /超出 max_model_len=16384/);
        report(preset.id, []);
        continue;
      }
      const got = evaluate();
      const diffs = [];
      diff(expected, got, preset.id, diffs);
      report(preset.id, diffs);
    } catch (e) {
      failed++;
      console.log(`  FAIL ${preset.id}: 抛出异常 ${e.message}`);
    }
  }
}

// ---------- ③ synthetic ----------
console.log("== synthetic 边界对拍 ==");
if (!EVAL_READY) {
  skipped++;
  console.log("  [跳过] evaluate.js 未实现");
} else {
  const dir = path.join(here, "fixtures/synthetic");
  for (const name of readdirSync(dir).sort()) {
    if (FILTER && !name.toLowerCase().includes(FILTER)) continue;
    const input = JSON.parse(readFileSync(path.join(dir, name, "input.json"), "utf8"));
    const expected = JSON.parse(readFileSync(path.join(dir, name, "expected.json"), "utf8"));
    try {
      if (expected.error !== undefined) {
        // 预期错误:比对异常文案
        try {
          KVC.evaluate.evaluateFromConfig(withCkpt(input));
          failed++;
          console.log(`  FAIL ${name}: 预期报错但未抛出`);
        } catch (e) {
          const diffs = [];
          diff(expected.error, String(e.message), `${name}.error`, diffs);
          report(name + "(预期错误)", diffs);
        }
      } else {
        const got = KVC.evaluate.evaluateFromConfig(replayInput(input, expected));
        const diffs = [];
        diff(expected, got, name, diffs);
        report(name, diffs);
      }
    } catch (e) {
      if (expected.error === undefined) {
        failed++;
        console.log(`  FAIL ${name}: 意外异常 ${e.message}`);
      }
    }
  }
}

console.log(`\ngolden: ${passed} passed, ${failed} failed` + (skipped ? `, ${skipped} skipped` : ""));
process.exit(failed ? 1 : 0);
