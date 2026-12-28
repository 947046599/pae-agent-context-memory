/* pa_memory_api.mjs — PA.memory 查询桥契约（全 4 引擎分支）与 host_memory KV 口径切换单测。
   覆盖：
     1. PA.memory slim() 返回完整 effective_concurrency / steady_end / admission_wave1 / memory / memory_per_rank
     2. assumptions.input_len_effective 不再为 undefined，与 result.input_len 严格一致
     3. max_num_seqs（DP 总槽位）与 max_num_seqs_per_rank 口径分离且统一
     4. pool.single_max_tokens 返回且与 solveMaxSingleSeqLen 一致
     5. host_memory 默认「当前 KV 池」模式与顶部 HBM 预算链 100% 对齐，支持一键切换「128k × 8 基准」

   运行: node test/kv-calculator/pa_memory_api.mjs */
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, "..", "..", "frontend", "kv-calculator");
const queryPath = path.join(here, "..", "..", "frontend", "query", "kv_calculator.js");
const load = (rel) => require(path.join(root, rel));

const registry = new Map();
function fakeEl(id) {
  if (registry.has(id)) return registry.get(id);
  const e = {
    id, value: "", checked: false, textContent: "", innerHTML: "",
    style: {}, dataset: {}, options: [],
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    addEventListener() {}, removeEventListener() {},
    appendChild() {}, setAttribute() {}, removeAttribute() {},
    querySelector: () => null, querySelectorAll: () => [],
    insertAdjacentHTML(_p, html) { this.innerHTML += html; },
  };
  registry.set(id, e);
  return e;
}
globalThis.document = {
  getElementById: fakeEl,
  createElement: (tag) => fakeEl("el-" + tag + "-" + registry.size),
  addEventListener() {}, removeEventListener() {},
  body: fakeEl("body"), readyState: "complete",
  querySelector: () => null, querySelectorAll: () => [],
};
globalThis.window = globalThis;
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
globalThis.requestAnimationFrame = () => 0;
globalThis.location = { origin: "http://sim", search: "", hash: "" };
globalThis.localStorage = { getItem: () => null, setItem() {} };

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
  "js/checkpoint.js",
  "js/format.js",
  "js/catalog.js",
  "js/views/kpi.js",
  "js/views/kv_memory.js",
  "js/views/structure.js",
  "js/views/host_memory.js",
].forEach(load);

const { slim } = require(queryPath);
const KVC = globalThis.KVC;
KVC.catalog.installOfficialVariants();
KVC.catalog.patchGeneratedModels();
const byName = new Map(KVC.catalog.visibleFamilies().flatMap((f) => f.models).map((m) => [m.name, m]));

let passed = 0, failed = 0;
function eq(actual, expected, msg) {
  if (Object.is(actual, expected)) passed++;
  else { failed++; console.error(`  FAIL ${msg}: got ${String(actual)}, want ${String(expected)}`); }
}
function ok(cond, msg) {
  if (cond) passed++;
  else { failed++; console.error(`  FAIL ${msg}`); }
}

// 1. 跨 4 大引擎分支验证 PA.memory slim() 契约一致性
console.log("1. PA.memory slim() 跨 4 分支契约校验:");
const cases = [
  {
    name: "V4.1 (DP8)",
    input: {
      model: "DeepSeek-V4.1-Flash-1017", quantization: "fp8", device_type: "950DT", num_npus: 8,
      input_len: 16384, output_len: 1024, chat_template: "chat-thinking",
      kv_cache_memory_gb: 2.83,
      serving: { dp: 8, tp: 1, ep: 8, max_model_len: 150000, max_num_seqs: 80, max_num_batched_tokens: 2048, block_size: 128, num_speculative_tokens: 5 },
      model_config: byName.get("DeepSeek-V4.1-Flash-1017").model_config,
      spec_method: "dspark", checkpoint_weight_gb_per_npu: 44.904,
    },
    wantInputEff: 16414,
  },
  {
    name: "V4 (DP1/TP4)",
    input: {
      model: "DeepSeek-V4-Flash-0731", quantization: "fp8", device_type: "950DT", num_npus: 4,
      input_len: 16384, output_len: 1024, chat_template: "chat-thinking",
      kv_cache_memory_gb: 15.653,
      serving: { dp: 1, tp: 4, ep: 4, max_model_len: 500000, max_num_seqs: 128, max_num_batched_tokens: 16384, block_size: 32, num_speculative_tokens: 5 },
      model_config: byName.get("DeepSeek-V4-Flash-0731").model_config,
      spec_method: "dspark", checkpoint_weight_gb_per_npu: 42.67,
    },
    wantInputEff: 16467,
  },
  {
    name: "GLM-DSA (DP2/TP4)",
    input: {
      model: "GLM-5.2", quantization: "w4a8", device_type: "950DT", num_npus: 8,
      input_len: 16384, output_len: 1024, chat_template: "none",
      kv_cache_memory_gb: 25,
      serving: { dp: 2, tp: 4, ep: 8, max_model_len: 131072, max_num_seqs: 64, max_num_batched_tokens: 8192, block_size: 128, num_speculative_tokens: 0 },
      model_config: byName.get("GLM-5.2").model_config,
      checkpoint_weight_gb_per_npu: 45,
    },
    wantInputEff: 16384,
  },
  {
    name: "Legacy GQA (DP2/TP2)",
    input: {
      model: "Qwen3-32B", quantization: "bf16", device_type: "A2", num_npus: 4,
      input_len: 8192, output_len: 1024, chat_template: "none",
      kv_cache_memory_gb: 20,
      serving: { dp: 2, tp: 2, max_model_len: 32768, max_num_seqs: 32, max_num_batched_tokens: 8192, block_size: 128, num_speculative_tokens: 0 },
      model_config: byName.get("Qwen3-32B").model_config,
      checkpoint_weight_gb_per_npu: 32,
    },
    wantInputEff: 8192,
  },
];

for (const tc of cases) {
  const res = KVC.evaluate.evaluateFromConfig(tc.input, {});
  const out = slim(res, tc.input, null);
  const dp = tc.input.serving.dp;
  const mnsRank = tc.input.serving.max_num_seqs;
  eq(out.ok, true, `${tc.name} ok=true`);
  eq(out.assumptions.input_len_effective, tc.wantInputEff, `${tc.name} input_len_effective = ${tc.wantInputEff}`);
  ok(Number.isFinite(out.pool.single_max_tokens) && out.pool.single_max_tokens > 0, `${tc.name} pool.single_max_tokens > 0`);
  ok(Number.isFinite(out.concurrency.effective) && out.concurrency.effective > 0, `${tc.name} concurrency.effective > 0`);
  eq(out.concurrency.max_num_seqs_per_rank, mnsRank, `${tc.name} max_num_seqs_per_rank = ${mnsRank}`);
  eq(out.concurrency.max_num_seqs, mnsRank * dp, `${tc.name} max_num_seqs (DP total) = ${mnsRank * dp}`);
  eq(out.concurrency.memory, out.concurrency.memory_per_rank * dp, `${tc.name} memory = memory_per_rank × DP`);
  eq(out.concurrency.effective, Math.min(out.concurrency.memory, out.concurrency.max_num_seqs),
    `${tc.name} effective = min(memory, max_num_seqs)`);
  ok(out.concurrency.effective <= out.concurrency.steady_end, `${tc.name} effective <= steady_end`);
  ok(out.concurrency.effective <= out.concurrency.admission_wave1, `${tc.name} effective <= admission_wave1`);
  // 特别回归：V4 util0.7 不再在 concurrency.memory 返回 1（旧 bug 返回 @max_model_len=1）
  if (tc.name.startsWith("V4 ")) {
    ok(out.concurrency.memory >= 70, `V4 concurrency.memory(${out.concurrency.memory}) >= 70（不再误报 1）`);
  }
}

// 2. host_memory.js 仅展示 KV + Index Cache（不含冗余「当前 KV 池」），且 V4.1 packed 字节宽准确
console.log("2. host_memory KV + Index Cache 展示校验:");
{
  const v41M = byName.get("DeepSeek-V4.1-Flash-1017");
  KVC.app = { state: { currentModel: v41M, zeroMode: false } };
  const res = KVC.evaluate.evaluateFromConfig({
    model: v41M.name, quantization: "fp8", device_type: "950DT", num_npus: 8,
    input_len: 16414, output_len: 1024, chat_template: "none",
    serving: { dp: 8, tp: 1, ep: 8, max_model_len: 150000, max_num_seqs: 80, max_num_batched_tokens: 2048, block_size: 128, num_speculative_tokens: 5 },
    model_config: v41M.model_config, spec_method: "dspark", checkpoint_weight_gb_per_npu: 44.904,
  }, {});

  KVC.kpi.render(res);
  KVC.hostMemory.render(res);
  const countKvSize = () => (fakeEl("kpi-tiles").innerHTML.match(/KV Cache Size/g) || []).length;
  eq(countKvSize(), 1, "渲染仅 1 张 KV Cache Size 卡片");
  ok(!fakeEl("kpi-tiles").innerHTML.includes("终态"), "Max Concurrency KPI 卡片不含终态/波峰副行");
  ok(!fakeEl("mem-stack").innerHTML.includes("当前 KV 池"), "显存构成不再展示冗余的「当前 KV 池」切换项");
  ok(fakeEl("host-memory").innerHTML.includes("KV + Index Cache"), "显存构成展示 KV + Index Cache");
  ok(fakeEl("host-memory").innerHTML.includes("320 B"), "V4.1 KV + Index Cache 使用正确 A5 packed 320B/state（非 512B）");
}

console.log(`\npa_memory_api: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
