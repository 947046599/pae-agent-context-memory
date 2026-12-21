// Shared Node bootstrap and invariant checks for capacity suites.
const assert = require("node:assert/strict");
const path = require("node:path"),
  root = path.resolve(__dirname, "../..", "frontend/kv-calculator/js");
for (let f of [
  "util",
  "data",
  "common",
  "device",
  "profile",
  "layout",
  "pool_solver",
  "layout_v4",
  "layout_v41",
  "layout_glm",
  "layout_glm5_next",
  "kv_index",
  "analysis",
  "pp",
  "evaluate",
]
  .map((s) => "engine/" + s)
  .concat([
    "mem_model",
    "models",
    "visualizer_catalog",
    "repo_meta",
    "catalog",
    "checkpoint",
  ]))
  require(path.resolve(root, f + ".js"));
const K = globalThis.KVC,
  C = K.catalog;
C.installOfficialVariants();
C.patchGeneratedModels();
const ms = C.visibleFamilies().flatMap((f) => f.models),
  inn = (m) => K.util.innerConfig(C.activeModelConfig(m, null)),
  get = (n) => ms.find((m) => m.name === n);
function input(m, tp = 8, v = null) {
  return {
    model: m.compute_name || m.name,
    model_config: C.activeModelConfig(m, { currentVariant: v }),
    quantization: v?.quant || m.quantization_default || "bf16",
    device_type: "950DT",
    num_npus: tp,
    input_len: 16384,
    output_len: 1024,
    checkpoint_weight_gb_per_npu: 25,
    serving: {
      tp,
      max_model_len: inn(m).max_position_embeddings || 131072,
      max_num_seqs: 64,
      max_num_batched_tokens: 8192,
      gpu_memory_utilization: 0.9,
      num_speculative_tokens: 0,
    },
  };
}
const run = (i) => K.evaluate.evaluateFromConfig(i, {}),
  combo = (i) => run(i).combinations[0];
const bridge = require(path.resolve(root, "../../query/kv_calculator.js"));

function assertBoundary(c, label) {
  const { prefill: p, decode: d } = c.pd_concurrency;
  const s = c.effective_concurrency.sweep[0];
  const u = Math.max(0, c.num_blocks - 1);
  for (const [mode, total, a, h] of [
    [
      "P",
      p.total_concurrency,
      p.admission_required_blocks,
      p.resident_held_blocks,
    ],
    ["D", d.total_concurrency, d.remote_adm_blocks, d.peak_held_blocks],
    [
      "mixed",
      c.max_concurrency_memory,
      s.admission_required_blocks,
      s.peak_held_blocks,
    ],
  ]) {
    const n = total / c.dp;
    const fit = (count) => count * h <= u && (count - 1) * h + a <= u;
    assert.ok(
      Number.isInteger(n) && n >= 0 && (n === 0 || fit(n)) && !fit(n + 1),
      JSON.stringify({ label, mode, n, u, a, h }),
    );
  }
}

module.exports = { K, C, ms, inn, get, input, run, combo, assertBoundary, bridge };
