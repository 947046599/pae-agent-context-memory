/* regression.mjs — P1-P3 Bug Fixes & Refactor Regression Suite.
   Covers:
   1. Catalog "owner/repo" splitting, dedup, embedded fp8/quant detection, & syncDeviceForQuant (950DT)
   2. Kimi-K3 / Step-5-Preview isMoeConfig, layerSplit MTP slice, & host_memory <-> evaluate agreement
   3. DP > 1 without #f-max_num_seqs input (host_memory MC2/HCCL matches evaluate, no DP×mns inflation)
   4. app.applyData fixes (ep: 0, num_speculative_tokens: 0, A3 + num_npus -> DP order, repoConfig + weightCaps)
   5. buildWeightLoadInput num_speculative_tokens, structure.js in-flight progress & model label
   6. V4 (output_len=0 OOM -> 0) & V4/V4.1 (output_len >> input_len steady cap, OOM 0 个)
   7. V4.1 PP=2 (_pp_draft_layers, kv_source_layer_ids rebasing, has_emb/has_lm_head/mtp_layers, enable_dsa_cp, missing ckpt error)
   8. kv_memory zeroMode, over===true legend ordering & overflow banner, --pie-device-os, kpi.renderError() order
   9. mem_model.activationParts({ mnbts: 0 }) === 0
   10. checkpoint.isMtpTensor ignores VL vision layers >= mainLayers
   11. repo_meta.fetchConfig retries after transient failure
   12. PA.memory.estimate({ tp: 2 }) & PA.memory.apply({ model: "GLM-5.2" }) sync vs loading

   Run: node test/kv-calculator/regression.mjs */
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const root = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "..", "frontend", "kv-calculator");
const load = (rel) => require(path.join(root, rel));

// ---- Fake DOM + Browser Globals ----
const registry = new Map();
function fakeEl(id) {
  if (registry.has(id)) return registry.get(id);
  const listeners = {};
  const classes = new Set();
  const e = {
    id, value: "", checked: false, textContent: "", _innerHTML: "",
    get innerHTML() { return this._innerHTML; },
    set innerHTML(v) { this._innerHTML = String(v); if (v === "") this.children = []; },
    style: {}, dataset: {}, options: [], children: [],
    classList: {
      add: (...cs) => cs.forEach((c) => classes.add(c)),
      remove: (...cs) => cs.forEach((c) => classes.delete(c)),
      toggle: (c, on) => {
        if (on === undefined) { classes.has(c) ? classes.delete(c) : classes.add(c); }
        else if (on) classes.add(c);
        else classes.delete(c);
      },
      contains: (c) => classes.has(c),
    },
    addEventListener: (t, fn) => { (listeners[t] = listeners[t] || []).push(fn); },
    removeEventListener() {},
    dispatch: (t) => { (listeners[t] || []).forEach((fn) => fn({ target: e })); },
    appendChild(c) {
      if (c) {
        this.children.push(c);
        if (this.tagName === "SELECT") this.options.push(c);
      }
      return c;
    },
    setAttribute() {}, removeAttribute() {},
    querySelector: () => null, querySelectorAll: () => [],
  };
  registry.set(id, e);
  return e;
}

globalThis.document = {
  getElementById: fakeEl,
  createElement: (tag) => {
    const el = fakeEl("anon-" + tag + "-" + registry.size);
    el.tagName = String(tag).toUpperCase();
    return el;
  },
  addEventListener() {}, removeEventListener() {},
  body: fakeEl("body"), readyState: "complete",
};
globalThis.window = globalThis;
globalThis.addEventListener = () => {};
globalThis.removeEventListener = () => {};
globalThis.requestAnimationFrame = () => 0;
globalThis.location = { origin: "http://sim", search: "", hash: "" };
globalThis.localStorage = { getItem: () => null, setItem() {} };

// Mock safetensors shard builder for checkpoint cache seeding
function makeSafetensorsHeaderBuffer(tensorDefs) {
  const headerObj = {};
  let offset = 0;
  for (const t of tensorDefs) {
    const dtypeBytes = t.dtype === "F32" ? 4 : (t.dtype === "F8_E4M3" || t.dtype === "I8" || t.dtype === "U8" ? 1 : 2);
    const numel = t.shape.reduce((a, b) => a * b, 1);
    const byteLen = numel * dtypeBytes;
    headerObj[t.name] = { dtype: t.dtype, shape: t.shape, data_offsets: t.offsets || [offset, offset + byteLen] };
    offset += byteLen;
  }
  const jsonBytes = Buffer.from(JSON.stringify(headerObj), "utf8");
  const out = Buffer.alloc(8 + jsonBytes.length);
  out.writeBigUInt64LE(BigInt(jsonBytes.length), 0);
  jsonBytes.copy(out, 8);
  return out;
}

const mockRepos = new Map();
function registerMockSafetensorsRepo(owner, repo, tensorDefs) {
  const weightMap = {};
  for (const t of tensorDefs) weightMap[t.name] = "model.safetensors";
  mockRepos.set(`${owner}/${repo}`, {
    indexJson: { weight_map: weightMap },
    shardBuf: makeSafetensorsHeaderBuffer(tensorDefs),
  });
}

let fetchOverride = null;
globalThis.fetch = async (url, init) => {
  if (fetchOverride) return fetchOverride(url, init);
  const m = String(url).match(/\/models\/([^/]+)\/([^/]+)\/resolve\/[^/]+\/(.+)$/);
  if (m) {
    const entry = mockRepos.get(`${m[1]}/${m[2]}`);
    if (entry) {
      const file = m[3];
      if (file === "model.safetensors.index.json") {
        return {
          ok: true, status: 200,
          headers: { get: () => null },
          async json() { return entry.indexJson; },
          async arrayBuffer() { return Buffer.from(JSON.stringify(entry.indexJson)).buffer; },
        };
      }
      if (file === "model.safetensors") {
        const range = init && init.headers && init.headers.Range;
        let slice = entry.shardBuf;
        if (range) {
          const rm = range.match(/bytes=(\d+)-(\d+)/);
          if (rm) slice = entry.shardBuf.subarray(Number(rm[1]), Number(rm[2]) + 1);
        }
        return {
          ok: true, status: 206,
          headers: { get: () => null },
          async arrayBuffer() { return slice.buffer.slice(slice.byteOffset, slice.byteOffset + slice.byteLength); },
        };
      }
    }
  }
  return { ok: false, status: 404, headers: { get: () => null }, async json() { return {}; }, async arrayBuffer() { return new ArrayBuffer(0); } };
};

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
  "js/models.js",
  "js/visualizer_catalog.js",
  "js/repo_meta.js",
  "js/checkpoint.js",
  "js/mem_model.js",
  "js/format.js",
  "js/latex.js",
  "js/catalog.js",
  "js/views/kpi.js",
  "js/views/kv_memory.js",
  "js/views/structure.js",
  "js/views/concurrency_charts.js",
  "js/views/host_memory.js",
  "js/app.js",
  "../query/kv_calculator.js",
].forEach(load);

const KVC = globalThis.KVC;
const app = KVC.app;

let passed = 0;
let failed = 0;
function ok(cond, msg) {
  if (cond) { passed++; }
  else { failed++; console.error(`  FAIL ${msg}`); }
}
function eq(actual, expected, msg) {
  if (Object.is(actual, expected)) { passed++; }
  else { failed++; console.error(`  FAIL ${msg}: got ${JSON.stringify(actual)}, want ${JSON.stringify(expected)}`); }
}

function findCatalogModel(name) {
  for (const fam of KVC.catalog.visibleFamilies()) {
    const m = (fam.models || []).find((x) => x.name === name);
    if (m) return m;
  }
  return null;
}

function defaultVariant(m) {
  return KVC.catalog.pickDefaultVariant(m, KVC.catalog.variantOptions(m));
}

// =========================================================================
// Test 1: Catalog "owner/repo" splitting, dedup, embedded fp8, syncDeviceForQuant
// =========================================================================
console.log("1. Catalog owner/repo, dedup, fp8 detection & syncDeviceForQuant:");
app.init();

eq(JSON.stringify(KVC.repo.parseRepoRef("", "Qwen/Qwen3-14B")),
   JSON.stringify({ owner: "Qwen", repo: "Qwen3-14B" }),
   "parseRepoRef splits combined repo with empty owner");
eq(JSON.stringify(KVC.repo.parseRepoRef("Eco-Tech", "Qwen/Qwen3-14B")),
   JSON.stringify({ owner: "Qwen", repo: "Qwen3-14B" }),
   "parseRepoRef overrides fallback owner when repo has slash");

for (const name of ["Qwen3-14B", "Llama-3.3-70B", "Command-R-V01"]) {
  const m = findCatalogModel(name);
  ok(Boolean(m), `${name} present in visibleFamilies`);
  const opts = KVC.catalog.variantOptions(m);
  ok(opts.length >= 1, `${name} has variant options`);
  ok(opts.every((v) => v.owner && v.repo && !v.repo.includes("/")), `${name} variants split owner/repo cleanly`);
  const vendorMatches = opts.filter((v) => m.vendorOwner && v.owner.toLowerCase() === m.vendorOwner.toLowerCase());
  eq(vendorMatches.length, m.vendorOwner ? 1 : 0, `${name} deduplicates vendor repo entry`);
}

for (const name of ["DeepSeek-R1", "Kimi-K2"]) {
  const m = findCatalogModel(name);
  const opts = KVC.catalog.variantOptions(m);
  const raw = opts.find((v) => v.kind === "raw") || opts[0];
  eq(raw && raw.quant, "fp8", `${name} embedded config reconciles official quant to fp8`);
}

fakeEl("f-device_type").value = "A2";
app.selectByName("DeepSeek-R1");
eq(fakeEl("f-device_type").value, "950DT", "selecting DeepSeek-R1 (fp8) syncs device_type to 950DT");

// =========================================================================
// Test 2: Kimi-K3 & Step-5-Preview isMoeConfig, layerSplit MTP slice, host_memory sync
// =========================================================================
console.log("2. Kimi-K3 & Step-5-Preview isMoeConfig, layerSplit slice & host_memory sync:");
for (const name of ["Kimi-K3", "Step-5-Preview"]) {
  const m = findCatalogModel(name);
  ok(Boolean(m), `${name} in catalog`);
  const def = defaultVariant(m);
  const cfg = KVC.catalog.activeModelConfig(m, def);
  const inner = KVC.util.innerConfig(cfg);
  eq(KVC.util.isMoeConfig(inner), true, `${name} detected as MoE by shared isMoeConfig`);
  const q = (def && def.quant) || m.default_quant || "bf16";
  const dev = (q === "fp8" || q === "fp4" || q === "fp4+fp8") ? "950DT" : "A2";
  const res = KVC.evaluate.evaluateFromConfig({
    model: name, quantization: q, device_type: dev, num_npus: 8,
    input_len: 4096, output_len: 1024, chat_template: "none",
    serving: { tp: 8, ep: 8, max_model_len: 16384, max_num_seqs: 64, max_num_batched_tokens: 8192, gpu_memory_utilization: 0.9, num_speculative_tokens: 0 },
    model_config: cfg, checkpoint_weight_gb_per_npu: 20,
  }, {});
  const c = res.combinations[0];
  KVC.hostMemory.render(res);
  const html = fakeEl("host-memory").innerHTML;
  ok(html.includes(`${KVC.util.roundN(c.mem_components.hccl, 3)} GiB`), `${name} host_memory HCCL matches engine`);
  ok(html.includes(`${KVC.util.roundN(c.mem_components.activation, 3)} GiB`), `${name} host_memory activation matches engine`);
  ok(html.includes("moe_activation_buffers"), `${name} host_memory renders MoE activation step`);
}

// MTP tail entry beyond num_hidden_layers must be sliced off
{
  const [numKv, nonKv, src] = KVC.profile.layerSplit({
    layer_types: ["full_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"],
  }, 4);
  eq(numKv, 2, "layerSplit slices layer_types to totalLayers (numKv)");
  eq(nonKv, 2, "layerSplit slices layer_types to totalLayers (nonKv)");
  eq(src, "layer_types", "layerSplit source is layer_types");

  const step5 = findCatalogModel("Step-5-Preview");
  const s5Inner = KVC.util.innerConfig(KVC.catalog.activeModelConfig(step5, defaultVariant(step5)));
  const [s5Kv, s5NonKv] = KVC.profile.layerSplit(s5Inner, s5Inner.num_hidden_layers);
  eq(s5Kv + s5NonKv, s5Inner.num_hidden_layers, "Step-5-Preview layerSplit sums to num_hidden_layers (92), not layer_types.length (95)");
}

// =========================================================================
// Test 3: DP > 1 without #f-max_num_seqs input (host_memory MC2 matches evaluate)
// =========================================================================
console.log("3. DP > 1 without #f-max_num_seqs input:");
{
  const v41Model = findCatalogModel("DeepSeek-V4.1-Flash-1017");
  const v41Def = defaultVariant(v41Model);
  const v41Cfg = KVC.catalog.activeModelConfig(v41Model, v41Def);
  registerMockSafetensorsRepo(v41Def.owner, v41Def.repo, [
    { name: "model.embed_tokens.weight", dtype: "BF16", shape: [129280, 5120] },
    { name: "model.layers.0.self_attn.o_proj.weight", dtype: "BF16", shape: [5120, 16384] },
    { name: "model.layers.0.self_attn.wq_b.weight", dtype: "BF16", shape: [24576, 512] },
    { name: "model.layers.0.mlp.experts.0.gate_proj.weight", dtype: "BF16", shape: [1536, 5120] },
    { name: "model.layers.61.eh_proj.weight", dtype: "BF16", shape: [5120, 10240] },
  ]);
  await KVC.checkpoint.moduleRowsFor(v41Def.owner, v41Def.repo, {
    tp: 4, ep: 8, isMoe: true, mainLayers: 61, enableMtp: true, modelType: v41Cfg.model_type,
  });

  app.selectByName("DeepSeek-V4.1-Flash-1017");
  fakeEl("f-tp").value = "4";
  fakeEl("f-dp").value = "2";
  fakeEl("f-ep").value = "8";
  app.state.dpAuto = false;
  app.state.epAuto = false;
  app.recompute();

  const r = app.state.result;
  const c = r && r.combinations && r.combinations[0];
  ok(Boolean(c), "DP=2 without #f-max_num_seqs computes combo");
  eq(app.state.weightStatus, "ready", "checkpoint cache hit leaves weightStatus=ready");
  eq(app.state.zeroMode, false, "zeroMode cleared once ready");
  eq(c.dp, 2, "combo.dp === 2");
  eq(c.mem_components.mc2BufferDepth, 64, "MC2 估算使用固定深度");
  const html = fakeEl("host-memory").innerHTML;
  ok(html.includes("MC2 缓冲深度(64)"), "显示 MC2 固定缓冲估算");
  ok(!html.includes("max_num_seqs("), "MC2 独立于调度参数");
  ok(html.includes(`${KVC.util.roundN(c.mem_components.hccl, 3)} GiB`), "host_memory HCCL matches engine for DP=2");
}

// =========================================================================
// Test 4: app.applyData (ep:0, num_speculative_tokens:0, A3+num_npus->dp, repoConfig+weightCaps)
// =========================================================================
console.log("4. app.applyData edge cases:");
app.state.epAuto = true;
app.applyData({ num_npus: 8, tp: 2, device_type: "A3" });
eq(fakeEl("f-device_type").value, "A3", "applyData sets device_type=A3");
eq(fakeEl("f-tp").value, "2", "applyData preserves tp=2");
eq(fakeEl("f-dp").value, "8", "applyData uses updated A3 chips/npu=2 so 8 npus / tp 2 = DP 8");

app.applyData({ ep: 0, num_speculative_tokens: 0 });
eq(fakeEl("f-ep").value, "0", "applyData sets ep=0");
eq(app.state.epAuto, false, "applyData(ep:0) marks epAuto=false");
eq(fakeEl("f-spec_type").value, "none", "applyData(num_speculative_tokens:0) sets spec_type=none");
eq(fakeEl("f-num_speculative_tokens").value, "0", "applyData(num_speculative_tokens:0) sets f-num_speculative_tokens=0");

// 切换模型不得复用上一个仓库的结构、投机能力和权重。
const stale = { num_hidden_layers: 999 };
app.state.repoConfig = stale;
app.state.weightCaps = { mtp: true, dspark: true };
app.selectByName("GLM-5.2");
ok(app.state.repoConfig !== stale, "model change drops stale config");
ok(!app.state.weightCaps?.dspark, "model change drops stale DSpark weights");

// =========================================================================
// Test 5: buildWeightLoadInput num_speculative_tokens & structure loading state
// =========================================================================
console.log("5. buildWeightLoadInput & structure loading state:");
app.selectByName("DeepSeek-V4.1-Flash-1017");
fakeEl("f-num_speculative_tokens").value = "1";
app.state.result = null;
app.beginWeightLoad("deepseek-ai", "DeepSeek-V4.1-Flash-1017");
app.weightLoadProgress(3, 10);
eq(fakeEl("weight-progress-label").textContent.includes("3 / 10"), true, "weightLoadProgress updates progress label (3 / 10) while loading");
const splitDuringLoad = fakeEl("weight-split").innerHTML;
ok(!splitDuringLoad.includes("model=?"), "structure.renderWeightSplit shows actual model name, not model=?");

// Verify rowsFromTensors includes active MTP weight when enableMtp=true (with real tensor bytes)
{
  const v41MtpModel = findCatalogModel("DeepSeek-V4.1-Flash-1017");
  const rowsRes = KVC.checkpoint.rowsFromTensors([
    { name: "model.embed_tokens.weight", dtype: "BF16", shape: [129280, 5120], bytes: 129280 * 5120 * 2 },
    { name: "model.layers.40.eh_proj.weight", dtype: "BF16", shape: [5120, 10240], bytes: 5120 * 10240 * 2 },
  ], {
    tp: 8, ep: 8, isMoe: true, mainLayers: 40, enableMtp: true,
    modelType: KVC.util.innerConfig(KVC.catalog.activeModelConfig(v41MtpModel, defaultVariant(v41MtpModel))).model_type,
  });
  ok(rowsRes && rowsRes.rows.some((r) => r.category === "MTP" && r.per_bytes > 0), "checkpoint rowsFromTensors includes active MTP weight when enableMtp=true");
}

// End-to-end check that initial loading buildWeightLoadInput passes num_speculative_tokens > 0 (enableMtp=true)
{
  const v4fModel = findCatalogModel("DeepSeek-V4-Flash");
  const v4fDef = defaultVariant(v4fModel);
  const v4fInner = KVC.util.innerConfig(KVC.catalog.activeModelConfig(v4fModel, v4fDef));
  registerMockSafetensorsRepo(v4fDef.owner, v4fDef.repo, [
    { name: "model.embed_tokens.weight", dtype: "BF16", shape: [129280, 5120] },
    { name: `model.layers.${v4fInner.num_hidden_layers}.eh_proj.weight`, dtype: "BF16", shape: [5120, 10240] },
  ]);
  app.selectByName("DeepSeek-V4-Flash");
  fakeEl("f-spec_type").value = "mtp";
  fakeEl("f-num_speculative_tokens").value = "3";
  app.state.result = null;
  app.state.weightStatus = null;
  app.recompute();
  await new Promise((r) => setTimeout(r, 30));
  const specHtml = fakeEl("weight-split").innerHTML;
  ok(!specHtml.includes("当前未启用 spec"), "buildWeightLoadInput passes num_speculative_tokens > 0 on initial load so Spec weight renders");
}

// =========================================================================
// Test 6: V4 (output_len=0 OOM -> 0) & V4/V4.1 (output_len >> input_len steady cap, OOM 0 个)
// =========================================================================
console.log("6. V4/V4.1 OOM and output_len >> input_len bounds:");
{
  const v4f = findCatalogModel("DeepSeek-V4-Flash");
  const cfg = KVC.catalog.activeModelConfig(v4f, defaultVariant(v4f));
  const oomRes = KVC.evaluate.evaluateFromConfig({
    model: v4f.name, quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: 4096, output_len: 0, chat_template: "none",
    serving: { tp: 8, ep: 8, max_model_len: 16384, max_num_seqs: 64, max_num_batched_tokens: 8192, gpu_memory_utilization: 0.9, num_speculative_tokens: 0 },
    model_config: cfg, checkpoint_weight_gb_per_npu: 58,
  }, {});
  const oomCombo = oomRes.combinations[0];
  eq(oomCombo.max_concurrency_vllm, 0, "V4 OOM with output_len=0 returns max_concurrency_vllm=0");
  eq(oomCombo.effective_concurrency.sweep.every((e) => e.effective_concurrency === 0), true, "V4 OOM sweep including p=1.0 returns 0");

  app.state.zeroMode = false;
  KVC.hostMemory.render(oomRes);
  KVC.kvMemory.render(oomRes);
  const concHtml = fakeEl("concurrency").innerHTML;
  ok(!concHtml.includes(">1 个<") && concHtml.includes("0 个"), "concurrency OOM displays 0 个 (not 1 个)");

  const longOutV4 = KVC.evaluate.evaluateFromConfig({
    model: v4f.name, quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: 512, output_len: 32768, chat_template: "none",
    serving: { tp: 8, ep: 8, max_model_len: 40960, max_num_seqs: 128, max_num_batched_tokens: 8192, gpu_memory_utilization: 0.9, num_speculative_tokens: 0 },
    model_config: cfg, checkpoint_weight_gb_per_npu: 36.476,
  }, {});
  const c4 = longOutV4.combinations[0];
  const steady4 = Math.floor(c4.num_blocks / c4.steady_blocks_per_request);
  ok(c4.max_concurrency_vllm <= steady4, `V4 output_len>>input_len concurrency (${c4.max_concurrency_vllm}) <= steady cap (${steady4})`);

  const v41 = findCatalogModel("DeepSeek-V4.1-Flash-1017");
  const cfg41 = KVC.catalog.activeModelConfig(v41, defaultVariant(v41));
  const longOutV41 = KVC.evaluate.evaluateFromConfig({
    model: v41.name, quantization: "w8a8", device_type: "950DT", num_npus: 8,
    input_len: 512, output_len: 32768, chat_template: "none",
    serving: { tp: 8, ep: 8, max_model_len: 40960, max_num_seqs: 128, max_num_batched_tokens: 8192, gpu_memory_utilization: 0.9, num_speculative_tokens: 1 },
    model_config: cfg41, checkpoint_weight_gb_per_npu: 44.904,
  }, {});
  const c41 = longOutV41.combinations[0];
  ok(c41.max_concurrency_vllm <= c41.max_concurrency_typical, `V4.1 output_len>>input_len concurrency (${c41.max_concurrency_vllm}) <= terminal decode cap (${c41.max_concurrency_typical})`);
}

// =========================================================================
// Test 7: V4.1 PP=2 stage views, tuple rebasing, enable_dsa_cp & missing ckpt error
// =========================================================================
console.log("7. V4.1 PP=2 views, rebasing, enable_dsa_cp & missing ckpt error:");
{
  const v41 = findCatalogModel("DeepSeek-V4.1-Flash-1017");
  const cfg41 = KVC.catalog.activeModelConfig(v41, defaultVariant(v41));
  const prof = KVC.profile.buildModelProfile(v41.name, "w8a8", cfg41, 1);
  const views = KVC.pp.stageViews(prof, [20, 20]);
  eq(views.length, 2, "PP=2 produces 2 stage views");
  eq(views[0]._pp_stage.has_emb, true, "Stage 0 has_emb=true");
  eq(views[0]._pp_stage.has_lm_head, false, "Stage 0 has_lm_head=false");
  eq(views[1]._pp_stage.has_lm_head, true, "Stage 1 has_lm_head=true");
  eq(views[1]._pp_stage.mtp_layers > 0, true, "Stage 1 carries mtp_layers");
  ok(views[1]._pp_draft_layers !== undefined, "Stage 1 preserves _pp_draft_layers");

  const kvSrc = KVC.util.dget(prof, "kv_source_layer_ids", null);
  const idxSrc = KVC.util.dget(prof, "index_source_layer_ids", null);
  if (Array.isArray(kvSrc)) {
    const s1 = views[1]._pp_stage;
    const rebasedKv = kvSrc.filter((id) => id >= s1.start && id < s1.end).map((id) => id - s1.start);
    ok(rebasedKv.every((id) => id >= 0 && id < (s1.end - s1.start)), "PP stage-1 kv_source_layer_ids rebase into [0, stageLayers)");
  }
  if (Array.isArray(idxSrc)) {
    const s1 = views[1]._pp_stage;
    const rebasedIdx = idxSrc.filter((id) => id >= s1.start && id < s1.end).map((id) => id - s1.start);
    ok(rebasedIdx.every((id) => id >= 0 && id < (s1.end - s1.start)), "PP stage-1 index_source_layer_ids rebase into [0, stageLayers)");
  }

  let threwMissingCkpt = false;
  try {
    KVC.evaluate.evaluateFromConfig({
      model: v41.name, quantization: "w8a8", device_type: "A2", num_npus: 16,
      input_len: 4096, output_len: 1024, chat_template: "none",
      serving: { tp: 8, pipeline_parallel_size: 2, ep: 8, max_model_len: 16384, max_num_seqs: 64, max_num_batched_tokens: 8192, gpu_memory_utilization: 0.9, num_speculative_tokens: 1 },
      model_config: cfg41,
    }, {});
  } catch (e) {
    threwMissingCkpt = /checkpoint|权重/i.test(e.message);
  }
  eq(threwMissingCkpt, true, "PP=2 rejects missing checkpoint weight without falling back");

  const ppRes = KVC.evaluate.evaluateFromConfig({
    model: v41.name, quantization: "w8a8", device_type: "950DT", num_npus: 16,
    input_len: 4096, output_len: 1024, chat_template: "none",
    enable_dsa_cp: true,
    serving: { tp: 8, pipeline_parallel_size: 2, ep: 8, max_model_len: 16384, max_num_seqs: 64, max_num_batched_tokens: 8192, gpu_memory_utilization: 0.9, num_speculative_tokens: 1 },
    model_config: cfg41, checkpoint_weight_gb_per_npu: 25,
  }, {});
  const ppC = ppRes.combinations[0];
  eq(ppC.pp, 2, "PP=2 combo carries pp=2");
  eq(ppC.pp_stages.length, 2, "PP=2 combo carries 2 pp_stages");
}

// =========================================================================
// Test 8: kv_memory zeroMode, over===true legend + warning, --pie-device-os, kpi.renderError
// =========================================================================
console.log("8. kv_memory zeroMode, over legend/warning, --pie-device-os & kpi.renderError:");
{
  KVC.kpi.renderError();
  const kpiHtml = fakeEl("kpi-tiles").innerHTML;
  const idxKv = kpiHtml.indexOf("KV Cache Size");
  const idxTok = kpiHtml.indexOf("Per Token Size");
  const idxConc = kpiHtml.indexOf("Max Concurrency");
  ok(idxKv >= 0 && idxKv < idxTok && idxTok < idxConc, "kpi.renderError() renders KV Cache Size -> Per Token Size -> Max Concurrency in order");

  app.state.zeroMode = true;
  KVC.kvMemory.render({});
  const zeroHtml = fakeEl("kv-memory").innerHTML;
  ok(!zeroHtml.includes("NaN"), "kv_memory zeroMode renders without NaN");
  ok(!zeroHtml.includes(">—<"), "kv_memory zeroMode renders 0 values instead of —");
  app.state.zeroMode = false;

  const v41 = findCatalogModel("DeepSeek-V4.1-Flash-1017");
  const cfg = KVC.catalog.activeModelConfig(v41, defaultVariant(v41));
  const overRes = KVC.evaluate.evaluateFromConfig({
    model: v41.name, quantization: "w8a8", device_type: "A2", num_npus: 8,
    input_len: 4096, output_len: 1024, chat_template: "none",
    serving: { tp: 8, ep: 8, max_model_len: 16384, max_num_seqs: 64, max_num_batched_tokens: 8192, gpu_memory_utilization: 0.9, num_speculative_tokens: 0 },
    model_config: cfg, checkpoint_weight_gb_per_npu: 60,
  }, {});
  KVC.kvMemory.render(overRes);
  const overHtml = fakeEl("kv-memory").innerHTML;
  ok(overHtml.includes("--pie-device-os"), "kv_memory uses distinct --pie-device-os color variable for OS slice");
  ok(overHtml.includes("OS 预留"), "kv_memory over===true keeps OS 预留 legend item (not popped)");
  ok(/超额|溢出|超出|不足/.test(overHtml), "kv_memory over===true shows overflow warning");
}

// =========================================================================
// Test 9: mem_model.activationParts({ mnbts: 0 }) === 0
// =========================================================================
console.log("9. mem_model.activationParts with explicit mnbts: 0:");
{
  const p = KVC.memModel.activationParts({ hidden: 7168, isMoe: true, topk: 8, ep: 8, dp: 1, mnbts: 0 });
  eq(p.baseBytes, 0, "activationParts baseBytes === 0 when mnbts === 0");
  eq(p.moeBytes, 0, "activationParts moeBytes === 0 when mnbts === 0");
  eq(p.total, 0, "activationParts total === 0 when mnbts === 0");
}

// =========================================================================
// Test 10: checkpoint.isMtpTensor ignores VL vision layers >= mainLayers
// =========================================================================
console.log("10. checkpoint.isMtpTensor ignores VL vision tower layers:");
{
  eq(KVC.checkpoint.isMtpTensor("vision_model.encoder.layers.61.self_attn.q_proj.weight", 61), false, "vision_model layers >= mainLayers is not MTP");
  eq(KVC.checkpoint.isMtpTensor("visual.blocks.62.attn.qkv.weight", 61), false, "visual blocks >= mainLayers is not MTP");
  eq(KVC.checkpoint.isMtpTensor("model.vision_tower.layers.61.mlp.fc1.weight", 61), false, "vision_tower layers >= mainLayers is not MTP");
  eq(KVC.checkpoint.isMtpTensor("model.layers.61.eh_proj.weight", 61), true, "text model layer >= mainLayers still recognized as MTP");
}

// =========================================================================
// Test 11: repo_meta.fetchConfig retries after transient failure
// =========================================================================
console.log("11. repo_meta.fetchConfig retries after transient failure:");
{
  let calls = 0;
  fetchOverride = async () => {
    calls++;
    if (calls === 1) return { ok: false, status: 503, async json() { return {}; } };
    return { ok: true, status: 200, async json() { return { hidden_size: 4096 }; } };
  };
  const first = await KVC.repo.fetchConfig("test-owner", "transient-repo");
  eq(first, null, "first failing fetchConfig returns null");
  const second = await KVC.repo.fetchConfig("test-owner", "transient-repo");
  eq(calls, 2, "second fetchConfig actually re-fetches instead of serving stale cached null");
  eq(second && second.hidden_size, 4096, "second fetchConfig succeeds with fetched config");
  fetchOverride = null;
}

// =========================================================================
// Test 12: PA.memory.estimate & PA.memory.apply
// =========================================================================
console.log("12. PA.memory.estimate & PA.memory.apply:");
{
  // Pre-seed both DeepSeek-V4.1-Flash-1017 and GLM-5.2 safetensors caches
  const glm = findCatalogModel("GLM-5.2");
  const glmDef = defaultVariant(glm);
  const glmInner = KVC.util.innerConfig(KVC.catalog.activeModelConfig(glm, glmDef));
  registerMockSafetensorsRepo(glmDef.owner, glmDef.repo, [
    { name: "model.embed_tokens.weight", dtype: "BF16", shape: [151552, 6144] },
    { name: "model.layers.0.self_attn.q_proj.weight", dtype: "BF16", shape: [6144, 6144] },
    { name: "model.layers.0.mlp.experts.0.gate_proj.weight", dtype: "BF16", shape: [2048, 6144] },
  ]);
  await KVC.checkpoint.moduleRowsFor(glmDef.owner, glmDef.repo, {
    tp: 8, ep: 8, isMoe: true, mainLayers: glmInner.num_hidden_layers, enableMtp: false, modelType: glmInner.model_type,
  });

  // Select V4.1 with warm cache & verify estimate({ tp: 2 }) recomputes DP and reslices weight
  app.selectByName("DeepSeek-V4.1-Flash-1017");
  fakeEl("f-tp").value = "8";
  fakeEl("f-dp").value = "1";
  fakeEl("f-ep").value = "8";
  app.state.dpAuto = false;
  app.recompute();
  eq(app.state.weightStatus, "ready", "V4.1 cache warm -> weightStatus=ready");
  const wTp8 = app.state.result.combinations[0].weight_per_npu_gb;

  const estTp2 = globalThis.PA.memory.estimate({ tp: 2 });
  ok(!estTp2.error, `PA.memory.estimate({ tp: 2 }) succeeds (${estTp2.error || "ok"})`);
  eq(estTp2.combo && estTp2.combo.dp, 4, "PA.memory.estimate({ tp: 2 }) clears stale dp=1 and recomputes DP=4 for 8 NPUs");
  ok(estTp2.gib && estTp2.gib.weight_per_rank > wTp8,
     `PA.memory.estimate({ tp: 2 }) resliced cached weight (${estTp2.gib && estTp2.gib.weight_per_rank} > ${wTp8})`);

  // Switch to cached GLM-5.2 synchronously via PA.memory.apply
  const cachedApply = globalThis.PA.memory.apply({ model: "GLM-5.2" });
  ok(!cachedApply.error, `PA.memory.apply({ model: "GLM-5.2" }) succeeds synchronously when cached (${cachedApply.error || "ok"})`);
  ok(cachedApply.gib && cachedApply.gib.weight_per_rank > 0, "PA.memory.apply returns positive gib.weight_per_rank when cached");
  eq(globalThis.PA.memory.get_context().model, "GLM-5.2", "get_context reflects applied model GLM-5.2");

  const memory = globalThis.PA.memory;
  const captures = { cudagraph_capture_sizes: [4, 4, 8, 0] };
  const eagerApply = memory.apply({ model: "GLM-5.2", compilation_config: captures, enforce_eager: true });
  eq(eagerApply.gib.npu_graph, 0, "eager suppresses graph capture");
  const restoredGraph = memory.estimate({ enforce_eager: false }).gib.npu_graph;
  ok(restoredGraph > 0 && restoredGraph < cachedApply.gib.npu_graph, "two distinct positive capture sizes");
  eq(memory.apply({ enforce_eager: false }).gib.npu_graph, restoredGraph, "partial apply retains sizes");
  const layers = glmInner.num_hidden_layers;
  const ppApply = memory.apply({ tp: 2, dp: 2, pipeline_parallel_size: 2, ep: 0,
    pp_layer_partition: [1, layers - 1], num_speculative_tokens: 0 });
  ok(!ppApply.error, "cached PP apply: " + (ppApply.error || "ok"));
  eq(memory.get_context().pp, 2, "context includes PP");
  eq(memory.get_context().pp_layer_partition.join(","), "1," + (layers - 1), "context reports actual layers");
  eq(memory.get_context().num_npus, 8, "apply multiplies TP, DP and PP");
  eq(ppApply.pool.pp_stages.length, 2, "apply returns both stages");
  eq(ppApply.pool.stage_weight_source, "provided", "cached PP uses tensor headers");
  eq(ppApply.concurrency.prefill.total, app.state.result.combinations[0].pd_concurrency.prefill.total_concurrency, "page/API prefill");
  eq(ppApply.concurrency.decode.total, app.state.result.combinations[0].pd_concurrency.decode.total_concurrency, "page/API decode");
  eq(fakeEl("pp-details").hidden, false, "details visible with PP");
  const estimate4 = memory.estimate({ pp: 4 });
  eq(estimate4.assumptions.num_npus, 16, "PP-only override preserves TP/DP");
  eq(estimate4.pool.pp_stages.length, 4, "PP-only estimate clears old partition");
  eq(memory.get_context().pp, 2, "estimate is read-only");
  ok(memory.estimate({ pp: 2, pp_layer_partition: "0," + layers }).error.includes("0 层"), "zero layer rejected");
  ok(memory.apply({ num_npus: 3, dp: 2, tp: 2, pp: 4 }).error.includes("不匹配"), "inconsistent cards rejected");
  const back = memory.apply({ pp: 1 });
  ok(!back.error && fakeEl("pp-details").hidden, "return to PP1 clears details and stage weights");

  // Switch to uncached Qwen3-8B -> synchronous loading response
  const uncachedApply = globalThis.PA.memory.apply({ model: "Qwen3-8B" });
  eq(uncachedApply.phase, "weight_loading", "PA.memory.apply returns phase=weight_loading when target model is not cached");
}

// =========================================================================
// Test 13: UI DSpark spec_method preservation & host_memory sync / SWA rendering
// =========================================================================
console.log("13. DSpark spec_method & host_memory sync / SWA rendering:");
{
  app.selectByName("DeepSeek-V4-Flash-0731");
  eq(fakeEl("f-gpu_memory_utilization").value, "0.9",
    "DeepSeek-V4-Flash 默认 gpu_memory_utilization 对齐 GitCode 页面");
  ok(fakeEl("form-runtime").innerHTML.includes("f-max_num_seqs"),
    "DeepSeek-V4-Flash 表单渲染 max_num_seqs");
  ok(fakeEl("form-runtime").innerHTML.includes("f-async_scheduling"),
    "DeepSeek-V4-Flash 表单渲染 async scheduling");
  eq(fakeEl("f-max_num_seqs").value, 64, "DeepSeek-V4-Flash max_num_seqs 默认 64");
  eq(fakeEl("fw-indexer_kv_dtype").style.display, "none",
    "DeepSeek-V4-Flash 不额外展示索引缓存精度");
  eq(fakeEl("fw-attention_backend").style.display, "none",
    "DeepSeek-V4-Flash 不额外展示 V4.1 注意力后端");
  app.selectByName("DeepSeek-V4.1-Flash-1017");
  fakeEl("f-spec_type").value = "mtp";
  fakeEl("f-num_speculative_tokens").value = "5";
  app.recompute();
  const effIn = app.buildEffInput();
  eq(effIn.spec_method, "dspark", "buildEffInput preserves dspark spec_method on V4.1 when draft weights are DSpark");
  eq(effIn.serving.async_scheduling, undefined, "buildEffInput does not send serving.async_scheduling from UI");
  eq(effIn.serving.max_num_seqs, 64, "buildEffInput sends serving.max_num_seqs from UI");
  eq(app.state.result && app.state.result.combinations[0].v41_layout.draft_slots, 4,
    "V4.1 UI computes draft_slots = spec - 1 = 4");
  eq(app.state.result && app.state.result.combinations[0].v41_layout.async_scheduling, true,
    "UI defaults V4.1 async_scheduling to true when input is removed");

  // Engine API still supports async_scheduling=false and host_memory renders sync formula correctly
  const syncInput = Object.assign({}, effIn, {
    serving: Object.assign({}, effIn.serving, { async_scheduling: false }),
  });
  const syncRes = KVC.evaluate.evaluateFromConfig(syncInput, {});
  eq(syncRes.combinations[0].v41_layout.async_scheduling, false,
    "Engine serving.async_scheduling=false propagates false to v41_layout");
  KVC.hostMemory.setActiveTab("decode");
  KVC.hostMemory.render(syncRes);
  const concHtmlSync = fakeEl("concurrency").innerHTML;
  const concSyncText = concHtmlSync.replace(/data-tex="[^"]*"/g, "");
  ok(!concHtmlSync.includes("L_{\\text{total}} - 2 - \\text{spec}"), "V4.1 sync mode host_memory does not display L_total - 2 - spec");
  ok(concHtmlSync.includes("L_{\\text{proc}} = L_{\\text{last}} - 1 - 0") && !concSyncText.includes("− 2 −"),
    "V4.1 sync mode host_memory displays last forward minus one with no in-flight tokens");
  KVC.hostMemory.setActiveTab("prefill");
}

console.log("14. GLM-5.3-Flash 仓库、精度与多模态输入");
{
  const w8 = "Eco-Tech/GLM-5.3-Flash-w8a8";
  const kv = fakeEl("f-kv_cache_dtype");
  ok(app.selectByName("glm5.3-flash"), "Flash alias");
  eq(app.state.currentModel.name, "GLM-5.3-Flash", "Flash alias not GLM-5.3");
  eq(app.state.variantOptions.length, 4, "four repositories");
  eq(app.buildEffInput().weight_repo, w8 + "-mxfp8", "MXFP8 is the default repository");
  eq(kv.value, "fp8", "950DT MXFP8");
  app.applyData({ device_type: "950PR" });
  eq(kv.value, "auto", "950PR automatic");
  app.applyData({ weight_repo: w8, device_type: "A3", input_len: 5120 });
  eq(kv.value, "int8", "A3 W8A8");
  eq(app.buildEffInput().input_len, 5120, "image tokens counted once");
  app.applyData({ device_type: "A2" });
  eq(kv.value, "auto", "A2 automatic");
  kv.value = "bf16";
  kv.dispatch("change");
  app.applyData({ device_type: "A3" });
  eq(kv.value, "bf16", "manual BF16 survives device switch");
  app.applyData({ kv_cache_dtype: "auto" });
  app.applyData({ weight_repo: w8 + "-mxfp8", device_type: "950DT" });
  eq(kv.value, "auto", "explicit auto survives repository switch");
  for (const suffix of ["", "-BF16"]) {
    app.applyData({ model: "GLM-5.3-Flash", weight_repo: "ZhipuAI/GLM-5.3-Flash" + suffix });
    eq(kv.value, "auto", "official repository " + suffix);
  }
  for (const repo of ["GLM-5.3-Flash-w8a8", "GLM-5.3-Flash-w8a8-mxfp8"]) {
    registerMockSafetensorsRepo("Eco-Tech", repo, [
      { name: "model.visual.downsample.weight", dtype: "BF16", shape: [4096, 1024, 2, 2] },
      { name: "model.language_model.layers.3.self_attn.q_b_proj.weight", dtype: "BF16", shape: [16384, 1536] },
      { name: "model.language_model.layers.45.self_attn.q_b_proj.weight", dtype: "BF16", shape: [16384, 1536] },
    ]);
    await KVC.checkpoint.moduleRowsFor("Eco-Tech", repo, { tp: 8, mainLayers: 45, modelType: "glm5_next_text" });
    const mx = repo.endsWith("mxfp8");
    const query = globalThis.PA.memory;
    const applied = query.apply({ model: "glm5.3-flash", weight_repo: "Eco-Tech/" + repo,
      device_type: mx ? "950DT" : "A3", tp: 8, dp: 1, input_len: 5120, output_len: 1024,
      kv_cache_memory_gb: 20, num_speculative_tokens: 0 });
    ok(applied.ok, "PA.apply Flash " + (applied.error || repo));
    eq(query.get_context().kv_cache_dtype, mx ? "fp8" : "int8", "context precision");
    const estimate = query.estimate({});
    const c = app.state.result.combinations[0];
    eq(estimate.pool.block_size, c.block_size, "PA and page block size");
    eq(c.runtime_meta.indexer_kv_dtype, mx ? "fp8" : "auto", "KPool precision");
    eq(estimate.pool.num_blocks, mx ? 2751 : 2647, "PA pool blocks");
    eq(estimate.concurrency.prefill.total, c.pd_concurrency.prefill.total_concurrency, "PA prefill");
    eq(estimate.concurrency.decode.total, c.pd_concurrency.decode.total_concurrency, "PA decode");
    ok(query.estimate({ weight_repo: mx ? w8 : w8 + "-mxfp8" }).error, "estimate rejects stale weights");
  }
  app.selectByName("GLM-5.3");
  eq(app.buildEffInput().kv_cache_dtype, null, "no precision leak into original GLM-5.3");
}

// 坏分片不能返回部分权重。
for (const [repo, dtype, offsets, reason] of [
  ["unknown", "UNKNOWN", [0, 4], "未知权重 dtype"],
  ["size", "BF16", [0, 3], "权重字节与形状不一致"],
  ["gap", "BF16", [1, 5], "权重数据偏移"],
  ["missing", "BF16", [0, 4], "索引中的张量缺失"],
]) {
  registerMockSafetensorsRepo("invalid", repo, [{ name: "x", dtype, shape: [2], offsets }]);
  if (repo === "missing") mockRepos.get("invalid/missing").indexJson.weight_map.y = "model.safetensors";
  let message = "";
  try { await KVC.checkpoint.moduleRowsFor("invalid", repo, {}); }
  catch (error) { message = error.message; }
  ok(message.includes(reason), "reject invalid checkpoint " + repo + " " + message);
}

console.log(`\nregression: ${passed} passed, ${failed} failed`);
process.exit(failed > 0 ? 1 : 0);
