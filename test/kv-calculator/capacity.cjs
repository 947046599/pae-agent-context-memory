// Offline capacity checks. Run from any directory with Node 18+.
const assert = require("node:assert/strict");
const { K, C, ms, inn, get, input, run, combo, assertBoundary, bridge } = require("./capacity_helpers.cjs");
// 复算仅适用于 950DT / auto / Async / 无 spec / 单个 prompt chunk 的统一样例。
// 复用引擎选出的块长。压缩族采用该版本页宽，逐 token 枚举 D 峰值。
function reference(k, tp, b) {
  const L = k.num_hidden_layers,
    type = k.model_type,
    ceil = Math.ceil;
  let full = [b],
    windows = [],
    fixed = 0,
    extra = 0,
    trunc = 0;
  let bytes,
    f = L;
  if (type === "glm5_next_text") {
    assert.equal(tp, 8);
    assert.equal(b, 640);
    bytes = 12 * 640 * 1024 + 11 * 160 * 256;
    fixed = 4;
    extra = 3;
    trunc = 1;
  } else if (type === "deepseek_v4") {
    assert.equal(b, 64);
    full = [256, 8192];
    windows = [[64, 128], [64, 128], [4, 8], [8, 128]];
    trunc = 1;
    bytes = ceil(L / 2) * (8448 + 38912);
  } else if (type === "deepseek_v41") {
    fixed = 1;
    trunc = 1;
    windows = Array(10).fill([128, 128]);
    bytes = 3 * 131072 + 69632;
  } else if (type === "step3p5" || type === "step5") {
    f = k.layer_types.slice(0, L).filter((s) => s === "full_attention").length;
    windows = Array(ceil((L - f) / f)).fill([128, 512]);
    const summary = type === "step5" ? 32 : 0;
    fixed = Number(type === "step5");
    trunc = 1;
    bytes = f * b * (4 * k.head_dim + summary);
  } else {
    if (type === "kimi_linear")
      f = k.linear_attn_config.full_attn_layers.length;
    if (type === "bailing_hybrid") f = Math.floor(L / k.layer_group_size) + L % k.layer_group_size;
    if (type === "qwen3_next" || type.startsWith("qwen3_5"))
      f = k.layer_types?.filter((s) => s === "full_attention").length || L / 4;
    if (f < L) {
      fixed = extra = ceil((L - f) / f);
      trunc = 1;
    }
    if (k.kv_lora_rank) {
      const idx = k.index_head_dim ? (k.indexer_types?.filter(x => x === 'full').length ?? (k.index_topk_freq === 4 ? 21 : L)) : 0;
      bytes =
        2 *
        b *
        (f * (k.kv_lora_rank + k.qk_rope_head_dim) +
          idx * (k.index_head_dim || 0));
    } else {
      const dim = k.head_dim || k.hidden_size / k.num_attention_heads;
      const sparse = k.sparse_attention_config;
      const idx = sparse
        ? sparse.sparse_attention_freq.filter(Boolean).length *
          sparse.sparse_index_dim *
          2
        : 0;
      bytes = b * (4 * f * dim * Math.max(1, k.num_key_value_heads / tp) + idx);
    }
  }
  const blocks = Math.floor((20 * 2 ** 30) / bytes),
    u = blocks - 1;
  function held(n, processed) {
    let total = fixed;
    for (const sz of full) total += ceil(n / sz);
    for (const [sz, width] of windows)
      total +=
        ceil(n / sz) - Math.floor(Math.max(0, processed - width + 1) / sz);
    return total;
  }
  const prompt = 4096 - trunc,
    // 本地续算只需保留上一状态块。外部 KV 同步加载的检查不适用于 P。
    adm = held(prompt, 0) + (prompt > b ? extra : 0),
    resident = held(prompt, prompt);
  let peak = resident;
  for (let n = 4096; n < 5120; n++) {
    const crosses = ceil(n / b) > ceil(Math.max(4096, n - 2) / b);
    peak = Math.max(peak, held(n, n - 2) + (crosses ? extra : 0));
  }
  return {
    bytes,
    blocks,
    p: Math.max(0, 1 + Math.floor((u - adm) / resident)),
    d: Math.floor(u / peak),
  };
}

const brief = (c) => ({
  kv: c.available_kv_gb,
  N: c.num_blocks,
  bytes: c.bytes_per_block,
  P: c.pd_concurrency.prefill.total_concurrency,
  D: c.pd_concurrency.decode.total_concurrency,
  effective: c.effective_concurrency.sweep[0].effective_concurrency,
});

const q = {
  ...input(get("Qwen3-8B")),
  input_len: 4096,
  kv_cache_memory_gb: 20,
};
const base = combo(q);
assert.equal(brief(base).effective, 227);
assert.equal(base.kv_cache_size, 1165056);
// check_stop 在采样后执行，最后一个 token 无需再做前向。
assert.equal(brief(combo({ ...q, output_len: 1025 })).D, 227);
assert.equal(brief(combo({ ...q, output_len: 1026 })).D, 221);
assert.deepEqual(K.pp.defaultPartition(61, 4), [15, 15, 16, 15]);
const mini = run({ ...input(get("MiniMax-M3")), kv_cache_dtype: "fp8" });
const miniRank = mini.combinations[0];
assert.equal(mini.kv_bytes_per_token, miniRank.kv_bytes_per_token);
assert.equal(miniRank.bytes_per_block, 128 * (52 * 2 * 80 + 5 * 2 * 128 + 57 * 128 + 3 * 2 * 128 * 2));
const visible = combo({ ...q, npu_hbm_override_gb: 60, hbm_is_visible: true });
assert.equal(visible.os_reserved_gb, 0);
assert.ok(combo({ ...q, npu_hbm_override_gb: 60 }).os_reserved_gb > 0);
for (const [name, peak, concurrency] of [["Qwen3.5-9B", 20, 341], ["GLM-5.3-Flash", 15, 172]]) {
  const i = input(get(name));
  const c = combo({ ...i, input_len: 4096, kv_cache_memory_gb: 20 });
  assert.equal(c.pd_concurrency.decode.peak_held_blocks, peak, name);
  assert.equal(brief(c).D, concurrency, name);
}
// SlidingWindowSpec.max_memory_usage_bytes 在窗口边界保留一个额外块。
for (const [name, old, needed] of [
  ["Step-3.5-Flash", 259, 260], ["Step-3.7-Flash", 259, 260],
  ["DeepSeek-V4.1-Flash", 715, 716], ["DeepSeek-V4.1-Flash-1017", 715, 716],
]) {
  const i = input(get(name));
  i.input_len = 4096;
  i.serving.max_model_len = 8192;
  const page = combo(i).bytes_per_block / 2 ** 30;
  for (const blocks of [old, needed - 1, needed]) {
    const f = combo({ ...i, kv_cache_memory_gb: page * blocks }).runtime_meta.feasibility;
    assert.equal(f.required_blocks, needed, name);
    assert.equal(f.startup_fit, blocks === needed, name);
  }
}

assert.equal(base.runtime_meta.rank_page_bytes_per_token, 18432);
const shortMml = combo({ ...q, serving: { ...q.serving, max_model_len: 4096 } });
assert.ok(shortMml.kv_cache_size > 0);
assert.throws(
  () => combo({ ...q, serving: { ...q.serving, gpu_memory_utilization: 1.2 } }),
  /gpu_memory_utilization/,
);
assert.equal(
  combo({ ...q, kv_cache_memory_gb: 120 }).runtime_meta.feasibility
    .physical_fit,
  false,
);
assert.equal(
  combo({ ...q, kv_cache_memory_gb: 0.5 }).runtime_meta.feasibility.startup_fit,
  false,
);
// 100% 共享前缀、无输出、无额外私有页。先扣除一个保留块。
const sharedInput = {
  ...q,
  output_len: 0,
  defaults: { prefix_cache_hit_rates: [1, 0] },
};
const onePageGiB = base.bytes_per_block / 2 ** 30;
assert.equal(combo({ ...sharedInput, kv_cache_memory_gb: 0 }).num_blocks,
  combo({ ...sharedInput, kv_cache_memory_gb: null }).num_blocks);
for (const blocks of [0, 1, 32, 33]) {
  const tiny = combo({ ...sharedInput, kv_cache_memory_gb: (blocks || 0.5) * onePageGiB });
  const [cold, hot] = tiny.effective_concurrency.sweep;
  assert.equal(cold.hit_rate, 0);
  assert.equal(cold.effective_concurrency, blocks === 33 ? 1 : 0);
  assert.equal(hot.effective_concurrency, blocks === 33 ? null : 0);
}
let devices = 0,
  variants = 0;
for (const m of ms) {
  const k = inn(m),
    tp = k.num_attention_heads % 8 || m.name === "Qwen3.5-0.8B" ? 4 : 8,
    i = input(m, tp);
  i.input_len = 4096;
  i.serving.async_scheduling = true;
  const c = combo({ ...i, kv_cache_memory_gb: 20 }),
    a = brief(c);
  assertBoundary(c, m.name);
  const e = reference(k, tp, c.block_size);
  assert.deepEqual(
    [a.bytes, a.N, a.P, a.D],
    [e.bytes, e.blocks, e.p, e.d],
    m.name,
  );
  assert.ok(
    combo({
      ...i,
      input_len: 8192,
      serving: { ...i.serving, max_model_len: 4096 },
    }).kv_cache_size > 0,
    m.name,
  );
  for (const dev of ["950DT", "950PR", "A2", "A3"])
    for (const asyncOn of [true, false]) {
      const x = {
        ...i,
        num_npus: dev === "A3" ? tp / 2 : tp,
        device_type: dev,
        quantization: "w8a8",
        serving: { ...i.serving, async_scheduling: asyncOn },
      };
      const y = run(x),
        b = y.combinations[0],
        mc = b.mem_components;
      const exp =
        (y.npu_hbm_gb - b.os_reserved_gb) * 0.9 -
        25 -
        mc.activation -
        mc.nonTorch;
      assert.ok(
        Math.abs(Math.max(0, exp) - b.available_kv_gb) <= 0.000051,
        m.name,
      );
      const mns1 = combo({ ...x, serving: { ...x.serving, max_num_seqs: 1 } });
      if (dev === "A2" && mc.hcclMC2 > 0) {
        assert.equal(mns1.mem_components.mc2BufferDepth, 1, m.name);
      } else {
        assert.deepEqual(brief(mns1), brief(b), m.name);
      }
      assertBoundary(b, m.name + dev + asyncOn);
      devices++;
    }
  for (const v of C.variantOptions(m)) {
    const x = input(m, tp, v);
    x.input_len = 4096;
    const cfg = K.util.innerConfig(x.model_config);
    assert.ok(
      cfg.num_hidden_layers > 0 && combo(x).bytes_per_block > 0,
      v.repo,
    );
    if (v.config)
      for (const key of [
        "compress_ratios",
        "max_position_embeddings",
        "num_attention_heads",
        "num_hidden_layers",
      ]) {
        const value = K.util.innerConfig(v.config)[key];
        if (value != null)
          assert.deepEqual(cfg[key], value, v.repo + " " + key);
      }
    variants++;
  }
}
assert.ok(ms.length >= 85 && variants >= 186);
const m = get("DeepSeek-V4-Flash");
const v = C.variantOptions(m).find((v) => /DSpark/i.test(v.repo));
const ds = input(m, 8, v);
ds.spec_method = "dspark";
ds.serving.block_size = 32; // Historical DSpark deployment
ds.serving.num_speculative_tokens = 3;
const ratios = ds.model_config.compress_ratios;
assert.equal(ratios.length, 46);
assert.equal(ratios.length - ds.model_config.num_hidden_layers, 3);
const dc = combo({ ...ds, kv_cache_memory_gb: 20 });
const db = brief(dc);
assert.deepEqual(
  [dc.v4_layout.num_layer_tuples, db.bytes, db.N, db.P, db.D],
  [25, 592000, 36275, 130, 181],
);
const glm = input(get("GLM-5.2"));
for (const [indexer, kBytes, scale] of [["auto", 256, 0], ["int8", 128, 2], ["fp8", 128, 4], ["mxfp4", 64, 4]]) {
  const flags = indexer === "int8" ? { enable_sparse_li_c8: true } : { indexer_kv_dtype: indexer };
  const layout = K.evaluate.evaluateFromConfig({ ...glm, ...flags, device_type: "950DT", kv_cache_dtype: "fp8" }).glm_dsa_structural;
  assert.deepEqual([layout.main_per_token_bytes, layout.indexer_k_per_token_bytes, layout.indexer_scale_per_token_bytes],
    [656, kBytes, scale]);
}
const int8Main = run({ ...glm, device_type: "A2", quantization: "w8a8", kv_cache_dtype: "int8" });
assert.equal(int8Main.glm_dsa_structural.main_per_token_bytes, 656);
assert.equal(int8Main.glm_dsa_structural.indexer_k_per_token_bytes, 256);
Object.assign(glm.serving, { num_speculative_tokens: 3, max_model_len: 16384 });
assert.equal(
  combo({ ...glm, input_len: 15360, kv_cache_memory_gb: 20 }).pd_concurrency
    .decode.peak_held_blocks,
  128,
);

// v0.35 rank-local capacity, admission and launch constraints.
function fixedPool(name, tp = 8) {
  const i = input(get(name), tp);
  i.input_len = 4096;
  i.kv_cache_memory_gb = 20;
  i.serving.max_model_len = 8192;
  return i;
}
const step = fixedPool("Step-5-Preview");
const stepResult = combo(step);
assert.deepEqual([brief(stepResult).P, brief(stepResult).D], [200, 162]);
assert.equal(stepResult.runtime_meta.feasibility.required_blocks, 261);
assert.equal(brief(combo({ ...step, input_len: 4097 })).P, 200);
assert.throws(() => combo({ ...step, kv_cache_dtype: "fp8" }), /Step-5/);
assert.throws(() => combo(fixedPool("Step-5-Preview", 2)), /KV 头/);
assert.throws(() => combo(fixedPool("DeepSeek-V4-Flash", 16)), /TP=8/);
assert.throws(() => combo(fixedPool("DeepSeek-V4.1-Flash", 16)), /TP=8/);
const v41PP = fixedPool("DeepSeek-V4.1-Flash");
v41PP.num_npus = 32;
v41PP.serving.pipeline_parallel_size = 4;
const stages41 = combo(v41PP).pp_stages;
assert.equal(stages41[3].bytes_per_block, 7 * 131072 + 3 * 69632);
assert.equal(stages41[0].num_blocks, Math.min(...stages41.map(s => s.local_num_blocks)));
const swPP = fixedPool("Step-3.5-Flash", 4);
swPP.num_npus = 8;
Object.assign(swPP.serving, { pipeline_parallel_size: 2, max_num_batched_tokens: 1024, max_model_len: 32768 });
assert.equal(combo(swPP).runtime_meta.feasibility.required_blocks, 344);
for (const [name, blocks] of [["Ling-2.5-1T", 54], ["Ling-3.0-flash", 48], ["Qwen3-8B", 65]]) {
  const i = fixedPool(name);
  const stride = combo(i).bytes_per_block;
  for (const n of [blocks - 1, blocks]) {
    const f = combo({ ...i, kv_cache_memory_gb: n * stride / 2 ** 30 }).runtime_meta.feasibility;
    assert.equal(f.required_blocks, blocks);
    assert.equal(f.startup_fit, n === blocks);
  }
}
const implicit = fixedPool("Qwen3-8B");
delete implicit.serving.gpu_memory_utilization;
assert.equal(combo(implicit).gpu_memory_utilization, 0.92);
const solver = K.poolSolver;
const aligned = [
  { kind: "full", blockSize: 640 },
  { kind: "fixed_overhead", blockSize: 640, blocks: 4, alignGroups: 3 },
];
// Scheduler._mamba_block_aligned_split + AscendMambaManager 的冷启动与续批。
for (const [budget, tokens, chunks, allocated, gate] of [
  [512, 512, 1, 5, 5], [512, 513, 2, 5, 5], [512, 641, 3, 9, 9],
  [512, 1280, 4, 9, 9], [8192, 1280, 2, 9, 9], [8192, 1281, 2, 10, 10],
]) {
  const a = solver.evalAdmissionAndChunkPeak(aligned, tokens, 0, { mnbts: budget, admOverheadDelta: 3 });
  assert.deepEqual([a.chunks, a.multi_chunk_peak, a.required], [chunks, allocated, gate]);
}
for (const truncate of [false, true]) {
  const pd = solver.solveMaxSingleSeqLenPD(aligned, 6, {
    mnbts: 8192, maxModelLen: 3000, admOverheadDelta: 3, needTruncate: truncate,
  });
  assert.equal(pd.prefill.max_tokens, 640 + Number(truncate));
}

const groups = solver.buildV41Groups(128, 128, 11, true);
const opts = {
  inputLen: 16384,
  maxModelLen: 500000,
  spec: 5,
  asyncOn: true,
  needTruncate: true,
  mnbts: 4096,
  inFlightCap: 8192,
};
let safe = opts.inputLen;
while (safe < 168 * 128) {
  const l = safe + 1,
    // Last synchronous input excludes the final sample. One pending
    // verification contributes five unverified drafts to the next query.
    query = l - 1 + Math.min(1, Math.max(0, l - opts.inputLen - 2)) * 5,
    alloc = Math.ceil((query + 10) / 128),
    skipped = Math.floor((query - 7 - 128 + 1) / 128);
  if (alloc + 1 + 11 * (alloc - skipped) > 168) break;
  safe = l;
}
assert.equal(safe, 17138);
assert.equal(
  solver.solveMaxSingleSeqLenPD(groups, 168, opts).decode.max_tokens,
  safe,
);
for (let u = 0; u <= 20; u++)
  for (let h = 0; h <= 6; h++)
    for (let a = 0; a <= 7; a++)
      for (const shared of [0, 2]) {
        const tier = solver.solveConcurrencyTiers(
          u,
          a,
          shared,
          { peak_held: h, end_held: h, start_held: h },
          1,
        );
        let n = 0;
        if (h === 0) n = u >= a + shared ? null : 0;
        else while ((n + 1) * h + shared <= u && n * h + a + shared <= u) n++;
        assert.equal(tier.eff_sawtooth_safe, n);
      }
const weights = [];
for (let l = 0; l < 48; l++)
  for (const k of ["k", "v"])
    weights.push({
      name: "model.layers." + l + ".self_attn." + k + "_proj.weight",
      dtype: "BF16",
      shape: [512, 2048],
      bytes: 512 * 2048 * 2,
    });
const shard = (tensors, extra = {}) =>
  K.checkpoint.rowsFromTensors(tensors, {
    mainLayers: 48,
    tp: 8,
    ep: 8,
    modelType: "qwen3_moe",
    isMoe: true,
    numKeyValueHeads: 4,
    numAttentionHeads: 32,
    ...extra,
  });
const total = (out) => out.rows.reduce((s, r) => s + r.per_bytes, 0);
const expertTensor = [{ name: "model.layers.0.mlp.experts.0.up_proj.weight", dtype: "INT8",
  shape: [128, 1024], bytes: 128 * 1024 }];
assert.equal(total(shard(expertTensor, { ep: 24, numExperts: 128 })), 6 * 1024);
assert.equal(total(shard([{ name: "mlp1.1.weight", dtype: "BF16", shape: [32, 64], bytes: 4096 }],
  { modelType: "internvl_chat" })), 4096);
const vector = name => ({ name, shape: [128, 64], bytes: 16384, dtype: "BF16" });
const tied = [vector("model.embed_tokens.weight"), vector("lm_head.weight")];
assert.equal(total(shard(tied, { tieWordEmbeddings: true })), 2048);
assert.deepEqual(shard(tied, { tieWordEmbeddings: true, ppPartition: [24, 24] }).stageBytes, [2048, 2048]);
const visual = ["attn.qkv.weight", "ls1", "mlp.fc2.bias"].map(n => vector("vision_model.encoder.layers.0." + n));
assert.equal(total(shard(visual, { visionHeads: 25 })), 3 * 16384);
assert.equal(total(shard(visual, { visionHeads: 24 })), 2 * 16384 + 2048);
const sliced = shard(weights, { ppPartition: [16, 32] });
assert.equal(total(sliced), 48 * 2 ** 20);
assert.deepEqual(sliced.stageBytes, [16 * 2 ** 20, 32 * 2 ** 20]);
const projection = (name, bytes) =>
  total(
    shard([
      {
        name: "model.layers.0.self_attn." + name,
        dtype: "BF16",
        shape: [bytes / 2],
        bytes,
      },
    ]),
  );
assert.equal(projection("qkv_proj.weight", 40 * 128 * 2), 6 * 128 * 2);
assert.equal(projection("k_proj.bias", 512 * 2), 128 * 2);
assert.equal(projection("v_proj.weight_scale", 2), 2);
const vis = [
  {
    name: "visual.patch_embed.proj.weight",
    dtype: "BF16",
    shape: [16, 16],
    bytes: 512,
  },
];
assert.equal(total(shard(vis)), 512);
assert.equal(total(shard(vis, { visionMode: "off" })), 0);
const pp = {
  ...q,
  num_npus: 16,
  serving: { ...q.serving, pipeline_parallel_size: 2 },
  kv_cache_memory_gb: null,
  checkpoint_weight_gb_per_npu: null,
  pp_stage_weights_gb: [1, 85],
};
const pc = combo(pp);
assert.deepEqual(
  pc.pp_stages.map((s) => s.weight_per_npu_gb),
  [1, 85],
);
assert.equal(pc.runtime_meta.pp_pool_binding_stage, 1);
assert.ok(pc.pp_stages.every((s) => s.num_blocks === 0));
assert.equal(pc.runtime_meta.feasibility.feasible, false);
assert.throws(
  () => combo({ ...pp, pp_stage_weights_gb: [1] }),
  /pp_stage_weights_gb/,
);
assert.throws(
  () => combo({ ...q, num_npus: 3, serving: { ...q.serving, tp: 3 } }),
  /Q heads/,
);
const auto = run({
  ...q,
  kv_cache_memory_gb: 0.5,
  serving: { ...q.serving, max_model_len: -1 },
});
assert.ok(
  auto.max_model_len >= 5120 && auto.max_model_len < q.serving.max_model_len,
);
assert.ok(auto.combinations[0].runtime_meta.feasibility.startup_fit);
const a2 = bridge.mergeOverrides(
  { ...q, npu_hbm_override_gb: 96 },
  { device_type: "A2" },
  {},
);
assert.equal(run(a2).npu_hbm_gb, 64);
assert.throws(
  () => bridge.mergeOverrides(q, { quantization: "w4a8" }, {}),
  /权重/,
);
console.log({ models: ms.length, devices, variants });
