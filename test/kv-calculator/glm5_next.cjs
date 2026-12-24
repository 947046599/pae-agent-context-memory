// Offline GLM-5.3-Flash checks. Expected byte counts are calculated independently.
const assert = require("node:assert/strict");
const { K, C, get, input, run, combo, assertBoundary, bridge } = require("./capacity_helpers.cjs");
const model = get("GLM-5.3-Flash");
const variants = C.variantOptions(model);
const keys = variants.map(C.variantKey);
const w8 = "Eco-Tech/GLM-5.3-Flash-w8a8";
assert.deepEqual(keys, [w8 + "-mxfp8", w8, "ZhipuAI/GLM-5.3-Flash", "ZhipuAI/GLM-5.3-Flash-BF16"]);
// Sum of data_offsets from 79, 85, 62 and 120 safetensors headers respectively.
// W8A8 total_size in the index is short by 32 MiB.
assert.deepEqual(variants.map(v => v.weightBytes), [338074909560, 331637823356, 328326771576, 642646653816]);
// TP8 / EP8 per-rank resident bytes from the complete headers, without and with MTP.
// Preserve a small offline fixture instead of committing model indexes or tensor headers.
const weights = [
  [41837115192, 42883839416], [40735209272, 42106054072],
  [40644672568, 41662591160], [79093905208, 81040635320],
];
const matrix = { fits: 0, theoretical: 0, rejected: 0 };
for (const [index, v] of variants.entries()) {
  const cfg = C.activeModelConfig(model, { currentVariant: v });
  const t = cfg.text_config;
  assert.equal(cfg.vision_config.depth, 24);
  assert.equal(t.layer_types.length, 45);
  assert.equal(t.layer_types.filter(x => x === "linear_attention").length, 34);
  assert.equal(t.layer_types.filter(x => x === "deepseek_sparse_attention").length, 11);
  assert.deepEqual([t.qk_rope_head_dim, t.num_nextn_predict_layers, t.index_kpool], [0, 1, 4]);
  for (const device of ["A2", "A3", "950DT", "950PR"]) {
    const expected = device === "A3" && v === variants[1] ? "int8"
      : device === "950DT" && v === variants[0] ? "fp8" : "auto";
    assert.equal(C.defaultKvDtype(device, v), expected);
    for (const async_scheduling of [true, false]) for (const spec of [0, 3]) {
      const x = input(model, 8, v);
      Object.assign(x, {
        device_type: device, num_npus: device === "A3" ? 4 : 8, input_len: 5120,
        checkpoint_weight_gb_per_npu: weights[index][Number(spec > 0)] / 2 ** 30,
        weight_repo: C.variantKey(v),
      });
      Object.assign(x.serving, { async_scheduling, num_speculative_tokens: spec });
      if (v.quant === "fp8" && device.startsWith("A")) {
        assert.throws(() => run(x), /不支持/);
        matrix.rejected++;
        continue;
      }
      const c = combo(x);
      assert.equal(c.runtime_meta.kv_cache_dtype, expected);
      assert.equal(c.glm5_next_layout.mla_layers, spec ? 12 : 11);
      assertBoundary(c, v.repo + device + spec);
      if (c.runtime_meta.feasibility.feasible) matrix.fits++;
      else matrix.theoretical++;
    }
  }
}
assert.deepEqual(matrix, { fits: 40, theoretical: 16, rejected: 8 });
const sample = (tp = 8, spec = 0, dtype = "auto") => {
  const i = input(model, tp);
  i.input_len = 4096;
  i.kv_cache_memory_gb = 20;
  i.kv_cache_dtype = dtype;
  i.serving.num_speculative_tokens = spec;
  if (dtype === "int8") {
    i.device_type = "A3";
    i.num_npus = tp / 2;
  }
  return i;
};
for (const [tp, s, dt, state, size, bytes, n] of [
  [8, 0, "bf16", 542720, 640, 8314880, 2582],
  [8, 0, "fp8", 542720, 1152, 8110080, 2647],
  [8, 3, "fp8", 561152, 1152, 8183808, 2624],
  [16, 5, "int8", 286720, 640, 4546560, 4723],
]) {
  const i = sample(tp, s, dt);
  const result = run(i), c = result.combinations[0], l = c.glm5_next_layout;
  assert.deepEqual([l.kda_state_bytes, c.block_size, c.bytes_per_block, c.num_blocks], [state, size, bytes, n]);
  assert.deepEqual(l.kda_groups, [12, 11, 11]);
  assert.deepEqual([result.kv_group_size, result.num_linear_groups, result.qk_rope_head_dim], [12, 3, 0]);
  assert.equal(c.runtime_meta.feasibility.required_blocks, Math.ceil(1048576 / size) + 2 + 3 * (2 + s));
  assert.equal(l.mla_layers, s ? 12 : 11);
  assert.equal(l.mtp_layers, Number(s > 0));
  assert.equal(c.runtime_meta.rank_page_bytes_per_token, bytes / size);
  assert.equal(c.runtime_meta.allocated_bytes, n * bytes);
  assert.deepEqual(c.pd_concurrency.prefill.resident_detail, {
    full_blocks: Math.ceil(4095 / size), swa_blocks: 0, state_blocks: 1, overhead_blocks: 3 * (1 + s),
  });
  const slim = bridge.slim(result, i);
  const point = c.pd_concurrency.length_sweep.find(pt => pt.is_current);
  assert.deepEqual([slim.pool.block_size, slim.pool.num_blocks, slim.concurrency.prefill.total,
    slim.concurrency.decode.total], [size, n, point.prefill_total, point.decode_total]);
  assertBoundary(c, dt + s);
  for (const len of [size - 1, size, size + 1, size * 3 + 1]) {
    i.input_len = len;
    i.serving.max_num_batched_tokens = 512;
    i.output_len = 17;
    const r = combo(i);
    // Enumerate the distinct physical block IDs for each step including speculative lookahead.
    let peak = 0;
    for (let ctx = len; ctx <= len + 17 - Number(s === 0); ctx++) {
      const ids = new Set(["tail"]);
      for (let g = 0; g < 3; g++) for (let j = 0; j <= s; j++) ids.add("kda" + g + "/" + j);
      if (ctx > len && Math.ceil(ctx / size) > Math.ceil(Math.max(len, ctx - 2 - s) / size)) {
        for (let g = 0; g < 3; g++) ids.add("previous" + g);
      }
      for (let t = 0; t < ctx + 2 * s; t++) ids.add(Math.floor(t / size));
      peak = Math.max(peak, ids.size);
    }
    assert.equal(r.pd_concurrency.decode.peak_held_blocks, peak);
    assertBoundary(r, dt + s + "/" + len);
  }
  for (const count of [0, 1, 2, 20, 80]) {
    const tiny = combo({ ...i, kv_cache_memory_gb: (count || 0.5) * bytes / 2 ** 30 });
    assertBoundary(tiny, dt + "/tiny/" + count);
  }
}
const x = sample();
for (const tokens of [3, 4, 5]) {
  const r = K.kvIndex.compute(x.model_config, { tokens, tp: 8, sequences: 1, kvBytesPerElem: 2 });
  assert.equal(r.indexBytes, 11 * (4096 + (tokens < 4 ? 0 : 256)));
  assert.equal(r.kvBytes, 11 * tokens * 1024 + 34 * 542720);
}
for (const v of variants) {
  for (const s of [0, 5]) {
    for (const indexer of ["auto", "int8", "fp8"]) {
      const i = { ...sample(8, s, "fp8"), weight_repo: C.variantKey(v),
        model_config: C.activeModelConfig(model, { currentVariant: v }), indexer_kv_dtype: indexer };
      const c = combo(i), page = indexer === "auto" ? 73728 : 46080;
      const stride = 12 * 1152 * 528 + (s ? 12 : 11) * page;
      assert.equal(c.glm5_next_layout.small_page_bytes, page);
      assert.equal(c.bytes_per_block, stride);
      assert.equal(c.num_blocks, Math.floor(20 * 2 ** 30 / stride));
    }
  }
}
assert.throws(() => combo({ ...sample(), indexer_kv_dtype: "mxfp4" }), /KPool/);
const hot = combo({ ...x, input_len: 1280, output_len: 0, defaults: { prefix_cache_hit_rates: [0, 1] } });
assert.equal(hot.effective_concurrency.sweep.at(-1).peak_held_blocks, 4);
assert.equal(combo({ ...x, enable_prefix_caching: false }).overhead_blocks, 4);
assert.throws(() => combo(sample(8, 8)), /0~7/);
assert.throws(() => combo({ ...x, kv_cache_dtype: "int8" }), /int8/);
assert.throws(() => combo({ ...x, device_type: "A3", kv_cache_dtype: "fp8" }), /fp8/);
const bad = structuredClone(x);
delete bad.model_config.text_config.index_kpool;
assert.throws(() => combo(bad), /KPool/);
const pp = sample(8, 3);
pp.num_npus = 16;
pp.serving.pipeline_parallel_size = 2;
pp.serving.pp_layer_partition = [3, 42];
pp.pp_stage_weights_gb = [5, 20];
const stages = combo(pp).pp_stages;
assert.equal(stages[0].glm5_next_layout.mla_layers, 0);
assert.equal(stages[0].glm5_next_layout.overhead_runtime, 13);
assert.ok(stages[0].vision_activation_bytes > 0);
assert.equal(stages[1].vision_activation_bytes, 0);
assert.equal(stages[1].glm5_next_layout.mtp_layers, 1);
for (const st of stages) {
  assert.equal(st.num_blocks, Math.min(...stages.map(s => s.local_num_blocks)));
  assert.equal(st.allocated_bytes, st.num_blocks * st.glm5_next_layout.bytes_per_block);
}
const dp = combo({ ...x, num_npus: 16 });
for (const phase of ["prefill", "decode"]) {
  assert.equal(dp.pd_concurrency[phase].total_concurrency, 2 * combo(x).pd_concurrency[phase].total_concurrency);
}
const bounded = sample(8, 3, "fp8");
bounded.input_len = 1150;
bounded.output_len = 2;
bounded.serving.max_model_len = 1152;
assert.equal(combo(bounded).pd_concurrency.decode.peak_held_blocks, 14);
bounded.output_len++;
assert.throws(() => combo(bounded), /max_model_len/);
for (const dtype of ["bf16", "fp8"]) {
  const y = sample(8, 0, dtype);
  y.serving.block_size = 2048;
  assert.equal(combo(y).block_size, dtype === "bf16" ? 2048 : 1152);
}
const q = { ...x, weight_repo: w8 };
assert.equal(bridge.mergeOverrides(q, { device_type: "A3" }).kv_cache_dtype, "int8");
assert.equal(bridge.mergeOverrides({ ...q, manual_kv_dtype: true }, { device_type: "A3" }).kv_cache_dtype, "auto");
assert.throws(() => bridge.mergeOverrides(q, { weight_repo: keys[0] }), /apply/);
console.log("GLM-5.3-Flash layouts, boundaries, PP and query checks passed");
