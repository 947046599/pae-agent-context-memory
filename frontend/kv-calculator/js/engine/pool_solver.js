/* pool_solver.js — 统一 BlockPool 并发、锯齿峰值、多 Chunk 挤占与单请求最长上下文求解器。
   100% 基于 vLLM / vllm-ascend 源码公式推导（零实测校准系数），覆盖全部 8 大架构家族：
   V4、V4.1、GLM-DSA / DS-V3.2 / Hy4、SWA+Full、LinearHybrid、MSA、MLA、Standard GQA。

   源码依据：
     - kv_cache_manager.py:508-524        Check ① 全序列准入闸门（受 sliding_window - 1 + inFlightCap 封顶）
     - kv_cache_manager.py:526-544        Check ② / Decode 槽位分配：
         num_tokens_need_slot      = (L - 1) + (1 + spec) + spec = L + 2 * spec（Sync/Async 相同）
         processed_computed_tokens = Async: max(0, L - 2 - spec) ；Sync: max(0, L - 1)
     - single_type_kv_cache_manager.py:211,243-246,712,1178-1181
         alloc   = ceil(need_slot / block_size)
         skipped = floor(max(0, processed - window + 1) / block_size)
         held    = max(0, alloc - skipped)
     - scheduler.py:663,808,1035          Chunked prefill 预算扣减（每运行 Decode 占 1 + spec + draft_slots）
     - block_pool.py:193                  null_block 占位：运行期 usable = max(0, N - 1)
     - kv_cache_utils.py:1094             启动日志 max_concurrency_vllm / kv_cache_size 用完整 N（不减 1） */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const { cdiv, roundN } = KVC.util;

  function gcd(a, b) {
    a = Math.abs(Math.trunc(a || 0));
    b = Math.abs(Math.trunc(b || 0));
    while (b) { const t = a % b; a = b; b = t; }
    return a || 1;
  }

  function lcm(a, b) {
    a = Math.abs(Math.trunc(a || 0));
    b = Math.abs(Math.trunc(b || 0));
    if (!a || !b) return Math.max(a, b, 1);
    return Math.trunc((a / gcd(a, b)) * b);
  }

  /** kv_cache_manager.py:526-529: num_tokens_need_slot = (ctx - 1) + (1 + spec) + spec = ctx + 2*spec。
   *  Sync 与 Async 仅在 num_in_flight_tokens（回收边界）有别，need_slot 公式完全一致。 */
  function needSlotTokens(ctx, specTokens) {
    const c = Math.max(0, Math.trunc(ctx || 0));
    const s = Math.max(0, Math.trunc(specTokens || 0));
    return c > 0 ? (c + 2 * s) : 0;
  }

  /** kv_cache_manager.py:540-544: 回收边界 = (ctx - 1) - num_in_flight_tokens。
   *  Async: in_flight = 1 + spec → ctx - 2 - spec；Sync: in_flight = 0 → ctx - 1。 */
  function processedTokens(ctx, specTokens, asyncOn) {
    const c = Math.max(0, Math.trunc(ctx || 0));
    const s = Math.max(0, Math.trunc(specTokens || 0));
    if (c <= 0) return 0;
    return asyncOn ? Math.max(0, c - 2 - s) : Math.max(0, c - 1);
  }

  /** 单组 SWA（含 V4 压缩状态组）在逻辑上下文长度 ctx 时的精确持有块数。 */
  function swaGroupHeld(ctx, blockSize, window, specTokens, asyncOn) {
    const bs = Math.max(1, Math.trunc(blockSize || 1));
    const win = Math.max(1, Math.trunc(window || 1));
    const needSlot = needSlotTokens(ctx, specTokens);
    const alloc = needSlot > 0 ? cdiv(needSlot, bs) : 0;
    const processed = processedTokens(ctx, specTokens, asyncOn);
    const skippedTokens = Math.max(0, processed - win + 1);
    const skipped = Math.floor(skippedTokens / bs);
    const held = Math.max(0, alloc - skipped);
    return {
      need_slot_tokens: needSlot,
      alloc_blocks: alloc,
      processed_computed_tokens: processed,
      skipped_tokens: skippedTokens,
      skipped_blocks: skipped,
      held: held,
    };
  }

  /** Check ① SWA 组准入块数（kv_cache_manager.py:508-524 / sliding_window_manager.py:113-124）。 */
  function swaAdmissionBlocks(promptTokens, blockSize, window, inFlightCap, maxModelLen) {
    const bs = Math.max(1, Math.trunc(blockSize || 1));
    const prompt = Math.max(0, Math.trunc(promptTokens || 0));
    if (prompt <= 0) return 0;
    const baseCap = Math.max(Math.trunc(window || 0) - 1, 0) + Math.max(0, Math.trunc(inFlightCap || 0));
    const capLen = maxModelLen > 0 ? Math.min(baseCap, Math.trunc(maxModelLen)) : baseCap;
    const cap = cdiv(capLen, bs) + 1;
    return Math.min(cdiv(prompt, bs), cap);
  }

  /** 构造各架构的标准 GroupSpec 数组。 */
  function buildV4Groups(sd) {
    if (!sd || !sd.mla_block) return [];
    return [
      { id: "g0_mla_c4", kind: "full", blockSize: sd.mla_block * 4, count: 1 },
      { id: "g1_mla_c128", kind: "full", blockSize: sd.mla_block * 128, count: 1 },
      { id: "g2_swa", kind: "swa", blockSize: sd.swa_block, window: sd.window, count: 2 },
      { id: "g4_c4_state", kind: "swa", blockSize: sd.c4_block, window: sd.c4_window, count: 1 },
      { id: "g5_c128_state", kind: "swa", blockSize: sd.c128_block, window: sd.c128_window, count: 1 },
    ];
  }

  function buildV41Groups(blockSize, window, swaGroups, hasStateGroup) {
    const bs = Math.max(1, Math.trunc(blockSize || 128));
    const out = [
      { id: "g0_full", kind: "full", blockSize: bs, count: 1 },
    ];
    if (hasStateGroup) {
      out.push({ id: "g1_state", kind: "circular_state", blocks: 1, count: 1 });
    }
    if (swaGroups > 0) {
      out.push({ id: "g_swa", kind: "swa", blockSize: bs, window: Math.max(1, Math.trunc(window || 128)), count: Math.trunc(swaGroups) });
    }
    return out;
  }

  function buildLinearOrSwaGroups(blockSize, numFullGroups, numSwGroups, swWin, overheadRt) {
    const bs = Math.max(1, Math.trunc(blockSize || 16));
    const out = [];
    const nFull = Math.max(0, Math.trunc(numFullGroups || 0));
    const nSw = Math.max(0, Math.trunc(numSwGroups || 0));
    if (nFull > 0) {
      out.push({ id: "full", kind: "full", blockSize: bs, count: nFull });
    }
    if (nSw > 0 && swWin > 0) {
      out.push({ id: "swa", kind: "swa", blockSize: bs, window: Math.trunc(swWin), count: nSw });
    }
    if (overheadRt > 0) {
      out.push({ id: "overhead", kind: "fixed_overhead", blocks: Math.trunc(overheadRt), count: 1 });
    }
    return out;
  }

  /** 计算给定逻辑上下文长度 ctx 下全部组的私有持有块数与共享前缀块数。 */
  function evalGroupsHeldAt(groups, ctx, specTokens, asyncOn, sharedPrefixLen) {
    const c = Math.max(0, Math.trunc(ctx || 0));
    const shLen = Math.max(0, Math.trunc(sharedPrefixLen || 0));
    const needSlot = needSlotTokens(c, specTokens);
    let total = 0;
    let shared = 0;
    for (const g of groups) {
      const cnt = Math.max(1, Math.trunc(g.count || 1));
      if (g.kind === "full") {
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const sh = shLen > 0 ? Math.floor(shLen / bs) : 0;
        const alloc = needSlot > 0 ? cdiv(needSlot, bs) : 0;
        shared += cnt * sh;
        total += cnt * Math.max(0, alloc - sh);
      } else if (g.kind === "swa") {
        const h = c > 0 ? swaGroupHeld(c, g.blockSize, g.window, specTokens, asyncOn).held : 0;
        total += cnt * h;
      } else if (g.kind === "circular_state" || g.kind === "fixed_overhead") {
        total += cnt * Math.max(0, Math.trunc(g.blocks || 0));
      }
    }
    return { total: total, shared: shared };
  }

  /** 精确求解解码生命周期 [L_start, L_end] 的起始持有、终态持有与周期锯齿最大峰值（O(lcm) 精确解，无近似）。 */
  function evalDecodeLifetimeStats(groups, inputLen, outputLen, specTokens, asyncOn, sharedPrefixLen) {
    const il = Math.max(0, Math.trunc(inputLen || 0));
    const ol = Math.max(0, Math.trunc(outputLen || 0));
    const startLen = Math.max(1, il);
    const endLen = Math.max(1, il + ol);
    const startRes = evalGroupsHeldAt(groups, startLen, specTokens, asyncOn, sharedPrefixLen);
    const endRes = evalGroupsHeldAt(groups, endLen, specTokens, asyncOn, sharedPrefixLen);

    let hasSwa = false;
    let period = 1;
    let maxWin = 0;
    for (const g of groups) {
      if (g.kind === "swa") {
        hasSwa = true;
        period = lcm(period, Math.max(1, Math.trunc(g.blockSize || 1)));
        maxWin = Math.max(maxWin, Math.trunc(g.window || 0));
      }
    }

    if (!hasSwa || ol <= 0) {
      return {
        start_len: startLen,
        end_len: endLen,
        start_held: startRes.total,
        end_held: endRes.total,
        peak_held: Math.max(startRes.total, endRes.total),
        peak_context_len: endRes.total >= startRes.total ? endLen : startLen,
        sawtooth_delta: Math.max(0, startRes.total - endRes.total),
        shared: endRes.shared,
      };
    }

    // SWA 持有量在进入稳态滑窗后以 period = lcm(swa_block_sizes) 为周期，且 Full 组关于 L 单调不减；
    // 因此最大值必出现在最后 1 个完整周期 [endLen - period + 1, endLen] 或滑窗尚未满时的初始区段。
    let peak = endRes.total;
    let peakLen = endLen;
    const scanRange = (lo, hi) => {
      for (let L = lo; L <= hi; L++) {
        const h = evalGroupsHeldAt(groups, L, specTokens, asyncOn, sharedPrefixLen).total;
        if (h > peak) {
          peak = h;
          peakLen = L;
        }
      }
    };
    const span = endLen - startLen;
    if (span <= 2048) {
      scanRange(startLen, endLen);
    } else {
      const tailLo = Math.max(startLen, endLen - Math.max(period, 128) + 1);
      scanRange(tailLo, endLen);
      const warmupHi = Math.min(tailLo - 1, maxWin + 2 * Math.max(0, Math.trunc(specTokens || 0)) + period + 4);
      if (warmupHi >= startLen) {
        scanRange(startLen, warmupHi);
      }
    }

    return {
      start_len: startLen,
      end_len: endLen,
      start_held: startRes.total,
      end_held: endRes.total,
      peak_held: peak,
      peak_context_len: peakLen,
      sawtooth_delta: Math.max(0, peak - endRes.total),
      shared: endRes.shared,
    };
  }

  /** 模拟 scheduler.py:663,808,1035 的 Check ①、Check ②、多 Chunk Prefill 峰值与 Async Decode-1 瞬时峰值。 */
  function evalAdmissionAndChunkPeak(groups, promptTokens, sharedPrefixLen, opts) {
    const o = opts || {};
    const prompt = Math.max(0, Math.trunc(promptTokens || 0));
    const mml = Math.max(0, Math.trunc(o.maxModelLen || 0));
    const fullPrompt = mml > 0 ? Math.min(prompt, mml) : prompt;
    const shLen = Math.max(0, Math.trunc(sharedPrefixLen || 0));
    const inFlightCap = Math.max(0, Math.trunc(o.inFlightCap || 0));
    const mnbts = Math.max(0, Math.trunc(o.mnbts || 0));
    const draftSlots = Math.max(0, Math.trunc(o.draftSlots || 0));
    const spec = Math.max(0, Math.trunc(o.spec || 0));
    const asyncOn = o.asyncOn === undefined ? true : Boolean(o.asyncOn);
    const runningDecodes = Math.max(0, Math.trunc(o.runningDecodes || 0));
    const admOverheadDelta = Math.max(0, Math.trunc(o.admOverheadDelta || 0));

    if (fullPrompt <= 0) {
      return {
        check1: 0, check2: 0, multi_chunk_peak: 0, decode1_peak: 0,
        required: 0, shared: 0, chunks: 0,
      };
    }

    // 共享前缀块仅扣减 Full 组
    let shared = 0;
    let minCachedTokens = shLen;
    let hasFullGroup = false;
    for (const g of groups) {
      if (g.kind === "full") {
        hasFullGroup = true;
        const cnt = Math.max(1, Math.trunc(g.count || 1));
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const sh = shLen > 0 ? Math.floor(shLen / bs) : 0;
        shared += cnt * sh;
        minCachedTokens = Math.min(minCachedTokens, sh * bs);
      }
    }
    const cachedTokens = hasFullGroup ? minCachedTokens : 0;

    // Check ①: full_sequence_must_fit (kv_cache_manager.py:508-524)
    let check1 = admOverheadDelta;
    for (const g of groups) {
      const cnt = Math.max(1, Math.trunc(g.count || 1));
      if (g.kind === "full") {
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const sh = shLen > 0 ? Math.floor(shLen / bs) : 0;
        check1 += cnt * Math.max(0, cdiv(fullPrompt, bs) - sh);
      } else if (g.kind === "swa") {
        check1 += cnt * swaAdmissionBlocks(fullPrompt, g.blockSize, g.window, inFlightCap, mml);
      } else if (g.kind === "circular_state" || g.kind === "fixed_overhead") {
        check1 += cnt * Math.max(0, Math.trunc(g.blocks || 0));
      }
    }

    // Check ②: 首 Chunk 分配 (mnbts - draftSlots) + spec
    const privPrompt = Math.max(1, fullPrompt - cachedTokens);
    const idleBudget = mnbts > 0 ? Math.max(1, mnbts - draftSlots) : privPrompt;
    const chunk1Main = Math.min(privPrompt, idleBudget);
    const chunk1Need = mml > 0 ? Math.min(mml, chunk1Main + spec) : (chunk1Main + spec);
    let check2 = admOverheadDelta;
    for (const g of groups) {
      const cnt = Math.max(1, Math.trunc(g.count || 1));
      if (g.kind === "full" || g.kind === "swa") {
        check2 += cnt * cdiv(chunk1Need, Math.max(1, Math.trunc(g.blockSize || 1)));
      } else if (g.kind === "circular_state" || g.kind === "fixed_overhead") {
        check2 += cnt * Math.max(0, Math.trunc(g.blocks || 0));
      }
    }

    // 多 Chunk 逐步推进（scheduler.py:808: 每运行 Decode 占用 1 + spec + draftSlots）
    const decodeSlotCost = 1 + spec + draftSlots;
    const stepBudget = mnbts > 0
      ? Math.max(1, mnbts - draftSlots - runningDecodes * decodeSlotCost)
      : privPrompt;
    let computed = cachedTokens;
    let prevStep = 0;
    let multiChunkPeak = 0;
    let chunks = 0;
    let lastChunkLen = 0;
    const maxIters = 1024;
    while (computed < fullPrompt && chunks < maxIters) {
      chunks++;
      const rem = fullPrompt - computed;
      const step = Math.min(rem, stepBudget);
      const isLast = (computed + step >= fullPrompt);
      const needRaw = computed + step + (isLast ? spec : 0);
      const need = mml > 0 ? Math.min(mml, needRaw) : needRaw;
      const proc = asyncOn ? Math.max(0, computed - prevStep) : computed;

      let stepBlocks = admOverheadDelta;
      for (const g of groups) {
        const cnt = Math.max(1, Math.trunc(g.count || 1));
        if (g.kind === "full") {
          const bs = Math.max(1, Math.trunc(g.blockSize || 1));
          const sh = shLen > 0 ? Math.floor(shLen / bs) : 0;
          stepBlocks += cnt * Math.max(0, cdiv(need, bs) - sh);
        } else if (g.kind === "swa") {
          const bs = Math.max(1, Math.trunc(g.blockSize || 1));
          const win = Math.max(1, Math.trunc(g.window || 1));
          const alloc = cdiv(need, bs);
          const skipped = Math.floor(Math.max(0, proc - win + 1) / bs);
          stepBlocks += cnt * Math.max(0, alloc - skipped);
        } else if (g.kind === "circular_state" || g.kind === "fixed_overhead") {
          stepBlocks += cnt * Math.max(0, Math.trunc(g.blocks || 0));
        }
      }
      if (stepBlocks > multiChunkPeak) multiChunkPeak = stepBlocks;
      computed += step;
      prevStep = step;
      lastChunkLen = step;
    }

    // Async Decode-1 瞬时峰值（最后一个 prefill chunk 仍在飞，尚未释放其窗口块）
    const d1Need = mml > 0 ? Math.min(mml, fullPrompt + 2 * spec) : (fullPrompt + 2 * spec);
    const d1Proc = asyncOn ? Math.max(0, fullPrompt - lastChunkLen) : Math.max(0, fullPrompt - 1);
    let decode1Peak = 0;
    for (const g of groups) {
      const cnt = Math.max(1, Math.trunc(g.count || 1));
      if (g.kind === "full") {
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const sh = shLen > 0 ? Math.floor(shLen / bs) : 0;
        decode1Peak += cnt * Math.max(0, cdiv(d1Need, bs) - sh);
      } else if (g.kind === "swa") {
        const bs = Math.max(1, Math.trunc(g.blockSize || 1));
        const win = Math.max(1, Math.trunc(g.window || 1));
        const alloc = cdiv(d1Need, bs);
        const skipped = Math.floor(Math.max(0, d1Proc - win + 1) / bs);
        decode1Peak += cnt * Math.max(0, alloc - skipped);
      } else if (g.kind === "circular_state" || g.kind === "fixed_overhead") {
        decode1Peak += cnt * Math.max(0, Math.trunc(g.blocks || 0));
      }
    }

    return {
      check1: check1,
      check2: check2,
      multi_chunk_peak: multiChunkPeak,
      decode1_peak: decode1Peak,
      required: Math.max(check1, check2, multiChunkPeak),
      shared: shared,
      chunks: chunks,
    };
  }

  /** 按给定准入块数与三档持有块数（锯齿峰 / 终态 / 起始）求解并发三元组（per-rank，扣除 null_block 后）。 */
  function solveConcurrencyTiers(usableBlocks, admReq, shared, lifetimeStats, mnsPerRank) {
    const U = Math.max(0, Math.trunc(usableBlocks || 0));
    const R = Math.max(0, Math.trunc(admReq || 0));
    const S = Math.max(0, Math.trunc(shared || 0));
    const mns = Math.max(0, Math.trunc(mnsPerRank || 0));
    const hPeak = Math.max(0, Math.trunc(lifetimeStats.peak_held || 0));
    const hEnd = Math.max(0, Math.trunc(lifetimeStats.end_held || 0));
    const hStart = Math.max(0, Math.trunc(lifetimeStats.start_held || 0));

    function calcRaw(h, lifetimeCapH) {
      if (h <= 0) {
        return (U >= R + S) ? mns : 0;
      }
      if (U < R + S || U < h + S) return 0;
      const byAdm = 1 + (U - R - S) / h;
      const capH = Math.max(h, lifetimeCapH || h);
      const byLife = (U - S) / capH;
      return Math.max(0, Math.min(byAdm, byLife));
    }

    const rawSafe = calcRaw(hPeak, hPeak);
    const rawSteady = calcRaw(hEnd, hEnd);
    // Wave-1 准入波峰：准入阶段已入场请求占 hStart，但全生命周期仍不能超过锯齿峰 ⌊(U-S)/hPeak⌋
    const rawWave1 = calcRaw(hStart, hPeak);

    const capMns = (raw) => Math.max(0, mns > 0 ? Math.min(mns, Math.floor(raw)) : Math.floor(raw));
    return {
      raw_sawtooth_safe: roundN(rawSafe, 4),
      eff_sawtooth_safe: capMns(rawSafe),
      raw_steady_end: roundN(rawSteady, 4),
      eff_steady_end: capMns(rawSteady),
      raw_admission_wave1: roundN(rawWave1, 4),
      eff_admission_wave1: capMns(rawWave1),
      peak_held: hPeak,
      end_held: hEnd,
      start_held: hStart,
      peak_context_len: lifetimeStats.peak_context_len || 0,
      sawtooth_delta: lifetimeStats.sawtooth_delta || 0,
    };
  }

  /** 二分精确求解单请求「可容纳最长 token」：满足 Check ① 准入块 ≤ usableBlocks 且 held(L) ≤ usableBlocks，
   *  且不超过 max_model_len（解决 V4 / V4.1 / SWA+Full / LinearHybrid 用 num_blocks×block_size 严重失真问题）。 */
  function solveMaxSingleSeqLen(groups, usableBlocks, opts) {
    const U = Math.max(0, Math.trunc(usableBlocks || 0));
    const o = opts || {};
    const mml = Math.max(0, Math.trunc(o.maxModelLen || 0));
    const spec = Math.max(0, Math.trunc(o.spec || 0));
    const asyncOn = o.asyncOn === undefined ? true : Boolean(o.asyncOn);
    const inFlightCap = Math.max(0, Math.trunc(o.inFlightCap || 0));
    const admOverheadDelta = Math.max(0, Math.trunc(o.admOverheadDelta || 0));

    if (!groups || !groups.length || U <= 0) {
      return { max_tokens: 0, check1_blocks: 0, held_blocks: 0, capped_by_max_model_len: false };
    }

    let maxBs = 1;
    for (const g of groups) {
      if (g.blockSize && g.blockSize > maxBs) maxBs = Math.trunc(g.blockSize);
    }
    const upperBound = mml > 0 ? mml : Math.min(16777216, U * maxBs);

    function fits(L) {
      if (L <= 0) return true;
      let check1 = admOverheadDelta;
      for (const g of groups) {
        const cnt = Math.max(1, Math.trunc(g.count || 1));
        if (g.kind === "full") {
          check1 += cnt * cdiv(L, Math.max(1, Math.trunc(g.blockSize || 1)));
        } else if (g.kind === "swa") {
          check1 += cnt * swaAdmissionBlocks(L, g.blockSize, g.window, inFlightCap, mml);
        } else if (g.kind === "circular_state" || g.kind === "fixed_overhead") {
          check1 += cnt * Math.max(0, Math.trunc(g.blocks || 0));
        }
      }
      if (check1 > U) return false;
      const held = evalGroupsHeldAt(groups, L, spec, asyncOn, 0).total;
      return held <= U;
    }

    if (!fits(1)) {
      return { max_tokens: 0, check1_blocks: U + 1, held_blocks: U + 1, capped_by_max_model_len: false };
    }
    let lo = 1;
    let hi = upperBound;
    if (fits(hi)) {
      lo = hi;
    } else {
      while (lo < hi) {
        const mid = Math.floor((lo + hi + 1) / 2);
        if (fits(mid)) lo = mid;
        else hi = mid - 1;
      }
    }

    let check1AtLo = admOverheadDelta;
    for (const g of groups) {
      const cnt = Math.max(1, Math.trunc(g.count || 1));
      if (g.kind === "full") check1AtLo += cnt * cdiv(lo, Math.max(1, Math.trunc(g.blockSize || 1)));
      else if (g.kind === "swa") check1AtLo += cnt * swaAdmissionBlocks(lo, g.blockSize, g.window, inFlightCap, mml);
      else if (g.kind === "circular_state" || g.kind === "fixed_overhead") check1AtLo += cnt * Math.max(0, Math.trunc(g.blocks || 0));
    }
    const heldAtLo = evalGroupsHeldAt(groups, lo, spec, asyncOn, 0).total;

    return {
      max_tokens: lo,
      check1_blocks: check1AtLo,
      held_blocks: heldAtLo,
      capped_by_max_model_len: Boolean(mml > 0 && lo >= mml),
    };
  }

  KVC.poolSolver = {
    gcd, lcm,
    needSlotTokens, processedTokens, swaGroupHeld, swaAdmissionBlocks,
    buildV4Groups, buildV41Groups, buildLinearOrSwaGroups,
    evalGroupsHeldAt, evalDecodeLifetimeStats, evalAdmissionAndChunkPeak,
    solveConcurrencyTiers, solveMaxSingleSeqLen,
  };
})(globalThis);
