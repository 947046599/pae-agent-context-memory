---
name: "vllm-scheduler"
description: "本地 vllm-ascend 调度 what-if：改 max-num-batched-tokens / max-num-seqs 等，看 TTFT、TPOT、E2EL。问调度、排队、mnbt、mns 时使用。PD混部与 PD分离策略不同，先读对应 references。数字只能来自 simulate_scheduler，不要编造时延。"
---

# 调度仿真

与中间「调度仿真」页同一套引擎。当前数据组先选 **PD混部 / PD分离**，再挂 aisbench 请求分布图（必选）。混部挂一份服务化日志；分离分别挂 P / D 日志。无当前组时 tool 返回「请先新建并选择数据组」。缺分布图时 `simulate_scheduler` 返回 error。

## tool_call

1. `get_scheduler_context`：数据集、`pdMode`、`precision`、最近一次 metrics
2. 按 `pdMode` 读策略（不要混用）：
   - `colocated` → `read_skill_file` `references/pd_mixed.md`
   - `disagg` → `read_skill_file` `references/pd_disagg.md`
3. `simulate_scheduler`：覆盖 mnbt / mns / KV / 到达模式后取 TTFT / TPOT / E2EL
4. `precision.tier=hybrid`（本组已挂 Profiling）→ 状态卡不含明细；`activate_skill("profiling-query")` 后调 `get_overview`，用其中的 `phases` 看负载分析的 Prefill/Decode **chunk 耗时**（device，不是 TTFT/TPOT）。再按需查热算子。时延数字仍只引用 `simulate_scheduler` 的 `metrics`
5. 若返回 `error`：请用户去工作台挂分布图或改参数，不要编数字

并发口径见 `references/concurrency.md`。配置项见 `references/config.md`。

## 精度（必须写进回答）

状态卡或 `get_scheduler_context` 里的 `precision`：

- `none`：未挂分布图，不能仿真
- `scheduler`：只有调度三源。可讲排队、是否顶满 mns、改参**方向**；TTFT/TPOT 是调度模型，不是 NPU 逐步锚
- `hybrid`：另挂了 Profiling。`devicePhases` 解释 NPU Prefill/Decode 段耗时；`deviceTable=false` 时仍不要声称「精准逐步仿真」或「等于下一轮压测」。混部 Prefill 相位可能含同行 decode。

`pdMode=disagg` 时引擎仍按混部统一调度计算，建议必须按 `pd_disagg.md` 降级解释。
