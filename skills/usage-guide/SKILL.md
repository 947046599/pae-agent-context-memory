---
name: "usage-guide"
description: "平台使用说明和案例。用户问怎么用、使用场景、使用说明、案例，或不知道该问什么时使用。按案例讲场景、页面上能看什么、好处，以及怎么和助手配合。不要编造测量数字。"
---

# 使用说明和案例

侧栏「使用说明和案例」里，Profiling、KV Cache、社区日报、调度仿真、Host 分析各是一节：先是使用说明，紧接着是案例。回答时按这一节讲怎么操作，再讲案例里的场景、页面上能看什么、好处，以及怎么和助手配合。数字必须来自对应 Skill 的 tool；当前组没挂上数据时，先告诉用户去工作台哪一步，不要编算子耗时、GiB、TTFT、线程时长，也不要编社区日报上的 PR / Issue 条数。说明页里调度和 Host 的例子来自测试数据，复述时仍以当前页的 tool 结果为准，不要把说明页上的 15.39s、968ms、18.2% 当成用户这次的测量。

## 案例

- Profiling：一次推理慢在哪一层。当前组已挂 Profiling 后打开 AI负载分析，看分层、模块耗时和算子表。好处是 CSV 留在浏览器，层、chunk、算子在同一视图。配合：先 `activate_skill("profiling-query")`，再按问题用 `get_hot_ops`、`get_module_breakdown`、`compare_chunks`。多卡对比、通信或各卡差异传 `card`，或用 `compare_cards` / `compare_card_chunks` / `get_comm`。可以问「Prefill 最耗时的算子是哪些」「这一层 Decode 比 Prefill 慢在哪里」「rank0 和 rank1 的通信差多少」「哪张卡慢、瓶颈在计算还是通信」。后一个问题激活后读 `references/triage.md`，快慢卡按模型 chunk 统计当慢次数和拖累。
- KV Cache：这套卡还能放多少 KV。打开显存计算，看可用 KV、KV 池、每 token 和并发；挂了 Profiling 或服务化日志时参数已预填。好处是改长度或并行度就能对比，不必先改服务。配合：`activate_skill("kv-calculator")` 后数字只来自 `estimate_memory`。可以问「按现在的卡数和 TP，每 rank 还能放多少 KV」「输入长度改成 8192，并发大概是多少」。
- 社区日报：开一个特性之前先看社区怎么写。侧栏打开社区日报，看模型支持、特性原理、Issue 分类和近期 PR / Issue。好处是读每天发布的快照，不改本组数据。最近 PR 用 `activate_skill("community-daily")` 后的 `search_community_prs`，编号和标题只引用该 tool。Issue 数量和支持标记以页面为准，不要编。用户要对照本次 Profiling 或显存时，再激活对应 Skill 取本地数字。分析性能且状态卡里已有 model 时，用该模型再查一次最近 PR，只作社区背景。

- 调度仿真：把 mnbt 从 4096 调到 8192。导入服务化日志、aisbench 分布图和实测后，看日志基准和指标卡上的仿真 / 观测对照。可以问「把 mnbt 从 4096 调到 8192，TTFT 和 TPOT 会怎么变，和 aisbench 观测差多少」。数字只来自 `simulate_scheduler`。只有调度数据时只讲方向。
- Host：python 被抢占了多久。打开 ftrace 后看线程列表和 pid 表。可以问「python 被抢占了多久、CPU 迁移有多少次」。时长只来自 `get_host_context`。说明页的 sample.ftrace 很短，且没有 vLLM 关键线程。

同一时间只有一组数据生效。不要跨组借数，也不要回答访问量和意见反馈。
