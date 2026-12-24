# 查询用法

当前快照状态卡只给数据范围（数据组、模型、层/chunk/卡数、defaultCard 和版本），不含具体耗时与明细；具体数据按需用工具取，工具结果会留在会话历史里，后续可直接复用：

- 数据集概览、阶段耗时、完整卡列表 → `get_overview`（含 `phases`）；需要单张卡的 label/pp/tp/ep 也可 `list_cards`。
- 当前范围热算子 → `get_hot_ops`；整体 / 全文件传 `scope=file`。这些数字属于 `defaultCard`，除非显式传 `card`。
- 模块耗时 / chunk 明细 → `get_module_breakdown`（指定 chunk 传 `chunkK`）；chunk 对比 → `compare_chunks`；要另一张卡时都传 `card`。
- 按名 / shape 搜索 → `search_ops`（整体同样 `scope=file`）。
- 状态卡里的 `chunks=0` 等只能当范围提示，不能当作性能结论；需要判断时调用 `get_overview` 或对应工具。
- Prefill / Decode **段耗时**来自 `get_overview` 的 `phases`（NPU chunk，不是请求 TTFT/TPOT）。混部 Prefill 标签可能含 decode。未传 `card` 时这是默认卡的段耗时。
- 多卡对比用 `compare_cards`（含 `pp`、`totalUs`、`commUs`）。问快慢卡用 `compare_card_chunks`（`slowN` / `dragUs` / `appeared` / `cause` / 各段 `kind`），不要只用整段合计。`kind=hostGap` 是该段 Host/PyTorch 空隙更大。通信分析用 `get_comm`，每张关心的卡传一次 `card`。问慢卡或瓶颈时先读 `references/triage.md`。同一位置的同名算子用 `align_op`。单卡每次调用用 `get_op_instances`。Host 接口（api_statistic.csv）用 `get_host_apis` / `search_host_apis` / `compare_host_apis`：这是整段合计，轮转时 launch 接近不能否定 HostBound。整段 `commUs` 高不要写成通信瓶颈。线程抢占、D 状态、迁移只来自 `get_host_context`，不按卡拆开。
- 引用数字时带上范围（哪张卡 / 哪个 chunk / 层）。
