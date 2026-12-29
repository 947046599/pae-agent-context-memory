#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

PYTHON="${ROOT}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then PYTHON=python3; fi

node test/query/core.js
node test/query/group.js
node test/query/servicelog_map.js
node test/agent/archive_budget.js
node test/agent/card_arg.js
node test/agent/agent_session.js
node test/agent/session_sdk_integration.js
node test/agent/storage_guard.js
node test/agent/skill_state.js
node test/agent/skill_catalog.js
node test/agent/session_store.js
node test/agent/conversation_store.js
node test/agent/conversation_repository.js
node test/agent/conversation_idb.js
node test/agent/conversation_summary.js
node test/agent/summary_digest.js
node test/agent/summary_pipeline.js
node test/agent/context_budget.js
node test/agent/context_usage.js
node test/agent/tool_result_guard.js
node test/agent/tool_result_view.js
node test/agent/snapshot_view.js
node test/agent/system_prompt.js
node test/agent/page_context.js
node test/agent/context_guard.js
node test/agent/chat_message_budget.js
node test/agent/fetch_view.js
node test/workload-analysis/test.js
node test/workload-analysis/fixture_rank.js
node test/kv-calculator/capacity.cjs
node test/kv-calculator/runtime_boundaries.cjs
node test/kv-calculator/pipeline.cjs
node test/kv-calculator/glm5_next.cjs
node test/kv-calculator/golden.mjs
node test/kv-calculator/unit.mjs
node test/kv-calculator/v4_formula.mjs
node test/kv-calculator/checkpoint.mjs
node test/kv-calculator/ep_sync_sim.mjs
node test/kv-calculator/regression.mjs
node test/kv-calculator/catalog_audit.mjs
node test/kv-calculator/formula_verify.mjs
node test/kv-calculator/pa_memory_api.mjs
node test/vllm-scheduler/parser.js
node test/vllm-scheduler/engine.js
PYTHONPATH="$ROOT" "$PYTHON" test/host-analysis/test_analyzer.py
PYTHONPATH="$ROOT" "$PYTHON" test/host-analysis/test_table_io.py
PYTHONPATH="$ROOT" "$PYTHON" test/verify_api.py
PYTHONPATH="$ROOT" "$PYTHON" test/community_prs.py
PYTHONPATH="$ROOT" "$PYTHON" test/verify_frontend.py
PYTHONPATH="$ROOT" "$PYTHON" test/verify_static_cache.py
PYTHONPATH="$ROOT" "$PYTHON" test/verify_web_fetch_url.py
