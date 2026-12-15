MANDATORY FIRST READ: docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md

# CLAUDE.md — Thin Pointer (SSOT = AGENTS.md)

All operational rules, resource paths, Windows Task Scheduler single-instance restart procedures, and safety red lines are governed exclusively by [`AGENTS.md`](AGENTS.md).

1. Read [`AGENTS.md`](AGENTS.md), [`PATCH_REGISTRY.json`](PATCH_REGISTRY.json), [`docs/AI_QUANT_HOT_INDEX.md`](docs/AI_QUANT_HOT_INDEX.md), and [`docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md`](docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md) first (never open raw `.json.gz` files).
2. Query 100% of all 5 knowledge namespaces in `< 50 ms` via:
   `python scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8`
