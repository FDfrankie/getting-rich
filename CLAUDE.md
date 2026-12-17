MANDATORY FIRST READ: AGENTS.md | docs/QUANT_OPS_RUNBOOK.md

# CLAUDE.md — Thin Pointer (SSOT = AGENTS.md)

All operational rules, resource paths, Windows Task Scheduler single-instance restart procedures, and safety red lines are governed exclusively by [`AGENTS.md`](AGENTS.md) and [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md).

1. Read [`AGENTS.md`](AGENTS.md), [`PATCH_REGISTRY.json`](PATCH_REGISTRY.json), and [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md) first (use `C:\Users\mis\miniconda3\python.exe` on Windows; never open raw `.json.gz` files).
2. Query 100% of all 5 knowledge namespaces (`106,088` docs) in `< 50 ms` via:
   `C:\Users\mis\miniconda3\python.exe scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8`
