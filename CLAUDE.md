MANDATORY FIRST READ: AGENTS.md | docs/AI_DELTA.md | docs/QUANT_OPS_RUNBOOK.md

# CLAUDE.md — Thin Pointer (SSOT = AGENTS.md)

All operational rules, resource paths, Windows Task Scheduler single-instance restart procedures, and safety red lines are governed exclusively by [`AGENTS.md`](AGENTS.md), [`docs/AI_DELTA.md`](docs/AI_DELTA.md), and [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md).

1. Read [`AGENTS.md`](AGENTS.md) and [`docs/AI_DELTA.md`](docs/AI_DELTA.md) first (~90 lines total) before scanning git logs or full docs (use `C:\Users\mis\miniconda3\python.exe` on Windows; never open raw `.json.gz` files).
2. Query 100% of all 5 knowledge namespaces (`70,094` audited KB/Survey records) in `< 50 ms` via:
   `C:\Users\mis\miniconda3\python.exe scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8`
3. After completing any code/KB update, record a 1-line rolling summary with `scripts/quant_ops_cli.py delta`.
