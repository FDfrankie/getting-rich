MANDATORY FIRST READ: AGENTS.md | docs/AI_DELTA.md | docs/QUANT_OPS_RUNBOOK.md

# GEMINI.md — Thin Pointer (SSOT = AGENTS.md)

All architecture contracts, AI resource paths, Windows Task Scheduler single-instance rules, safety red lines, and 5-namespace search workflows are governed exclusively by [`AGENTS.md`](AGENTS.md), [`docs/AI_DELTA.md`](docs/AI_DELTA.md), and [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md):

1. [`AGENTS.md`](AGENTS.md) — Master Control Contract, Runtime Architecture Table & AI Resource Map (`C:\Users\mis\miniconda3\python.exe`).
2. [`docs/AI_DELTA.md`](docs/AI_DELTA.md) — Ultra-compact rolling log of the last 10 updates (<400 tokens; run `scripts/quant_ops_cli.py delta` after any fix).
3. [`docs/QUANT_OPS_RUNBOOK.md`](docs/QUANT_OPS_RUNBOOK.md) — Yield Playbook, Submission Tracks, Patch Protocol, Crypto Execution Rules & Hot Index (`C:\Users\mis\miniconda3\python.exe scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8`).
4. [`PROJECT_MANIFEST.json`](PROJECT_MANIFEST.json) & [`PATCH_REGISTRY.json`](PATCH_REGISTRY.json) — Machine-generated runtime truth.
