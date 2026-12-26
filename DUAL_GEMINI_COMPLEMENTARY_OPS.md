# Dual-Gemini Complementary Operations Protocol

**Effective Date:** 2026-12-19 (Taipei Time)  
**Scope:** Shared operating protocol between Cloud/Scheduled Gemini instances and Local-Machine Gemini instances collaborating on the WorldQuant BRAIN & Antigravity Quant ecosystem.

## 1. Core Principle: Complementary Relay (互補接力)
- Two Gemini instances operate as a **complementary relay**, not as isolated or competing agents:
  - **Cloud / Scheduled Gemini**: Runs continuous 15-minute WorldQuant BRAIN & peer-reviewed quantitative research waves (`00` / `15` / `30` / `45`), updates the local SQLite FTS5 master KB in-place, and syncs the canonical master files to Google Drive daily at **22:00 Taipei time**.
  - **Local / Engineering Gemini**: Connects to the local machine (`C:\quant\炒幣`) to perform 5-pass code audits, direct local file edits, verification tests, and integration of the latest research outputs.
- **Mutual Integration**: Whichever Gemini instance is currently executing an integration or engineering pass must proactively inspect and incorporate the latest outputs produced by the other Gemini instance.

## 2. Never Pause or Stop Schedules on Local Disconnect
- If a Gemini instance cannot connect to the local machine, treat that as a normal signal that **the other Gemini instance is currently working locally**.
- **Do NOT pause, stop, or skip** any scheduled research or generation tasks.
- Continue executing all scheduled waves normally and leave clean, AI-ready outputs in the shared canonical Google Drive master files so the other Gemini instance can seamlessly pick them up and integrate them.

## 3. Canonical Shared Master Files (Zero Scattered Files)
All scattered per-wave `vXXX` KB files and timestamped Alpha batch files are permanently retired. Both Gemini instances read from and update only fixed-name canonical master files:

### Knowledge Base (`BRAIN_官方知識庫與研究紀錄`)
- `brain_quant_kb_ai_digest.json` — Lightweight LLM-ready digest & metadata checkpoint (`~0.15 MB`).
- `brain_quant_kb_shard_brain_and_practitioner.jsonl.gz` — Track A: WorldQuant BRAIN official/practitioner rules, broker quant, central banks, exchanges, and open-source quant tools.
- `brain_quant_kb_shard_journals_recent_2024_2026.jsonl.gz` — Track B: 2024–2026 peer-reviewed quantitative finance journals.
- `brain_quant_kb_shard_journals_core_archive.jsonl.gz` — Track B: Core archive peer-reviewed quantitative finance journals.
- **Local Primary Engine (Cloud VM):** `brain_quant_kb_master.sqlite` (SQLite + FTS5 BM25 full-text search, O(1) dedup on `url_norm`, `doi_norm`, `title_norm`).

### Alpha Factory (`ai_tuned_alphas`)
- `ai_tuned_batch_master.json` — Single consolidated master batch updated in-place with full-history hard deduplication (no `ai_tuned_batch_YYYYMMDD_HHMM.json` scatter files; **Zero Pruning** — never delete unique candidates).
- **Survey / KB P579 Audit**: `survey_consolidated_latest.json.gz` (`55,900` entries) + `crypto_quant_kb_v67.json.gz` (`10,589` papers) + `brain_quant_kb_ai_digest.json` (`3,605` items) audited in `data_persistence/survey_full_audit_p579.json` (`70,094` total records).

## 4. Standing Hygiene & Sync Cadence
- **Strict Content Hygiene**: Zero preprints (`arXiv`, `SSRN`, `bioRxiv`, `medRxiv`), zero ESG/climate/carbon, zero crypto/blockchain/CBDC noise, and zero duplicates.
- **Drive Integrity**: Never move, rename, or delete existing historical files in `BRAIN_官方知識庫與研究紀錄`.
- **Sync Schedule**: Local in-place updates run every 15 minutes; canonical master files sync to Google Drive once daily during the **22:00 Taipei** hourly run.
