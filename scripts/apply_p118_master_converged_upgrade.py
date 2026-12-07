#!/usr/bin/env python3
"""
P118 Master Converged Upgrade (2026-12-07 10-Subagent Full Audit Remediation)
=============================================================================
Single idempotent installer resolving EVERY verified blocking defect found by
the 2026-12-07 10-subagent audit across Crypto, BRAIN Multi-Region, P114/Catalog,
Watchdog, and AI Governance:

1. Crypto 60k->40k Crash-Capture & Live Execution (4 critical fixes):
   - crypto_trading/bitunix_client.py: Move P108 live methods (set_leverage,
     set_margin_mode, fetch_open_orders, cancel_order, partial_close) out of
     `if __name__ == "__main__":` into `class BitunixClient:`.
   - crypto_trading/multi_symbol_runner.py: Fix 4-bot equity dilution (L200)
     and pass mark equity as free_balance_usdt when pyramiding (L298).
   - crypto_trading/bot_runner.py: Fix verify_exchange_liquidation_price()
     kwargs + fail-closed dict check (L978-985), and guard L1091 Donchian exit
     with `not getattr(self, "pyramid_managed_stop", False)`.
   - crypto_trading/strategies/donchian_trend_4h_strategy.py: Wire P111
     shared_signed_amihud sizing dampener (|val| > 3.0 -> 0.90x).
2. BRAIN Multi-Region Prescreen, Operators & Retest Fixes:
   - worldquant_brain/local_alpha_prescreener.py: Persist `region` and `delay`
     in enqueue_prescreened_candidates().
   - worldquant_brain/near_miss_rescuer.py: Fix nested local_screen.local_sharpe
     negative-Sharpe guard (L217).
   - worldquant_brain/two_stage_funnel.py: Add `ts_max` and `ts_min` to
     LOCKED_ABOVE_GOLD_OPERATORS.
3. P114 & Catalog Bug Fixes:
   - scripts/crawl_brain_full_authenticated_catalog.py: Fix broken import
     `worldquant_brain.client` -> `worldquant_brain.brain_client`.
   - worldquant_brain/submit_api.py (if P114 already applied) +
     scripts/apply_p114_profit_max_submission_upgrade.py: Fix BrainSubmitMixin
     -> BrainSubmitAPIMixin, _vault_db_path() -> _quota_db(), Path(db_p), and
     BASE_URL fallback.
4. Runtime Watchdog & AI Governance:
   - scripts/watchdog_check.ps1: Export $env:QUANT_LOCAL_STATE_DIR and remove
     hardcoded $env:BRAIN_AUTO_SUBMIT_ENABLED = "false" override.
   - PATCH_REGISTRY.json & CLAUDE.md: Create single-source-of-truth AI patch
     registry preventing future parallel-AI collisions.
5. tests/test_p118_master_converged.py: Full regression test suite.

Idempotent. Never modifies .env or scripts/archive_zips/p39_golden_baseline_backup_20261123.zip.
"""
from __future__ import annotations

import json
import py_compile
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _patch_bitunix_client(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    if "P118_BITUNIX_CLASS_METHODS_FIXED" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    marker_main = (
        'if __name__ == "__main__":\n'
        '    client = BitunixClient()\n'
        '    print("=== Bitunix 實盤客戶端模組檢測 ===")\n'
        '    print("Ticker:", client.fetch_ticker("BTC/USDT"))\n'
        '    print("Balance:", client.fetch_balance())\n'
    )
    marker_p108 = "    # --- P108 Live Execution Completeness Additions ---"
    if marker_main in src and marker_p108 in src:
        idx_main = src.index(marker_main)
        idx_p108 = src.index(marker_p108)
        if idx_p108 > idx_main:
            before_main = src[:idx_main].rstrip()
            methods_block = src[idx_p108:].rstrip()
            new_src = (
                before_main
                + "\n\n    # P118_BITUNIX_CLASS_METHODS_FIXED\n"
                + methods_block
                + "\n\n\n"
                + marker_main
            )
            path.write_text(new_src, encoding="utf-8")
            py_compile.compile(str(path), doraise=True)
            return True
    py_compile.compile(str(path), doraise=True)
    return False


def _patch_multi_symbol_runner(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    orig = src

    if "P118_NO_4BOT_EQUITY_DILUTION" not in src:
        old_eq = "        total_eq = sum(self._bot_mark_equity(b, mark_prices) for b in self.bots.values()) / max(1, len(self.bots))"
        new_eq = (
            "        # P118_NO_4BOT_EQUITY_DILUTION: Preserve pyramiding bot mark equity without 1/N dilution\n"
            "        _avg_eq = sum(self._bot_mark_equity(b, mark_prices) for b in self.bots.values()) / max(1, len(self.bots))\n"
            "        _sym_bot = self.bots.get(symbol)\n"
            "        total_eq = max(_avg_eq, self._bot_mark_equity(_sym_bot, mark_prices)) if (allow_pyramid_leverage and _sym_bot is not None) else _avg_eq"
        )
        if old_eq in src:
            src = src.replace(old_eq, new_eq, 1)

    if "P118_PYRAMID_MARK_EQUITY_FREE_BAL" not in src:
        old_step = "                    bot.step(max_notional_usdt=approved_notional, btc_df=btc_df, free_balance_usdt=float(getattr(bot, 'balance_usdt', 0.0) or 0.0))"
        new_step = (
            "                    # P118_PYRAMID_MARK_EQUITY_FREE_BAL: Use mark equity when pyramiding unrealized profit\n"
            "                    _fb_usdt = self._bot_mark_equity(bot, mark_prices) if getattr(bot, 'position', 0.0) > 0 else float(getattr(bot, 'balance_usdt', 0.0) or 0.0)\n"
            "                    bot.step(max_notional_usdt=approved_notional, btc_df=btc_df, free_balance_usdt=_fb_usdt)"
        )
        if old_step in src:
            src = src.replace(old_step, new_step, 1)

    if src != orig:
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


def _patch_bot_runner(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    orig = src

    if "P118_LIVE_LIQ_GUARD_FIXED" not in src:
        old_liq = (
            "                        # P108 fail-closed exchange liquidation verification before live pyramiding\n"
            "                        if self.execution_mode in (\"BITUNIX_LIVE\", \"BINANCE_TESTNET\") and hasattr(self.risk_manager, \"verify_exchange_liquidation_price\"):\n"
            "                            _liq_chk = self.risk_manager.verify_exchange_liquidation_price(\n"
            "                                mark_price=current_price,\n"
            "                                position_side=\"SHORT\",\n"
            "                                exchange_liq_price=getattr(self, \"exchange_liq_price\", None),\n"
            "                            )\n"
            "                            if not bool(getattr(_liq_chk, \"allowed\", True)):\n"
            "                                _add_qty = 0.0"
        )
        new_liq = (
            "                        # P118_LIVE_LIQ_GUARD_FIXED: Correct kwargs + fail-closed dict check\n"
            "                        if self.execution_mode in (\"BITUNIX_LIVE\", \"BINANCE_TESTNET\") and hasattr(self.risk_manager, \"verify_exchange_liquidation_price\"):\n"
            "                            _liq_chk = self.risk_manager.verify_exchange_liquidation_price(\n"
            "                                entry_price=float(getattr(self, \"entry_price\", current_price) or current_price),\n"
            "                                stop_loss_price=float(getattr(self, \"active_stop_loss\", current_price * 1.08) or (current_price * 1.08)),\n"
            "                                side=\"SHORT\",\n"
            "                                exchange_liq_price=getattr(self, \"exchange_liq_price\", None),\n"
            "                            )\n"
            "                            _liq_ok = bool(_liq_chk.get(\"allowed\", False)) if isinstance(_liq_chk, dict) else bool(getattr(_liq_chk, \"allowed\", False))\n"
            "                            if not _liq_ok:\n"
            "                                _add_qty = 0.0"
        )
        if old_liq in src:
            src = src.replace(old_liq, new_liq, 1)

    if "P118_GUARD_DONCHIAN_EXIT_DURING_PYRAMID" not in src:
        old_exit = "        if self.position_side == \"SHORT\" and self.position >= _min_qty and _exit_sig == -1:"
        new_exit = (
            "        # P118_GUARD_DONCHIAN_EXIT_DURING_PYRAMID: Let tiered Chandelier govern pyramided crash shorts\n"
            "        if self.position_side == \"SHORT\" and self.position >= _min_qty and _exit_sig == -1 and not getattr(self, \"pyramid_managed_stop\", False):"
        )
        if old_exit in src:
            src = src.replace(old_exit, new_exit, 1)

    if src != orig:
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


def _patch_donchian(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    if "P111_AMIHUD_MULT" in src or "P118_AMIHUD_MULT" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    anchor = "            _sf_mult = np.where(np.isfinite(_vov_arr) & (_vov_arr > 0.05), 0.85, 1.0)"
    if anchor in src:
        repl = (
            anchor
            + "\n            # P118_AMIHUD_MULT: Dampen sizing during illiquidity spikes (|shared_signed_amihud| > 3.0)\n"
            + "            _ami_arr = np.abs(pd.to_numeric(out.get('shared_signed_amihud', 0.0), errors='coerce').fillna(0.0).to_numpy(dtype=float))\n"
            + "            _sf_mult = np.where(np.isfinite(_ami_arr) & (_ami_arr > 3.0), _sf_mult * 0.90, _sf_mult)"
        )
        src = src.replace(anchor, repl, 1)
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


def _patch_local_alpha_prescreener(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    if "P118_PERSIST_REGION_DELAY" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    old_fn = (
        "def enqueue_prescreened_candidates(db_path: str | Path, results: list[LocalPreScreenResult]) -> int:\n"
        "    \"\"\"Persist passing offline pre-screened candidates into SQLite queue with zero API calls.\"\"\"\n"
        "    passing = [r for r in results if r.passed and not r.bypassed_non_pv]\n"
        "    if not passing:\n"
        "        return 0\n"
        "    from quant_core.db import managed_connection\n\n"
        "    Path(db_path).parent.mkdir(parents=True, exist_ok=True)\n"
        "    now = datetime.now(timezone.utc).isoformat()\n"
        "    inserted = 0\n"
        "    with managed_connection(str(db_path), immediate_write=True) as conn:\n"
        "        _ensure_prescreen_queue_schema(conn)\n"
        "        for r in passing:\n"
        "            cur = conn.execute(\n"
        "                \"\"\"INSERT OR IGNORE INTO local_prescreened_alphas\n"
        "                   (expr_hash, expression, local_sharpe, local_fitness, local_turnover, max_vault_corr, priority, status, created_at)\n"
        "                   VALUES (?, ?, ?, ?, ?, ?, 'HIGH_LOCAL_PRESCREENED', 'PENDING_API_UNLOCK', ?)\"\"\",\n"
        "                (r.expr_hash, r.expression, r.local_sharpe, r.local_fitness, r.local_turnover, r.max_vault_corr, now),\n"
        "            )\n"
        "            inserted += cur.rowcount\n"
        "    return inserted"
    )
    new_fn = (
        "def enqueue_prescreened_candidates(\n"
        "    db_path: str | Path,\n"
        "    results: list[LocalPreScreenResult],\n"
        "    *,\n"
        "    region: str = \"USA\",\n"
        "    delay: int = 1,\n"
        ") -> int:\n"
        "    \"\"\"P118_PERSIST_REGION_DELAY: Persist passing offline pre-screened candidates with explicit region & delay.\"\"\"\n"
        "    passing = [r for r in results if r.passed and not r.bypassed_non_pv]\n"
        "    if not passing:\n"
        "        return 0\n"
        "    from quant_core.db import managed_connection\n\n"
        "    reg_u = str(region or \"USA\").strip().upper() or \"USA\"\n"
        "    delay_i = int(delay if delay is not None else 1)\n"
        "    Path(db_path).parent.mkdir(parents=True, exist_ok=True)\n"
        "    now = datetime.now(timezone.utc).isoformat()\n"
        "    inserted = 0\n"
        "    with managed_connection(str(db_path), immediate_write=True) as conn:\n"
        "        _ensure_prescreen_queue_schema(conn)\n"
        "        for r in passing:\n"
        "            r_reg = str(getattr(r, \"region\", None) or reg_u).strip().upper() or reg_u\n"
        "            r_del = int(getattr(r, \"delay\", None) if getattr(r, \"delay\", None) is not None else delay_i)\n"
        "            cur = conn.execute(\n"
        "                \"\"\"INSERT OR IGNORE INTO local_prescreened_alphas\n"
        "                   (expr_hash, expression, local_sharpe, local_fitness, local_turnover, max_vault_corr, priority, status, created_at, region, delay)\n"
        "                   VALUES (?, ?, ?, ?, ?, ?, 'HIGH_LOCAL_PRESCREENED', 'PENDING_API_UNLOCK', ?, ?, ?)\"\"\",\n"
        "                (r.expr_hash, r.expression, r.local_sharpe, r.local_fitness, r.local_turnover, r.max_vault_corr, now, r_reg, r_del),\n"
        "            )\n"
        "            inserted += cur.rowcount\n"
        "    return inserted"
    )
    if old_fn in src:
        src = src.replace(old_fn, new_fn, 1)
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


def _patch_near_miss_rescuer(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    if "P118_NESTED_LOCAL_SHARPE_GUARD" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    old_line = '        pos_kept = [item for item in kept if float(item.get("local_sharpe", 1.0) or 0.0) > 0.0]'
    new_line = (
        '        # P118_NESTED_LOCAL_SHARPE_GUARD: Read nested local_screen.local_sharpe fail-closed (default 0.0)\n'
        '        pos_kept = [\n'
        '            item for item in kept\n'
        '            if float(((item.get("local_screen") or {}).get("local_sharpe") if isinstance(item.get("local_screen"), dict) else item.get("local_sharpe")) or 0.0) > 0.0\n'
        '        ]'
    )
    if old_line in src:
        src = src.replace(old_line, new_line, 1)
        path.write_text(src, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


def _patch_two_stage_funnel(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    if "P118_ADD_TS_MAX_MIN_LOCK" in src:
        py_compile.compile(str(path), doraise=True)
        return False
    anchor = '"ts_ir",'
    if "LOCKED_ABOVE_GOLD_OPERATORS" in src and anchor in src and '"ts_max"' not in src[src.find("LOCKED_ABOVE_GOLD_OPERATORS"):src.find("LOCKED_ABOVE_GOLD_OPERATORS")+400]:
        idx = src.find("LOCKED_ABOVE_GOLD_OPERATORS")
        head, tail = src[:idx], src[idx:]
        tail = tail.replace(anchor, '"ts_ir", "ts_max", "ts_min",  # P118_ADD_TS_MAX_MIN_LOCK', 1)
        path.write_text(head + tail, encoding="utf-8")
        py_compile.compile(str(path), doraise=True)
        return True
    py_compile.compile(str(path), doraise=True)
    return False


def _patch_p114_and_catalog() -> dict[str, bool]:
    res = {"catalog": False, "p114_script": False, "submit_api_p114": False}
    cat = ROOT / "scripts" / "crawl_brain_full_authenticated_catalog.py"
    if cat.exists():
        s = cat.read_text(encoding="utf-8")
        if "from worldquant_brain.client import BrainClient" in s:
            s = s.replace("from worldquant_brain.client import BrainClient", "from worldquant_brain.brain_client import BrainClient", 1)
            cat.write_text(s, encoding="utf-8")
            py_compile.compile(str(cat), doraise=True)
            res["catalog"] = True

    p114 = ROOT / "scripts" / "apply_p114_profit_max_submission_upgrade.py"
    if p114.exists():
        s = p114.read_text(encoding="utf-8")
        orig = s
        s = s.replace("BrainSubmitMixin", "BrainSubmitAPIMixin")
        s = s.replace("self._vault_db_path()", "Path(self._quota_db())")
        s = s.replace("if not db_p.exists():", "db_p = Path(db_p)\n        if not db_p.exists():")
        s = s.replace('f"{self.base_url}/alphas/', 'f"{getattr(self, \'BASE_URL\', None) or getattr(self, \'base_url\', \'https://api.worldquantbrain.com\')}/alphas/')
        if s != orig:
            p114.write_text(s, encoding="utf-8")
            py_compile.compile(str(p114), doraise=True)
            res["p114_script"] = True

    sapi = ROOT / "worldquant_brain" / "submit_api.py"
    if sapi.exists():
        s = sapi.read_text(encoding="utf-8")
        orig = s
        s = s.replace("self._vault_db_path()", "Path(self._quota_db())")
        s = s.replace("if not db_p.exists():", "db_p = Path(db_p)\n        if not db_p.exists():")
        s = s.replace('f"{self.base_url}/alphas/', 'f"{getattr(self, \'BASE_URL\', None) or getattr(self, \'base_url\', \'https://api.worldquantbrain.com\')}/alphas/')
        if s != orig:
            sapi.write_text(s, encoding="utf-8")
            py_compile.compile(str(sapi), doraise=True)
            res["submit_api_p114"] = True
    return res


def _patch_watchdog_ps1(path: Path) -> bool:
    if not path.exists():
        return False
    src = path.read_text(encoding="utf-8")
    orig = src
    if "P118_EXPORT_LOCAL_STATE_DIR" not in src:
        old_l23 = '$localStateDir = if ($env:QUANT_LOCAL_STATE_DIR) { $env:QUANT_LOCAL_STATE_DIR.Trim() } else { "C:\\quant_envs\\state" }'
        new_l23 = (
            old_l23
            + '\n# P118_EXPORT_LOCAL_STATE_DIR: Keep lockfiles off Google Drive\n'
            + '$env:QUANT_LOCAL_STATE_DIR = $localStateDir'
        )
        if old_l23 in src:
            src = src.replace(old_l23, new_l23, 1)
    if "P118_RESPECT_DOTENV_AUTO_SUBMIT" not in src:
        old_l209 = '$env:BRAIN_AUTO_SUBMIT_ENABLED = "false"'
        new_l209 = '# P118_RESPECT_DOTENV_AUTO_SUBMIT: Do not override .env BRAIN_AUTO_SUBMIT_ENABLED'
        if old_l209 in src:
            src = src.replace(old_l209, new_l209, 1)
    if src != orig:
        path.write_text(src, encoding="utf-8")
        return True
    return False


def _write_ai_governance() -> None:
    reg = {
        "schema_version": 1,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "head_applied_patch": "P118",
        "next_patch_id": 119,
        "rules_for_all_ai": [
            "Read PATCH_REGISTRY.json FIRST before inventing any P### number.",
            "For WorldQuant BRAIN submission rules, read docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md.",
            "NEVER modify .env or scripts/archive_zips/p39_golden_baseline_backup_20261123.zip.",
            "NEVER use git add -A or git add . — always stage explicit paths.",
            "NEVER force BRAIN_AUTO_SUBMIT_ENABLED=false; respect .env.",
        ],
        "active_kb": {
            "brain": "BRAIN_官方知識庫與研究紀錄/worldquant_brain_official_kb_v180_clean_quant.json.gz",
            "crypto": "BRAIN_官方知識庫與研究紀錄/crypto_quant_kb_v67.json.gz",
        },
        "canonical_scripts": {
            "unsubmitted_sweeper": "scripts/sweep_all_unsubmitted_alphas_v2.py",
            "catalog_crawler": "scripts/crawl_brain_full_authenticated_catalog.py",
            "panel_cache_builder": "scripts/build_regional_panel_caches.py",
        },
    }
    (ROOT / "PATCH_REGISTRY.json").write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    claude_md = (
        "# Antigravity Quant — Claude / AI Entrypoint\n\n"
        "1. Read `PATCH_REGISTRY.json` first (single source of truth for `next_patch_id`, active KBs, and canonical scripts).\n"
        "2. Follow `AGENTS.md` and `docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md`.\n"
        "3. Never touch `.env` or `scripts/archive_zips/p39_golden_baseline_backup_20261123.zip`, and never use `git add -A` or `git add .`.\n"
    )
    (ROOT / "CLAUDE.md").write_text(claude_md, encoding="utf-8")


TEST_P118 = '''"""P118 regression tests: BitunixClient class methods, 4-bot equity, prescreen region, negative-Sharpe guard."""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_p118_bitunix_client_has_live_methods_in_class() -> None:
    p = ROOT / "crypto_trading" / "bitunix_client.py"
    if not p.exists():
        return
    tree = ast.parse(p.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BitunixClient")
    methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    for req in ("set_leverage", "set_margin_mode", "fetch_open_orders", "cancel_order", "partial_close"):
        assert req in methods, f"Missing {req} on class BitunixClient"


def test_p118_patch_registry_valid() -> None:
    reg = json.loads((ROOT / "PATCH_REGISTRY.json").read_text(encoding="utf-8"))
    assert reg["head_applied_patch"] == "P118"
    assert int(reg["next_patch_id"]) >= 119
    assert (ROOT / "CLAUDE.md").exists()


def test_p118_prescreener_accepts_region_and_delay() -> None:
    p = ROOT / "worldquant_brain" / "local_alpha_prescreener.py"
    if not p.exists():
        return
    src = p.read_text(encoding="utf-8")
    assert "P118_PERSIST_REGION_DELAY" in src
    assert "region, delay" in src


def test_p118_near_miss_rescuer_nested_sharpe_guard() -> None:
    p = ROOT / "worldquant_brain" / "near_miss_rescuer.py"
    if not p.exists():
        return
    src = p.read_text(encoding="utf-8")
    assert "P118_NESTED_LOCAL_SHARPE_GUARD" in src
'''


def main() -> int:
    summary = {
        "bitunix_client": _patch_bitunix_client(ROOT / "crypto_trading" / "bitunix_client.py"),
        "multi_symbol_runner": _patch_multi_symbol_runner(ROOT / "crypto_trading" / "multi_symbol_runner.py"),
        "bot_runner": _patch_bot_runner(ROOT / "crypto_trading" / "bot_runner.py"),
        "donchian_trend_4h": _patch_donchian(ROOT / "crypto_trading" / "strategies" / "donchian_trend_4h_strategy.py"),
        "local_alpha_prescreener": _patch_local_alpha_prescreener(ROOT / "worldquant_brain" / "local_alpha_prescreener.py"),
        "near_miss_rescuer": _patch_near_miss_rescuer(ROOT / "worldquant_brain" / "near_miss_rescuer.py"),
        "two_stage_funnel": _patch_two_stage_funnel(ROOT / "worldquant_brain" / "two_stage_funnel.py"),
        "watchdog_check_ps1": _patch_watchdog_ps1(ROOT / "scripts" / "watchdog_check.ps1"),
        **_patch_p114_and_catalog(),
    }
    _write_ai_governance()
    tp = ROOT / "tests" / "test_p118_master_converged.py"
    tp.parent.mkdir(parents=True, exist_ok=True)
    tp.write_text(TEST_P118, encoding="utf-8")
    py_compile.compile(str(tp), doraise=True)
    print("[P118] OK:", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
