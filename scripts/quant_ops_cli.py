#!/usr/bin/env python3
"""Antigravity Quant Unified Project Operations CLI (manifest, verify, package, inspect-sims, survey-sync)."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import zipfile
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from quant_core.io_utils import atomic_write_bytes

MANIFEST_PATH = BASE_DIR / "PROJECT_MANIFEST.json"
CORE_PACKAGES = [
    "worldquant_brain",
    "crypto_trading",
    "portfolio",
    "quant_core",
    "taiwan_stock",
    "us_stock",
    "model_governance",
    "data_persistence",
    "web_ui",
    "observability",
    "notifications",
    "scripts",
]

FORBIDDEN_EXTENSIONS: set[str] = {
    ".db",
    ".sqlite",
    ".sqlite3",
    ".joblib",
    ".pt",
    ".key",
    ".pem",
}

FORBIDDEN_NAMES: set[str] = {
    ".env",
    "cloud_state_snapshot.json",
    "id_rsa",
    "id_ed25519",
}

FORBIDDEN_DIR_NAMES: set[str] = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".hypothesis",
    "backups",
    "venv",
    ".venv",
}

SUSPICIOUS_PATTERNS: list[re.Pattern] = [
    re.compile(r"""(?i)(secret_key|api_secret|password|private_key)\s*=\s*['\"][A-Za-z0-9+/=_-]{16,}['\"]"""),
    re.compile(r"""-----BEGIN (?:EC|RSA|DSA|OPENSSH)?\s*PRIVATE KEY-----"""),
]


def _resolve_regions() -> tuple[list[str], list[str]]:
    default_unlocked = ["USA", "JPN", "AMR", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN"]
    default_locked = ["HKG", "KOR", "TWN"]
    try:
        from worldquant_brain.consultant_rules import GRAND_MASTER_LOCKED_REGIONS
        locked = sorted(str(r) for r in GRAND_MASTER_LOCKED_REGIONS) or default_locked
    except Exception:
        locked = default_locked
    try:
        from worldquant_brain.consultant_rules import GOLD_UNLOCKED_REGIONS_10
        unlocked = [str(r) for r in GOLD_UNLOCKED_REGIONS_10] or default_unlocked
    except Exception:
        unlocked = default_unlocked
    return unlocked, locked


def _count_py_files(pkg_dir: Path) -> int:
    if not pkg_dir.exists():
        return 0
    return sum(1 for p in pkg_dir.rglob("*.py") if "__pycache__" not in p.parts)


def build_manifest(base_dir: Path = BASE_DIR) -> dict[str, Any]:
    unlocked, locked = _resolve_regions()
    pkg_counts = {pkg: _count_py_files(base_dir / pkg) for pkg in CORE_PACKAGES}
    return {
        "schema_version": 2,
        "project": "antigravity-quant",
        "brain_tier": "CONSULTANT_GOLD",
        "unlocked_regions": unlocked,
        "campaign_unlocked_regions": locked,
        "live_unlocked_regions": sorted(set(unlocked) | set(locked)),
        "locked_regions": [],
        "runtime_switches": {
            "brain_max_concurrent_sims": 8,
            "brain_multi_sim_batch_size": 10,
            "brain_max_daily_signins": 4,
            "brain_min_signin_gap_sec": 900,
            "brain_auto_submit_default": "respect_env",
            "crypto_settlement_currency": "USDT",
            "crypto_pyramider_enabled": True,
        },
        "package_py_counts": pkg_counts,
    }


def render_manifest_bytes(base_dir: Path = BASE_DIR) -> bytes:
    return (json.dumps(build_manifest(base_dir), indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def run_manifest(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or strictly verify PROJECT_MANIFEST.json v2")
    parser.add_argument("--check", action="store_true", help="Strict byte-for-byte LF & BOM-free verification")
    args = parser.parse_args(argv)
    expected_bytes = render_manifest_bytes(BASE_DIR)

    if args.check:
        if not MANIFEST_PATH.exists():
            print("PROJECT_MANIFEST.json missing", file=sys.stderr)
            return 1
        actual_bytes = MANIFEST_PATH.read_bytes()
        if actual_bytes.startswith(b"\xef\xbb\xbf"):
            print("PROJECT_MANIFEST.json contains UTF-8 BOM", file=sys.stderr)
            return 1
        if b"\r" in actual_bytes:
            print("PROJECT_MANIFEST.json contains CR/CRLF; LF-only is required", file=sys.stderr)
            return 1
        if actual_bytes != expected_bytes:
            print("PROJECT_MANIFEST.json is out of date; run: python -B scripts/quant_ops_cli.py manifest", file=sys.stderr)
            return 1
        print("PROJECT_MANIFEST.json OK (strict LF, BOM-free, byte-exact)")
        return 0

    atomic_write_bytes(MANIFEST_PATH, expected_bytes)
    print(f"Wrote {MANIFEST_PATH} ({len(expected_bytes)} bytes, LF)")
    return 0


def verify_readiness(root: Path | None = None) -> dict[str, object]:
    base = root or BASE_DIR
    checks: dict[str, bool] = {}
    errors: list[str] = []

    required = [
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        "PATCH_REGISTRY.json",
        "PROJECT_MANIFEST.json",
        "docs/AI_DELTA.md",
        "docs/SURVEY_DIGEST.md",
        "docs/QUANT_OPS_RUNBOOK.md",
        "data_persistence/kb_catalog_summary.json",
        "data_persistence/kb_runtime_seeds.json",
        "data_persistence/crypto_kb_runtime_rules.json",
        "scripts/kb_pipeline.py",
        "scripts/line_ops_cli.py",
        "scripts/quant_ops_cli.py",
    ]
    for rel in required:
        ok = (base / rel).exists()
        checks[rel] = ok
        if not ok:
            errors.append(f"MISSING:{rel}")

    for jrel in (
        "PATCH_REGISTRY.json",
        "PROJECT_MANIFEST.json",
        "data_persistence/kb_catalog_summary.json",
        "data_persistence/kb_runtime_seeds.json",
        "data_persistence/crypto_kb_runtime_rules.json",
    ):
        p = base / jrel
        if p.exists():
            raw = p.read_bytes()
            if raw.startswith(b"\xef\xbb\xbf"):
                errors.append(f"BOM_DETECTED:{jrel}")
            try:
                json.loads(raw.decode("utf-8"))
            except Exception as exc:
                errors.append(f"INVALID_JSON:{jrel}:{exc}")

    scripts_dir = base / "scripts"
    if scripts_dir.exists():
        stray = sorted(p.name for p in scripts_dir.glob("apply_p*.py"))
        if stray:
            errors.append(f"STRAY_APPLIERS_IN_SCRIPTS:{','.join(stray)}")

    reg_path = base / "PATCH_REGISTRY.json"
    delta_path = base / "docs/AI_DELTA.md"
    if reg_path.exists() and delta_path.exists():
        try:
            reg_obj = json.loads(reg_path.read_text(encoding="utf-8"))
            if not isinstance(reg_obj, dict):
                errors.append("INVALID_JSON_OBJECT:PATCH_REGISTRY.json")
            else:
                reg_head = str(reg_obj.get("head_applied_patch") or "").strip()
                delta_txt = delta_path.read_text(encoding="utf-8", errors="ignore")
                m_head = re.search(r"\bhead=(P\d+)\b", delta_txt)
                if reg_head and m_head and m_head.group(1) != reg_head:
                    errors.append(f"SSOT_HEAD_MISMATCH:PATCH_REGISTRY={reg_head}:AI_DELTA={m_head.group(1)}")
        except Exception as exc:
            errors.append(f"SSOT_HEAD_CHECK_ERR:{exc}")

    status = "READY" if not errors else "BLOCKED"
    return {"status": status, "checks_passed": sum(checks.values()), "checks_total": len(checks), "errors": errors}


def run_verify(_argv: list[str] | None = None) -> int:
    res = verify_readiness()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["status"] == "READY" else 1


def sha256_of_file(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def check_forbidden_rules(path: Path) -> None:
    for part in path.parts:
        if part in FORBIDDEN_DIR_NAMES:
            raise ValueError(f"Packaging rejected: forbidden directory component '{part}' in {path}")
    name = path.name
    if name in FORBIDDEN_NAMES:
        raise ValueError(f"Packaging rejected: forbidden file '{name}' in {path}")
    if any(name.endswith(ext) for ext in FORBIDDEN_EXTENSIONS):
        raise ValueError(f"Packaging rejected: forbidden file extension for '{name}' in {path}")


def scan_for_secrets(file_path: Path) -> None:
    try:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        raise ValueError(f"Packaging rejected: unreadable file during secret scan {file_path}: {exc}") from exc
    for pattern in SUSPICIOUS_PATTERNS:
        match = pattern.search(content)
        if match:
            raise ValueError(f"Packaging rejected: potential secret found in {file_path}: {match.group(0)[:20]}...")


def build_package(root_dir: Path, output_zip: Path, allowed_patterns: list[str] | None = None) -> dict[str, str]:
    manifest: dict[str, str] = {}
    root_dir = root_dir.resolve()
    allowed_extensions = (
        {".py", ".md", ".json", ".toml", ".txt", ".yaml", ".yml", ".example"}
        if allowed_patterns is None
        else set(allowed_patterns)
    )
    files_to_pack: list[Path] = []
    for curr_root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in dirs if d not in FORBIDDEN_DIR_NAMES and not d.startswith(".")]
        curr_p = Path(curr_root)
        for fname in files:
            file_p = curr_p / fname
            rel_p = file_p.relative_to(root_dir)
            try:
                check_forbidden_rules(rel_p)
            except ValueError:
                continue
            if file_p.suffix in allowed_extensions or file_p.name == ".env.example":
                check_forbidden_rules(rel_p)
                scan_for_secrets(file_p)
                files_to_pack.append(rel_p)

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel_p in sorted(files_to_pack):
            abs_p = root_dir / rel_p
            file_hash = sha256_of_file(abs_p)
            manifest[rel_p.as_posix()] = file_hash
            zf.write(abs_p, arcname=rel_p.as_posix())
        zf.writestr("MANIFEST.json", json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


def run_package(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package clean repository artifact bundle")
    parser.add_argument("--out", default="", help="Output zip path (defaults to dist/review_package.zip)")
    args = parser.parse_args(argv)
    dist = Path(args.out) if args.out else (BASE_DIR / "dist" / "review_package.zip")
    try:
        manifest = build_package(BASE_DIR, dist)
        print(f"Packaged {len(manifest)} files to {dist}")
        return 0
    except Exception as exc:
        print(f"Error packaging: {exc}", file=sys.stderr)
        return 1


def inspect_recent_sims(limit: int = 100) -> int:
    from worldquant_brain.brain_client import BrainClient

    try:
        lim_raw = 100 if isinstance(limit, bool) else int(limit)
    except (TypeError, ValueError):
        lim_raw = 100
    lim = max(1, min(lim_raw, 500))
    client = BrainClient()
    if not client._load_persisted_cookies() and not client.is_authenticated:
        print("[ERROR] Not authenticated to WorldQuant BRAIN. Please refresh brain_session_cookies.json.")
        return 1

    url = f"{client.BASE_URL}/users/self/alphas?limit={lim}&offset=0&order=-dateCreated"
    try:
        resp = client.session.get(url, timeout=30)
    except Exception as exc:
        print(f"[ERROR] BRAIN API request failed: {exc}", file=sys.stderr)
        return 1
    if resp.status_code != 200:
        err_body = str(getattr(resp, "text", "") or "")[:300]
        print(f"[ERROR] HTTP {resp.status_code}: {err_body}", file=sys.stderr)
        return 1

    try:
        payload = resp.json()
    except ValueError as exc:
        print(f"[ERROR] Non-JSON response from BRAIN API: {exc}", file=sys.stderr)
        return 1
    if not isinstance(payload, dict):
        print("[ERROR] Unexpected JSON payload shape from BRAIN API.", file=sys.stderr)
        return 1
    raw_results = payload.get("results")
    results = raw_results if isinstance(raw_results, list) else []
    print(f"=== WorldQuant BRAIN Recent {len(results)} Alphas ===")
    by_region: Counter[str] = Counter()
    neg_by_region: Counter[str] = Counter()
    severe_neg_by_region: Counter[str] = Counter()
    pos_by_region: Counter[str] = Counter()

    for idx, item in enumerate(results, 1):
        if not isinstance(item, dict):
            continue
        aid = item.get("id")
        sett = item.get("settings") if isinstance(item.get("settings"), dict) else {}
        reg = str(sett.get("region") or "?")
        mode = str(sett.get("simulationMode") or "?")
        is_m = item.get("is") if isinstance(item.get("is"), dict) else {}
        sh = is_m.get("sharpe")
        fit = is_m.get("fitness")
        to = is_m.get("turnover")
        reg_blk = item.get("regular") if isinstance(item.get("regular"), dict) else {}
        code = str(reg_blk.get("code") or "").replace("\n", " ")[:75]
        by_region[reg] += 1
        if isinstance(sh, (int, float)) and not isinstance(sh, bool) and math.isfinite(sh):
            if sh > 0:
                pos_by_region[reg] += 1
            if sh < 0:
                neg_by_region[reg] += 1
            if sh <= -2.0:
                severe_neg_by_region[reg] += 1
        if idx <= 25:
            print(f"{idx:2d}. {aid} | {reg:3s} | {mode:5s} | Sh={sh} | Fit={fit} | TO={to} | {code}")

    print("\n=== Summary by Region ===")
    for reg, cnt in by_region.most_common():
        print(
            f"  {reg:3s}: total={cnt:3d} | pos(Sh>0)={pos_by_region[reg]:3d} | "
            f"neg(Sh<0)={neg_by_region[reg]:3d} | severe(Sh<=-2)={severe_neg_by_region[reg]:3d}"
        )
    return 0


def run_inspect_sims(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect recent WorldQuant BRAIN simulations")
    parser.add_argument("limit", nargs="?", type=int, default=100)
    args = parser.parse_args(argv)
    return inspect_recent_sims(args.limit)


def run_survey_sync(argv: list[str] | None = None) -> int:
    from worldquant_brain.survey_sync import cleanup_obsolete_snapshots, sync_survey_summary

    parser = argparse.ArgumentParser(description="Sync consolidated survey summary and optional snapshot cleanup")
    parser.add_argument("--cleanup", action="store_true", help="Also prune obsolete intermediate KB snapshots")
    args = parser.parse_args(argv)

    sv_path = BASE_DIR / "BRAIN_官方知識庫與研究紀錄" / "survey_consolidated_latest.json.gz"
    summary: dict[str, Any] = {"ok": sv_path.exists(), "survey_file": sv_path.name, "entries_total": 0}
    if sv_path.exists():
        try:
            with gzip.open(sv_path, "rt", encoding="utf-8", errors="ignore") as gz:
                sv = json.load(gz)
            entries = sv.get("entries", []) if isinstance(sv, dict) else (sv if isinstance(sv, list) else [])
            summary["entries_total"] = len(entries) if isinstance(entries, list) else 0
            if isinstance(sv, dict) and isinstance(sv.get("theme_counts"), dict):
                summary["theme_counts"] = sv["theme_counts"]
        except Exception as exc:
            summary["ok"] = False
            summary["error"] = str(exc)

    meta_path, changed = sync_survey_summary(BASE_DIR, summary)
    out: dict[str, Any] = {"meta_path": str(meta_path), "changed": changed, **summary}
    if args.cleanup:
        out["cleanup"] = cleanup_obsolete_snapshots(BASE_DIR)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def run_delta(argv: list[str] | None = None) -> int:
    from quant_core.ai_delta import append_ai_delta

    parser = argparse.ArgumentParser(description="Append or update a compact rolling entry in docs/AI_DELTA.md")
    parser.add_argument("--id", required=True, help="Patch or commit tag (e.g. P409)")
    parser.add_argument("--scope", required=True, help="Short affected subsystem tag (e.g. BRAIN/Crypto)")
    parser.add_argument("--summary", required=True, help="Dense 1-line summary of change and active rule")
    parser.add_argument("--max-entries", type=int, default=10)
    args = parser.parse_args(argv)

    out_p = append_ai_delta(
        BASE_DIR,
        patch_id=args.id,
        scope=args.scope,
        summary=args.summary,
        max_entries=args.max_entries,
    )
    print(json.dumps({"ok": True, "delta_path": str(out_p), "id": args.id}, ensure_ascii=False))
    return 0


def run_reconcile_ledger(argv: list[str] | None = None) -> int:
    from crypto_trading.reconciliation_service import reconcile_sqlite_ledger

    parser = argparse.ArgumentParser(description="Idempotent SQLite vs Exchange ledger reconciliation and backfill")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="Report discrepancies without writing (default)")
    mode_grp.add_argument("--apply", action="store_true", help="Apply idempotent fixes to SQLite ledger")
    parser.add_argument("--db", default="", help="Path to system_state.db")
    parser.add_argument("--pnl-status", default="", help="Path to crypto_pnl_status.json")
    args = parser.parse_args(argv)

    from data_persistence.state_paths import resolve_canonical_system_state_db
    state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
    db_path = Path(args.db) if args.db else resolve_canonical_system_state_db(BASE_DIR / "data_persistence" / "system_state.db", local_state_dir=state_dir)
    pnl_path = Path(args.pnl_status) if args.pnl_status else (BASE_DIR / "data_persistence" / "crypto_pnl_status.json")
    res = reconcile_sqlite_ledger(
        db_path,
        pnl_status_path=pnl_path,
        apply=bool(args.apply),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


def run_portfolio_analysis(argv: list[str] | None = None) -> int:
    import numpy as np
    import pandas as pd
    from crypto_trading.prejudge_gate import build_strategy_for_profile, compute_risk_parity_portfolio
    from scripts.backtest_crypto_usdt_walkforward import (
        enrich_ohlcv_with_derivatives,
        fetch_binance_usdt_klines,
        fetch_funding_rate_history,
        fetch_open_interest_history,
        fetch_top_trader_ls_ratio,
        resolve_market_cache_dir,
    )

    parser = argparse.ArgumentParser(description="Risk-Parity portfolio analysis over approved PROMOTE crypto profiles")
    parser.add_argument("--approved", default="", help="Path to approved_crypto_profiles.json")
    parser.add_argument("--out", default="", help="Output JSON path")
    args = parser.parse_args(argv)

    ap_path = Path(args.approved) if args.approved else (BASE_DIR / "data_persistence" / "approved_crypto_profiles.json")
    out_path = Path(args.out) if args.out else (BASE_DIR / "data_persistence" / "crypto_portfolio_risk_parity.json")
    if not ap_path.is_file():
        print(json.dumps({"ok": False, "error": f"Missing {ap_path}"}))
        return 1
    try:
        ap = json.loads(ap_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"Invalid JSON in {ap_path}: {exc}"}))
        return 1
    if not isinstance(ap, dict):
        print(json.dumps({"ok": False, "error": f"Expected JSON object in {ap_path}"}))
        return 1
    raw_profs = ap.get("profiles")
    profs = [p for p in (raw_profs if isinstance(raw_profs, list) else []) if isinstance(p, dict) and str(p.get("verdict") or "").upper() == "PROMOTE"]
    cache = resolve_market_cache_dir(BASE_DIR)
    btc_cache: dict[str, pd.DataFrame] = {}
    daily_rets: dict[str, pd.Series] = {}

    for p in profs:
        sym = str(p.get("symbol") or "").upper()
        tf = str(p.get("timeframe") or "4h").lower()
        sname = str(p.get("strategy_name") or "").lower()
        if not sym or not sname:
            continue
        bars = 4400 if tf == "4h" else (3500 if tf == "1h" else 5000)
        if tf not in btc_cache:
            btc_cache[tf] = fetch_binance_usdt_klines("BTCUSDT", tf, bars, cache_dir=cache)
        raw = btc_cache[tf] if sym == "BTCUSDT" else fetch_binance_usdt_klines(sym, tf, bars, cache_dir=cache)
        f_df = fetch_funding_rate_history(sym, 500, cache_dir=cache)
        oi_df = fetch_open_interest_history(sym, "5m", 500, cache_dir=cache)
        ls_df = fetch_top_trader_ls_ratio(sym, "15m", 500, cache_dir=cache)
        df = enrich_ohlcv_with_derivatives(raw, f_df, oi_df, ls_df)
        if df is None or df.empty or "Close" not in df.columns:
            continue
        strat, fee, slip, _ = build_strategy_for_profile(sname, timeframe=tf, symbol=sym, use_meta_filter=True)
        gen = strat.generate_signals
        sig_df = gen(df, btc_df=None if sym == "BTCUSDT" else btc_cache[tf]) if "btc_df" in __import__("inspect").signature(gen).parameters else gen(df)
        s_vec = pd.to_numeric(sig_df.get("signal", 0.0), errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).shift(1).fillna(0.0)
        close_clean = pd.to_numeric(df["Close"], errors="coerce").replace([np.inf, -np.inf], np.nan)
        close_clean = close_clean.where(close_clean > 0.0)
        r_vec = close_clean.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        to_vec = s_vec.diff().abs().replace([np.inf, -np.inf], np.nan).fillna(0.0)
        bar_net = ((s_vec * r_vec) - to_vec * (fee + slip)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        key = f"{sym}_{tf}_{sname}"
        idx = None
        for col in ("timestamp", "Timestamp", "open_time", "time", "Date", "datetime"):
            if col in df.columns:
                raw_t = df[col]
                if pd.api.types.is_numeric_dtype(raw_t):
                    valid_t = pd.to_numeric(raw_t, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
                    if not valid_t.empty:
                        unit = "ms" if float(valid_t.iloc[-1]) > 1e11 else "s"
                        idx = pd.to_datetime(raw_t.to_numpy(), unit=unit, utc=True, errors="coerce")
                else:
                    idx = pd.to_datetime(raw_t.to_numpy(), utc=True, errors="coerce")
                break
        if idx is None and isinstance(df.index, pd.DatetimeIndex):
            idx = df.index
        sr = pd.Series(bar_net.to_numpy(dtype=np.float64), index=idx if idx is not None else df.index)
        if isinstance(sr.index, pd.DatetimeIndex):
            sr = sr.dropna().resample("1D").sum()
        daily_rets[key] = sr

    report = compute_risk_parity_portfolio(daily_rets, periods_per_year=365.0)
    report["live_order_entry_approved"] = bool(ap.get("live_order_entry_approved", False))
    from quant_core.io_utils import atomic_write_json
    atomic_write_json(out_path, report, indent=2, ensure_ascii=False, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "tail_equity_curve"}, ensure_ascii=False, indent=2))
    return 0 if report.get("ok") else 1


def run_feedback_loop(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Continuous Backtest & Live Feedback Engine")
    parser.add_argument("--scope", choices=("all", "brain", "crypto"), default="all")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--min-new-rows", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    from quant_core.continuous_feedback_engine import run_continuous_feedback_cycle

    state_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
    report = run_continuous_feedback_cycle(
        BASE_DIR,
        state_dir,
        scope=args.scope,
        force_retrain=args.force,
        min_new_rows=args.min_new_rows,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def run_kb_factory(argv: list[str] | None = None) -> int:
    from scripts.kb_hypothesis_factory import main as kb_factory_main

    return kb_factory_main(argv)


def run_superalpha_baskets(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build diversified SuperAlpha basket candidates from qualified vault")
    parser.add_argument("--vault", default=str(BASE_DIR / "data_persistence" / "qualified_alpha_formulas_vault.json"))
    parser.add_argument("--out", default=str(BASE_DIR / "data_persistence" / "superalpha_basket_candidates.json"))
    parser.add_argument("--basket-size", type=int, default=8)
    parser.add_argument("--num-baskets", type=int, default=3)
    args = parser.parse_args(argv)
    from worldquant_brain.d0_and_ast_engine import build_superalpha_basket_candidates

    res = build_superalpha_basket_candidates(
        args.vault,
        out_path=args.out,
        basket_size=args.basket_size,
        num_baskets=args.num_baskets,
    )
    print(json.dumps({"ok": True, "out": args.out, "pool_counts": res.get("pool_counts"), "basket_count": len(res.get("baskets") or [])}, ensure_ascii=False, indent=2))
    return 0


def run_post_mortem_repair(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Post-mortem auto-repair loop into SQLiteEVPriorityQueue")
    parser.add_argument("--max-repairs", type=int, default=60)
    parser.add_argument("--max-corr-risk", type=float, default=0.72)
    args = parser.parse_args(argv)
    from worldquant_brain.post_mortem_repair import run_post_mortem_auto_repair

    rep = run_post_mortem_auto_repair(max_repairs=args.max_repairs, max_corr_risk=args.max_corr_risk)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


def run_srm_maint(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SQLite WAL checkpoint & log rotation SRM maintenance")
    parser.add_argument("--state-dir", default=os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
    parser.add_argument("--runtime-dir", default=os.getenv("QUANT_LOCAL_RUNTIME_DIR") or r"C:\quant_envs\runtime")
    parser.add_argument("--out", default=str(BASE_DIR / "data_persistence" / "srm_maintenance_status.json"))
    args = parser.parse_args(argv)
    from quant_core.srm_maintenance import run_srm_maintenance

    rep = run_srm_maintenance(args.state_dir, args.runtime_dir, out_path=args.out)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0 if rep.get("ok", True) else 1


def run_whitespace_discover(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Discover high-pyramid BRAIN white-space alphas into EV priority queue")
    parser.add_argument("--max-per-deficit", type=int, default=8)
    parser.add_argument("--max-total", type=int, default=48)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    from worldquant_brain.whitespace_discovery import run_whitespace_discovery

    st_dir = Path(os.getenv("QUANT_LOCAL_STATE_DIR") or r"C:\quant_envs\state")
    rep = run_whitespace_discovery(
        vault_json=BASE_DIR / "data_persistence" / "qualified_alpha_formulas_vault.json",
        seeds_json=BASE_DIR / "data_persistence" / "kb_runtime_seeds.json",
        ev_queue_db=st_dir / "ev_priority_queue.db",
        max_per_deficit=args.max_per_deficit,
        max_total_enqueue=args.max_total,
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    commands = ("manifest", "verify", "package", "inspect-sims", "survey-sync", "delta", "reconcile-ledger", "portfolio-analysis", "feedback-loop", "kb-factory", "superalpha-baskets", "post-mortem-repair", "srm-maint", "whitespace-discover")
    if not raw or raw[0] not in commands:
        parser = argparse.ArgumentParser(description="Antigravity Quant Unified Ops CLI")
        parser.add_argument("command", choices=commands)
        parser.parse_args(raw)
        return 1
    sub, rest = raw[0], raw[1:]
    if sub == "manifest":
        return run_manifest(rest)
    if sub == "verify":
        return run_verify(rest)
    if sub == "package":
        return run_package(rest)
    if sub == "inspect-sims":
        return run_inspect_sims(rest)
    if sub == "delta":
        return run_delta(rest)
    if sub == "reconcile-ledger":
        return run_reconcile_ledger(rest)
    if sub == "portfolio-analysis":
        return run_portfolio_analysis(rest)
    if sub == "feedback-loop":
        return run_feedback_loop(rest)
    if sub == "kb-factory":
        return run_kb_factory(rest)
    if sub == "superalpha-baskets":
        return run_superalpha_baskets(rest)
    if sub == "post-mortem-repair":
        return run_post_mortem_repair(rest)
    if sub == "srm-maint":
        return run_srm_maint(rest)
    if sub == "whitespace-discover":
        return run_whitespace_discover(rest)
    return run_survey_sync(rest)


if __name__ == "__main__":
    raise SystemExit(main())
