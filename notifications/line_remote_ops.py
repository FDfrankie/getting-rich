"""
notifications/line_remote_ops.py (P247)
Zero-agy-token remote operations & structured task decomposition for LINE Bot.

Security invariants:
- Strictly forbids arbitrary shell execution.
- Only allows running whitelisted `_staging/install_[a-zA-Z0-9_]+.py` scripts with `--root <proj_root>`.
- Never modifies `.env`, SQLite DBs, `BRAIN_AUTO_SUBMIT_ENABLED`, or `live_order_entry_approved`.
"""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import json
import math
import os
import re
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from quant_core.io_utils import atomic_write_json, atomic_write_text

from notifications.line_v2.staging_patch_engine import (
    default_staging_dirs as _v2_default_staging_dirs,
    delete_patch_everywhere as _v2_delete_patch_everywhere,
    patch_sort_key as _v2_patch_sort_key,
    run_chunked_git_stage as _v2_run_chunked_git_stage,
    scan_dual_staging as _v2_scan_dual_staging,
)
from notifications.line_v2.state_store import (
    load_json_safe as _v2_load_json_safe,
    write_json_atomic as _v2_write_json_atomic,
)

TAIPEI_TZ = timezone(timedelta(hours=8))
_VALID_PATCH_NAME_RE = re.compile(r"^install_[A-Za-z0-9_]+\.py$")
_PATCH_RUN_LOCK = threading.Lock()
_PATCH_RUN_ACTIVE = False
_OWNER_INBOX_LOCK = threading.Lock()
_P400_LINE_REMOTE_OPS_GUARD = True
_P680_LINE_REMOTE_OPS_BOM_RACE_AND_STAGE_GUARD = True
_P618_LINE_REMOTE_OPS_V2_FACADE = True


def _now_tpe_str() -> str:
    return datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _load_json(path: Path, default: Any) -> Any:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as _srm_exc:
        _logger.debug("Suppressed %s at line_remote_ops.py:%d: %s", type(_srm_exc).__name__, 42, _srm_exc)
    return default


def _save_json_atomic(path: Path, payload: Any) -> None:
    atomic_write_json(path, payload, indent=2, ensure_ascii=False, allow_nan=False)


def list_staging_installers(proj_root: Path, *, limit: int = 10) -> list[dict[str, Any]]:
    staging_dir = (proj_root / "_staging").resolve()
    if not staging_dir.exists() or not staging_dir.is_dir():
        return []
    applied_log = _load_json(proj_root / "data_persistence" / "line_applied_patches.json", {})
    raw_applied = applied_log.get("applied") if isinstance(applied_log, dict) else None
    applied_map = raw_applied if isinstance(raw_applied, dict) else {}
    items: list[dict[str, Any]] = []
    for p in staging_dir.iterdir():
        if not p.is_file() or not _VALID_PATCH_NAME_RE.match(p.name):
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        mtime_str = datetime.fromtimestamp(st.st_mtime, tz=TAIPEI_TZ).strftime("%m-%d %H:%M")
        applied_entry = applied_map.get(p.name)
        applied_at_val = applied_entry.get("applied_at") if isinstance(applied_entry, dict) else None
        items.append(
            {
                "name": p.name,
                "size_kb": round(st.st_size / 1024.0, 1),
                "mtime": st.st_mtime,
                "mtime_str": mtime_str,
                "applied_at": applied_at_val,
            }
        )
    _P322_NOTIFICATIONS_RESILIENCE_HARDENING = True
    items.sort(key=lambda x: (x["mtime"], x["name"]), reverse=True)
    safe_lim = 10
    if not isinstance(limit, bool):
        try:
            safe_lim = max(1, int(limit))
        except (TypeError, ValueError, OverflowError):
            safe_lim = 10
    return items[:safe_lim]


def resolve_whitelisted_installer(proj_root: Path, filename: str | None = None) -> tuple[Path | None, str]:
    staging_dir = (proj_root / "_staging").resolve()
    if not staging_dir.exists():
        return None, "找不到 _staging 資料夾。"
    if not filename:
        installers = list_staging_installers(proj_root, limit=1)
        if not installers:
            return None, "_staging 中目前沒有可執行的 install_*.py 補包。"
        filename = str(installers[0]["name"])
    clean_name = Path(str(filename).strip()).name
    if clean_name != str(filename).strip() or not _VALID_PATCH_NAME_RE.match(clean_name):
        return None, f"拒絕執行不合法的檔名（僅限 _staging/install_*.py）：{filename}"
    target = (staging_dir / clean_name).resolve()
    if target.parent != staging_dir or not target.exists():
        return None, f"找不到補包：_staging/{clean_name}"
    return target, ""


def _patch_apply_order_key(item: dict[str, Any]) -> tuple[int, float, str]:
    name = str(item.get("name") or "") if isinstance(item, dict) else ""
    raw_mtime = item.get("mtime") if isinstance(item, dict) else None
    safe_mtime = float(raw_mtime) if (isinstance(raw_mtime, (int, float)) and not isinstance(raw_mtime, bool) and math.isfinite(float(raw_mtime))) else 0.0
    return _v2_patch_sort_key(name, safe_mtime)


def resolve_all_whitelisted_installers(proj_root: Path) -> list[Path]:
    staging_dir = (proj_root / "_staging").resolve()
    if not staging_dir.exists() or not staging_dir.is_dir():
        return []
    items = list_staging_installers(proj_root, limit=100)
    items.sort(key=_patch_apply_order_key)
    targets: list[Path] = []
    for it in items:
        clean_name = Path(str(it.get("name") or "").strip()).name
        if not _VALID_PATCH_NAME_RE.match(clean_name):
            continue
        p = (staging_dir / clean_name).resolve()
        if p.parent == staging_dir and p.is_file():
            targets.append(p)
    return targets


def _trigger_auto_smooth_restart(proj_root: Path, *, include_crypto: bool = True) -> bool:
    try:
        from notifications.line_bot_handler import schedule_detached_full_restart
        return bool(schedule_detached_full_restart(proj_root, include_crypto=include_crypto))
    except Exception:
        return False


def _deliver_reply_first(
    out_msg: str,
    *,
    reply_token: str,
    replier: Callable[..., Any],
    pusher: Callable[..., Any],
    reply_state: dict[str, Any] | None = None,
) -> str:
    """Deliver message via free replyToken first; fall back to pusher only if unavailable or failed."""
    can_reply = bool(reply_token)
    if reply_state is not None:
        lock = reply_state.get("lock")
        if lock is not None:
            with lock:
                if reply_state.get("used"):
                    can_reply = False
                elif can_reply:
                    reply_state["used"] = True
        else:
            if reply_state.get("used"):
                can_reply = False
            elif can_reply:
                reply_state["used"] = True
    if can_reply:
        try:
            rep = replier(reply_token, [out_msg])
            if not (isinstance(rep, dict) and rep.get("ok") is False):
                return "reply"
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_remote_ops.py:%d: %s", type(_srm_exc).__name__, 173, _srm_exc)
    try:
        res_p = pusher(out_msg)
    except Exception:
        res_p = {"ok": False}
    if not isinstance(res_p, dict) or not res_p.get("ok"):
        try:
            from notifications.line_notifier import record_pending_line_notice
            record_pending_line_notice(None, out_msg, category="remote_ops")
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_remote_ops.py:%d: %s", type(_srm_exc).__name__, 183, _srm_exc)
        return "pending_notice"
    return "push"


def format_patch_list_message(proj_root: Path) -> str:
    items = list_staging_installers(proj_root, limit=10)
    if not items:
        return "📦 _staging 目前沒有 install_*.py 補包。"
    lines = ["📦 _staging 可套用補包（最新 10 筆）："]
    for idx, it in enumerate(items, 1):
        tag = f" ✅({str(it['applied_at'])[5:16]})" if it.get("applied_at") is not None and str(it["applied_at"]).strip() else " 🆕"
        lines.append(f"{idx}. {it['name']} ({it['mtime_str']}, {it['size_kb']}KB){tag}")
    lines.append("\n回覆「套用全部補包並重啟」即可一鍵全部套用並自動平滑重啟。")
    return "\n".join(lines)


def _collect_safe_stage_paths(proj_root: Path, porcelain_output: str) -> list[str]:
    """Parse git status --porcelain lines and filter out secrets, SQLite DBs, and _staging."""
    paths: list[str] = []
    for raw_ln in str(porcelain_output or "").splitlines():
        if len(raw_ln) < 4:
            continue
        p_raw = raw_ln[3:].strip()
        if " -> " in p_raw:
            p_raw = p_raw.split(" -> ", 1)[1].strip()
        p_raw = p_raw.strip('"')
        p_low = p_raw.lower()
        p_norm = p_low.replace("\\", "/")
        p_parts = [seg for seg in p_norm.split("/") if seg]
        name = Path(p_raw).name.lower()
        if (
            name == ".env"
            or name.startswith(".env.")
            or p_low.endswith((".db", ".sqlite", ".sqlite3", ".db-wal", ".db-shm", ".db-journal", ".sqlite-wal", ".sqlite-shm", ".sqlite-journal", ".pyc", ".pyo", ".tmp", ".jsonl.gz", ".json.gz"))
            or ".tmp." in name
            or p_norm.startswith("_staging/")
            or p_norm.startswith("ai_tuned_alphas/")
            or ".pytest_cache" in p_parts
            or "__pycache__" in p_parts
        ):
            continue
        if p_raw:
            paths.append(p_raw)
    return paths


def auto_git_commit_and_push(proj_root: Path, patch_name: str, *, timeout_sec: int = 60) -> dict[str, Any]:
    """P253_AUTO_GIT_PUSH: Safely stage explicit paths, commit, and push repo changes after patch apply."""
    if not (proj_root / ".git").exists():
        return {"ok": False, "skipped": True, "summary": "非 git 倉庫，略過 push"}

    def _git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(proj_root),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )

    try:
        st = _git("status", "--porcelain", "-uall")
        if st.returncode != 0:
            return {"ok": False, "summary": f"git status 失敗: {(st.stderr or st.stdout).strip()[:160]}"}
        safe_paths = _collect_safe_stage_paths(proj_root, st.stdout or "")
        if not safe_paths:
            return {"ok": True, "skipped": True, "summary": "無檔案異動，無需 commit/push"}

        _p418_git_chunk_tag = "P418_GIT_ADD_CHUNKING"
        _P451_GIT_PATHSPEC_FALLBACK = True

        def _stage_chunk(paths_chunk: list[str]) -> subprocess.CompletedProcess[str]:
            try:
                return _git("add", "--", *paths_chunk)
            except OSError:
                return subprocess.run(
                    ["git", "-c", "core.longpaths=true", "add", "--pathspec-from-file=-"],
                    cwd=str(proj_root),
                    input="\n".join(paths_chunk) + "\n",
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )

        _chunk: list[str] = []
        _chunk_chars = 0
        for _sp in safe_paths:
            _sp_len = len(_sp) + 3
            if _chunk and (len(_chunk) >= 40 or _chunk_chars + _sp_len > 4000):
                _add_res = _stage_chunk(_chunk)
                if _add_res.returncode != 0:
                    return {"ok": False, "summary": f"git add 失敗: {(_add_res.stderr or _add_res.stdout).strip()[:160]}"}
                _chunk = []
                _chunk_chars = 0
            _chunk.append(_sp)
            _chunk_chars += _sp_len
        if _chunk:
            _add_res = _stage_chunk(_chunk)
            if _add_res.returncode != 0:
                return {"ok": False, "summary": f"git add 失敗: {(_add_res.stderr or _add_res.stdout).strip()[:160]}"}

        diff_chk = _git("diff", "--cached", "--quiet")
        if diff_chk.returncode == 0:
            return {"ok": True, "skipped": True, "summary": "暫存區無可提交異動"}

        commit_msg = f"auto(line-ops): apply {patch_name}"
        cm = _git("commit", "-m", commit_msg)
        if cm.returncode != 0:
            return {"ok": False, "summary": f"git commit 失敗: {(cm.stderr or cm.stdout).strip()[:200]}"}

        ps = _git("push")
        if ps.returncode != 0:
            return {"ok": False, "committed": True, "summary": f"已 commit 但 git push 失敗: {(ps.stderr or ps.stdout).strip()[:200]}"}

        sha_p = _git("rev-parse", "--short", "HEAD")
        short_sha = (sha_p.stdout or "").strip() if sha_p.returncode == 0 else ""
        return {
            "ok": True,
            "pushed": True,
            "commit": short_sha,
            "summary": f"已自動 commit & push ({short_sha or 'ok'})",
        }
    except Exception as exc:
        return {"ok": False, "summary": f"git 自動推送異常: {str(exc)[:180]}"}


def _sync_patch_registries(proj_root: Path, patch_name: str, *, ok: bool, test_summary: str) -> None:
    """SSOT sync for both data_persistence/line_applied_patches.json and PATCH_REGISTRY.json."""
    applied_at = _now_tpe_str()
    log_path = proj_root / "data_persistence" / "line_applied_patches.json"
    log_data = _load_json(log_path, {"applied": {}})
    if not isinstance(log_data, dict):
        log_data = {"applied": {}}
    log_data.setdefault("applied", {})[patch_name] = {
        "applied_at": applied_at,
        "ok": ok,
        "test_summary": test_summary,
    }

    reg_path = proj_root / "PATCH_REGISTRY.json"
    if ok and reg_path.exists():
        reg = _load_json(reg_path, {})
        if isinstance(reg, dict):
            m_pid = re.search(r"install_(?:[a-z_]+_)?p(\d+)", patch_name, re.IGNORECASE)
            if not m_pid:
                m_pid = re.search(r"p(\d+)", patch_name, re.IGNORECASE)
            if m_pid:
                pid_num = int(m_pid.group(1))
                raw_next = reg.get("next_patch_id")
                if isinstance(raw_next, bool) or raw_next is None:
                    cur_next = 0
                else:
                    try:
                        nf = float(raw_next)
                        cur_next = int(nf) if math.isfinite(nf) else 0
                    except (TypeError, ValueError, OverflowError):
                        cur_next = 0
                if pid_num + 1 >= cur_next:
                    reg["head_applied_patch"] = f"P{pid_num}"
                    reg["next_patch_id"] = pid_num + 1
                reconciled = reg.get("host_applied_patches_reconciled")
                if isinstance(reconciled, list) and f"P{pid_num}" not in reconciled:
                    reconciled.append(f"P{pid_num}")
            reg["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
            _save_json_atomic(reg_path, reg)
            log_data["registry_head"] = reg.get("head_applied_patch")
    _save_json_atomic(log_path, log_data)
    if ok:
        try:
            from quant_core.ai_delta import append_ai_delta

            m_delta = re.search(r"install_(?:[a-z_]+_)?p(\d+)", patch_name, re.IGNORECASE)
            delta_id = f"P{m_delta.group(1)}" if m_delta else patch_name
            append_ai_delta(
                proj_root,
                patch_id=delta_id,
                scope="LINE/AutoPatch",
                summary=f"{patch_name} applied ({test_summary or 'ok'})",
            )
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at line_remote_ops.py:%d: %s", type(_srm_exc).__name__, 355, _srm_exc)


def _resolve_installer_root_flag(target_path: Path) -> str:
    try:
        src = target_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return "--root"
    has_root = bool(re.search(r"['\"]--root['\"]", src))
    has_repo_root = bool(re.search(r"['\"]--repo-root['\"]", src))
    if has_repo_root and not has_root:
        return "--repo-root"
    return "--root"


def _registry_head_patch_num(proj_root: Path) -> int:
    reg_path = proj_root / "PATCH_REGISTRY.json"
    if not reg_path.exists():
        return 0
    reg = _load_json(reg_path, {})
    if not isinstance(reg, dict):
        return 0
    head_s = str(reg.get("head_applied_patch") or "").strip()
    m_head = re.match(r"^P(\d+)$", head_s, re.IGNORECASE)
    return int(m_head.group(1)) if m_head else 0


def _is_patch_already_applied(proj_root: Path, patch_num: int, head_num: int) -> bool:
    if head_num <= 0 or patch_num >= head_num:
        return False
    log_path = proj_root / "data_persistence" / "line_applied_patches.json"
    if log_path.exists():
        log_data = _load_json(log_path, {})
        applied_map = log_data.get("applied") if isinstance(log_data, dict) else None
        if isinstance(applied_map, dict):
            pat = re.compile(rf"^install_(?:[a-z_]+_)?p{patch_num}(?:_|$)", re.IGNORECASE)
            for k_name, rec_val in applied_map.items():
                if isinstance(rec_val, dict) and rec_val.get("ok") and pat.search(str(k_name)):
                    return True
    reg_path = proj_root / "PATCH_REGISTRY.json"
    reg = _load_json(reg_path, {}) if reg_path.exists() else {}
    if not isinstance(reg, dict):
        return True
    reconciled = reg.get("host_applied_patches_reconciled")
    if not isinstance(reconciled, list) or not reconciled:
        return True
    rec_nums: set[int] = set()
    for item in reconciled:
        m_item = re.match(r"^P(\d+)$", str(item or "").strip(), re.IGNORECASE)
        if m_item:
            rec_nums.add(int(m_item.group(1)))
    if not rec_nums:
        return True
    if patch_num in rec_nums:
        return True
    return patch_num < min(rec_nums)


def run_whitelisted_installer(
    proj_root: Path,
    target_path: Path,
    *,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    m_obsolete = re.match(r"^install_p(\d+)_", target_path.name, re.IGNORECASE)
    if m_obsolete:
        patch_num = int(m_obsolete.group(1))
        head_num = _registry_head_patch_num(proj_root)
        if _is_patch_already_applied(proj_root, patch_num, head_num):
            deleted_obsolete = False
            try:
                if target_path.exists():
                    target_path.unlink()
                    deleted_obsolete = True
            except Exception:
                deleted_obsolete = False
            return {
                "ok": True,
                "name": target_path.name,
                "returncode": 0,
                "stdout": f"Skipped superseded installer P{patch_num} (head already P{head_num})",
                "stderr": "",
                "test_summary": f"skipped_superseded_lt_P{head_num}",
                "skipped_already_applied": True,
                "deleted_after_apply": deleted_obsolete,
                "git_push": {},
            }

    primary_flag = _resolve_installer_root_flag(target_path)
    if primary_flag:
        alt_flag = "--repo-root" if primary_flag == "--root" else "--root"
        candidate_cmds = [
            [sys.executable, str(target_path), primary_flag, str(proj_root)],
            [sys.executable, str(target_path), alt_flag, str(proj_root)],
            [sys.executable, str(target_path), str(proj_root)],
            [sys.executable, str(target_path)],
        ]
    else:
        candidate_cmds = [
            [sys.executable, str(target_path), str(proj_root)],
            [sys.executable, str(target_path)],
            [sys.executable, str(target_path), "--root", str(proj_root)],
            [sys.executable, str(target_path), "--repo-root", str(proj_root)],
        ]
    proc = None
    ok = False
    stdout_s = ""
    stderr_s = ""
    try:
        for idx, cmd in enumerate(candidate_cmds):
            proc = subprocess.run(
                cmd,
                cwd=str(proj_root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_sec,
            )
            ok = proc.returncode == 0
            stdout_s = (proc.stdout or "").strip()[-900:]
            stderr_s = (proc.stderr or "").strip()[-500:]
            if ok or idx == len(candidate_cmds) - 1:
                break
            stderr_l = stderr_s.lower()
            if not any(tok in stderr_l for tok in ("unrecognized arguments:", "no such option:", "unknown option")):
                break
    except subprocess.TimeoutExpired:
        return {"ok": False, "name": target_path.name, "error": f"執行逾時（>{timeout_sec}s）"}
    except Exception as exc:
        return {"ok": False, "name": target_path.name, "error": str(exc)}

    test_summary = ""
    m_patch = re.match(r"^install_(p\d+)_", target_path.name, re.IGNORECASE)
    if ok and m_patch:
        ptag = m_patch.group(1).lower()
        tests_dir = proj_root / "tests"
        _exact_test_name = f"test_{target_path.stem[len('install_'):]}.py" if target_path.stem.lower().startswith("install_") else ""
        _exact_test_path = (tests_dir / _exact_test_name) if (_exact_test_name and tests_dir.exists()) else None
        if _exact_test_path is not None and _exact_test_path.exists():
            matched_tests = [_exact_test_path]
        else:
            matched_tests = sorted(tests_dir.glob(f"test_{ptag}_*.py")) if tests_dir.exists() else []
        if matched_tests:
            try:
                import tempfile as _p444_tf
                _p444_rt = (os.getenv("QUANT_LOCAL_RUNTIME_DIR") or "").strip()
                _p444_cache_dir = str((Path(_p444_rt) / "pytest_cache") if _p444_rt else (Path(r"C:\quant_envs\runtime\pytest_cache") if os.name == "nt" else (Path(_p444_tf.gettempdir()) / "quant_pytest_cache")))
                tproc = subprocess.run(
                    [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={_p444_cache_dir}", "-q", *[str(t) for t in matched_tests]],
                    cwd=str(proj_root),
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                _t_lines = [ln.strip() for ln in (tproc.stdout or tproc.stderr or "").strip().splitlines() if ln.strip()]
                _err_lines = [ln for ln in _t_lines if ln.startswith(("E ", "FAILED "))][-2:]
                _tail = _t_lines[-1] if _t_lines else f"rc={tproc.returncode}"
                test_summary = (" | ".join(_err_lines + [_tail]))[-400:] if (tproc.returncode != 0 and _err_lines) else _tail
                if tproc.returncode != 0:
                    ok = False
            except Exception as texc:
                test_summary = f"pytest_err:{texc}"
                ok = False

    _sync_patch_registries(proj_root, target_path.name, ok=ok, test_summary=test_summary)

    deleted_after_apply = False
    if ok:
        try:
            _v2_dirs = [target_path.parent, *_v2_default_staging_dirs(proj_root)]
            _removed = _v2_delete_patch_everywhere(target_path.name, _v2_dirs)
            deleted_after_apply = bool(_removed)
        except Exception:
            deleted_after_apply = False

    git_res: dict[str, Any] = {}
    if ok:
        git_res = auto_git_commit_and_push(proj_root, target_path.name)

    return {
        "ok": ok,
        "name": target_path.name,
        "returncode": proc.returncode,
        "stdout": stdout_s,
        "stderr": stderr_s,
        "test_summary": test_summary,
        "deleted_after_apply": deleted_after_apply,
        "git_push": git_res,
    }


def decompose_task(raw_text: str) -> dict[str, Any]:
    """Rule-based zero-token task decomposition for LINE-assigned work."""
    body = " ".join(str(raw_text or "").strip().split())
    low = body.lower()
    if any(k in low for k in ("補包", "patch", "安裝", "套用", "p24")):
        category = "PATCH"
        steps = [
            "檢查 _staging/ 最新補包與相依檔案",
            "套用補包並驗證語法與單元測試",
            "平滑重啟對應背景服務並回報狀態",
        ]
    elif any(k in low for k in ("alpha", "sharpe", "fitness", "power pool", "brain", "挖礦", "送出", "lab")):
        category = "TUNING"
        steps = [
            "讀取最新 brain_pending_status.json 與 failed_checks_feedback.json",
            "依死因與空白金字塔產出精簡調優批次或程式修正補包",
            "上傳至 _staging/ 或 ai_tuned_alphas/ 後由 LINE Bot 一鍵套用",
        ]
    elif any(k in low for k in ("crypto", "幣", "倉位", "對沖", "止損", "bitunix", "binance")):
        category = "CRYPTO"
        steps = [
            "核對最新 crypto_pnl_status.json 與 crypto_bot_heartbeat.json",
            "驗證風控參數（嚴守不擅自開啟 live_order_entry_approved）",
            "產出測試通過的修正補包供一鍵套用",
        ]
    else:
        category = "OPS"
        steps = [
            "記錄需求並同步至雲端 data_persistence/line_task_queue.json",
            "由 Gemini 拆解實作並產出沙盒測過的 _staging/ 補包",
            "透過 LINE 回覆「套用全部補包並重啟」零 agy 額度落地",
        ]
    return {
        "category": category,
        "title": body[:160],
        "steps": steps,
    }


def enqueue_line_task(proj_root: Path, raw_text: str, *, user_id: str = "") -> dict[str, Any]:
    q_path = proj_root / "data_persistence" / "line_task_queue.json"
    data = _load_json(q_path, {"next_id": 1, "tasks": []})
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
        data = {"next_id": 1, "tasks": []}
    tid = int(data.get("next_id") or (len(data["tasks"]) + 1))
    dec = decompose_task(raw_text)
    task = {
        "id": f"T{tid:03d}",
        "status": "PENDING",
        "category": dec["category"],
        "title": dec["title"],
        "steps": dec["steps"],
        "created_at_tpe": _now_tpe_str(),
        "user_id": str(user_id or ""),
    }
    data["next_id"] = tid + 1
    data["tasks"].append(task)
    data["tasks"] = data["tasks"][-100:]
    _save_json_atomic(q_path, data)
    return task


def format_task_list_message(proj_root: Path) -> str:
    q_path = proj_root / "data_persistence" / "line_task_queue.json"
    data = _load_json(q_path, {"tasks": []})
    tasks = [t for t in (data.get("tasks") or []) if isinstance(t, dict)]
    pending = [t for t in tasks if str(t.get("status") or "").upper() == "PENDING"]
    if not pending:
        return "📋 目前沒有待處理的交辦任務。可傳送「交辦 <任務內容>」新增。"
    lines = [f"📋 待處理交辦任務（共 {len(pending)} 筆）："]
    for t in pending[-8:]:
        lines.append(f"• [{t.get('id')}] ({t.get('category')}) {t.get('title')}")
    lines.append("\n回覆「完成任務 T001」結案、「刪除任務 T001」單筆刪除，或「清空任務」全部清除。")
    return "\n".join(lines)


def complete_line_task(proj_root: Path, task_id: str) -> tuple[bool, str]:
    q_path = proj_root / "data_persistence" / "line_task_queue.json"
    data = _load_json(q_path, {"tasks": []})
    tasks = data.get("tasks") or []
    tid_u = str(task_id or "").strip().upper()
    for t in tasks:
        if isinstance(t, dict) and str(t.get("id") or "").upper() == tid_u:
            t["status"] = "DONE"
            t["completed_at_tpe"] = _now_tpe_str()
            _save_json_atomic(q_path, data)
            _rebuild_owner_inbox_md(proj_root, [x for x in tasks if isinstance(x, dict)])
            return True, f"✅ 已將任務 {tid_u} 標記為完成：{t.get('title', '')}"
    return False, f"⚠️ 找不到任務編號：{tid_u}"


_OWNER_INBOX_HEADER = (
    "# OWNER_INBOX — LINE 自然語言交辦收件匣\n\n"
    "> 由 LINE Bot 自動寫入並同步至 Google Drive。雲端 Gemini / 每日排程會讀取 `PENDING` 項目，"
    "拆解並產出沙盒驗證過的 `_staging/install_*.py` 補包，再透過 LINE `套用全部補包並重啟` 零 agy 額度落地。\n\n"
)


def _rebuild_owner_inbox_md(proj_root: Path, tasks: list[dict[str, Any]]) -> Path:
    inbox_path = proj_root / "OWNER_INBOX.md"
    parts = [_OWNER_INBOX_HEADER]
    for t in tasks:
        if not isinstance(t, dict):
            continue
        if str(t.get("status") or "").upper() != "PENDING":
            continue
        raw_text = str(t.get("title") or "").strip()
        roles, needs_doc = _infer_roles_and_needs_doc(raw_text)
        role_chain = " → ".join(roles)
        steps_md = "\n".join(f"  - [ ] {s}" for s in (t.get("steps") or []))
        doc_note = "（若需補官網文件/截圖將以 LINE 通知）" if needs_doc else ""
        parts.append(
            f"## [{t.get('id', '?')}] (PENDING | {t.get('category', 'GENERAL')} | 指派：{role_chain}) — {t.get('created_at_tpe', '')} UTC+8\n"
            f"- **原始交辦**：{raw_text}\n"
            f"- **拆解步驟**：{doc_note}\n"
            f"{steps_md}\n\n"
        )
    with _OWNER_INBOX_LOCK:
        atomic_write_text(inbox_path, "".join(parts), encoding="utf-8", normalize_lf=True)
    return inbox_path


def delete_line_task(proj_root: Path, task_id: str) -> tuple[bool, str]:
    q_path = proj_root / "data_persistence" / "line_task_queue.json"
    data = _load_json(q_path, {"next_id": 1, "tasks": []})
    tasks = [t for t in (data.get("tasks") or []) if isinstance(t, dict)]
    tid_u = str(task_id or "").strip().upper()
    removed = None
    kept: list[dict[str, Any]] = []
    for t in tasks:
        if str(t.get("id") or "").upper() == tid_u and removed is None:
            removed = t
        else:
            kept.append(t)
    if removed is None:
        return False, f"⚠️ 找不到任務編號：{tid_u}"
    data["tasks"] = kept
    _save_json_atomic(q_path, data)
    _rebuild_owner_inbox_md(proj_root, kept)
    return True, f"🗑️ 已刪除任務 {tid_u}：{removed.get('title', '')}"


def clear_all_line_tasks(proj_root: Path) -> tuple[bool, str]:
    q_path = proj_root / "data_persistence" / "line_task_queue.json"
    data = _load_json(q_path, {"next_id": 1, "tasks": []})
    old_cnt = len([t for t in (data.get("tasks") or []) if isinstance(t, dict)])
    data["tasks"] = []
    data["next_id"] = 1
    _save_json_atomic(q_path, data)
    _rebuild_owner_inbox_md(proj_root, [])
    return True, f"🗑️ 已清空全部交辦任務（共刪除 {old_cnt} 筆，已同步清空 OWNER_INBOX.md）。"


def handle_remote_ops_command(
    cmd: str,
    *,
    proj_root: Path,
    reply_token: str = "",
    user_id: str = "",
    replier: Callable[..., Any],
    pusher: Callable[..., Any],
    async_exec: bool = True,
) -> dict[str, Any] | None:
    """Handle P247 zero-agy-token LINE remote ops commands. Returns None if not matched."""
    low = cmd.lower()

    if cmd in ("補包清單", "列出補包", "查看補包") or low in ("patches", "list_patches"):
        msg = format_patch_list_message(proj_root)
        if reply_token:
            replier(reply_token, [msg])
        return {"ok": True, "action": "LIST_PATCHES", "message": msg}

    if (
        cmd in (
            "套用全部補包並重啟",
            "套用所有補包並重啟",
            "套用最新補包並重啟",
            "套用所有補包",
            "套用全部補包",
            "套用最新補包",
            "套用補包",
        )
        or cmd.startswith("套用補包 ")
        or low in ("apply_all", "apply_latest", "apply_all_restart")
        or low.startswith("apply ")
    ):
        arg = ""
        if cmd.startswith("套用補包 "):
            arg = cmd[len("套用補包 "):].strip()
        elif low.startswith("apply "):
            arg = cmd[len("apply "):].strip()

        if arg:
            single_target, err = resolve_whitelisted_installer(proj_root, arg)
            if err or single_target is None:
                msg = f"⚠️ {err}"
                if reply_token:
                    replier(reply_token, [msg])
                return {"ok": False, "action": "APPLY_PATCH_REJECTED", "error": err}
            targets = [single_target]
        else:
            _p369_tag = "P369_APPLY_ALL_AND_RESTART_CMD"
            _ = _p369_tag
            targets = resolve_all_whitelisted_installers(proj_root)
            if not targets:
                restarted = _trigger_auto_smooth_restart(proj_root, include_crypto=True)
                msg = (
                    "🔄 _staging 目前沒有待套用的新補包，已直接排程全套平滑重啟（BRAIN + LINE + Crypto），約 5 秒內完成載入。"
                    if restarted
                    else "📭 _staging 目前沒有待套用的新補包。"
                )
                if reply_token:
                    replier(reply_token, [msg])
                return {"ok": True, "action": "APPLY_PATCH_EMPTY_RESTART", "restart_scheduled": restarted, "message": msg}

        global _PATCH_RUN_ACTIVE
        with _PATCH_RUN_LOCK:
            if _PATCH_RUN_ACTIVE:
                msg = "⏳ 目前已有補包正在套用中，請稍候完成通知。"
                if reply_token:
                    replier(reply_token, [msg])
                return {"ok": False, "action": "APPLY_PATCH_BUSY"}
            _PATCH_RUN_ACTIVE = True

        reply_state: dict[str, Any] = {"used": False, "lock": threading.Lock()}
        progress_timer: threading.Timer | None = None
        try:
            if async_exec and reply_token:
                if len(targets) == 1:
                    slow_msg = f"⏳ 正在套用 _staging/{targets[0].name}（較耗時），完成後將自動平滑重啟..."
                else:
                    preview = " → ".join(t.name for t in targets[:5])
                    more = f" 等共 {len(targets)} 支" if len(targets) > 5 else f"（共 {len(targets)} 支）"
                    slow_msg = f"⏳ 正在依序套用所有補包：{preview}{more}，完成後將自動全套平滑重啟..."

                def _send_slow_progress() -> None:
                    with reply_state["lock"]:
                        if reply_state["used"]:
                            return
                        reply_state["used"] = True
                    try:
                        replier(reply_token, [slow_msg])
                    except Exception as _srm_exc:
                        _logger.debug("Suppressed %s at line_remote_ops.py:%d: %s", type(_srm_exc).__name__, 747, _srm_exc)

                try:
                    _raw_hold = float(os.getenv("LINE_REPLY_HOLD_SECONDS", "24") or "24")
                except (TypeError, ValueError):
                    _raw_hold = 24.0
                _p364_hold = max(10.0, min(52.0, _raw_hold))
                _p364_r = "P364_REPLY_HOLD_45S"
                _ = _p364_r
                progress_timer = threading.Timer(_p364_hold, _send_slow_progress)
                progress_timer.daemon = True
        except Exception:
            with _PATCH_RUN_LOCK:
                _PATCH_RUN_ACTIVE = False
            raise

        def _exec_and_push() -> dict[str, Any]:
            global _PATCH_RUN_ACTIVE
            try:
                results: list[dict[str, Any]] = []
                succeeded: list[dict[str, Any]] = []
                failed: list[dict[str, Any]] = []
                for t_path in targets:
                    res = run_whitelisted_installer(proj_root, t_path)
                    results.append(res)
                    if res.get("ok"):
                        succeeded.append(res)
                    else:
                        failed.append(res)

                lines: list[str] = []
                if len(results) == 1:
                    r0 = results[0]
                    if r0.get("ok"):
                        t_line = f"\n🧪 測試：{r0['test_summary']}" if r0.get("test_summary") else ""
                        d_line = f"\n🗑️ 已自動刪除 _staging/{r0['name']}" if r0.get("deleted_after_apply") else ""
                        gp = r0.get("git_push") if isinstance(r0.get("git_push"), dict) else {}
                        g_line = f"\n🚀 Git：{gp.get('summary')}" if gp.get("summary") else ""
                        lines.append(f"✅ 補包套用成功：{r0['name']}{t_line}{d_line}{g_line}")
                    else:
                        t_err = f"測試失敗：{r0['test_summary']}\n" if r0.get("test_summary") else ""
                        detail = r0.get("error") or r0.get("stderr") or r0.get("stdout") or "未知錯誤"
                        lines.append(f"❌ 補包套用失敗：{r0['name']}\n{t_err}{str(detail)[:400]}")
                else:
                    hdr = "✅" if not failed else ("⚠️" if succeeded else "❌")
                    lines.append(f"{hdr} 批次套用補包完成：成功 {len(succeeded)} / {len(results)} 支")
                    for r in results:
                        if r.get("ok"):
                            t_str = f" ({r['test_summary']})" if r.get("test_summary") else ""
                            lines.append(f"• ✅ {r['name']}{t_str}")
                        else:
                            t_err_b = f" [{r['test_summary']}]" if r.get("test_summary") else ""
                            detail = r.get("error") or r.get("stderr") or r.get("stdout") or "未知錯誤"
                            lines.append(f"• ❌ {r['name']}{t_err_b}：{str(detail)[:160]}")

                restart_scheduled = False
                if succeeded:
                    lines.append("\n🔄 正在自動排程全套平滑重啟（BRAIN + LINE + Crypto），約 5 秒內完成載入...")
                out_msg = "\n".join(lines)
                if progress_timer is not None:
                    progress_timer.cancel()
                delivery_mode = _deliver_reply_first(
                    out_msg,
                    reply_token=reply_token,
                    replier=replier,
                    pusher=pusher,
                    reply_state=reply_state,
                )
                if succeeded:
                    restart_scheduled = _trigger_auto_smooth_restart(proj_root, include_crypto=True)
                return {
                    "ok": len(failed) == 0 and len(succeeded) > 0,
                    "applied_count": len(succeeded),
                    "failed_count": len(failed),
                    "restart_scheduled": restart_scheduled,
                    "delivery_mode": delivery_mode,
                    "results": results,
                }
            finally:
                if progress_timer is not None:
                    progress_timer.cancel()
                with _PATCH_RUN_LOCK:
                    _PATCH_RUN_ACTIVE = False

        if async_exec:
            try:
                if progress_timer is not None:
                    progress_timer.start()
                threading.Thread(target=_exec_and_push, daemon=True).start()
            except Exception as exc:
                if progress_timer is not None:
                    progress_timer.cancel()
                with _PATCH_RUN_LOCK:
                    _PATCH_RUN_ACTIVE = False
                if reply_token:
                    replier(reply_token, [f"❌ 補包執行緒啟動失敗：{exc}"])
                return {"ok": False, "action": "APPLY_PATCH_FAILED", "error": str(exc)}
            return {
                "ok": True,
                "action": "APPLY_PATCH_DISPATCHED",
                "patches": [t.name for t in targets],
                "patch": targets[0].name,
            }
        res = _exec_and_push()
        return {"ok": bool(res.get("ok")), "action": "APPLY_PATCH_DONE", "result": res}

    if cmd in ("跑測試", "系統健檢") or low in ("pytest", "run_tests"):
        with _PATCH_RUN_LOCK:
            if _PATCH_RUN_ACTIVE:
                busy_msg = "⏳ 目前已有補包或測試任務正在執行中，請稍候再試。"
                if reply_token:
                    replier(reply_token, [busy_msg])
                return {"ok": False, "action": "RUN_TESTS_BUSY", "message": busy_msg}
            _PATCH_RUN_ACTIVE = True

        test_reply_state: dict[str, Any] = {"used": False, "lock": threading.Lock()}
        test_timer: threading.Timer | None = None
        if async_exec and reply_token:
            def _send_test_progress() -> None:
                with test_reply_state["lock"]:
                    if test_reply_state["used"]:
                        return
                    test_reply_state["used"] = True
                try:
                    replier(reply_token, ["🧪 單元測試執行中（較耗時），完成後將回報結果；若無推播額度可點「查結果」或傳「ok」免額度查看成功／失敗！"])
                except Exception as _srm_exc:
                    _logger.debug("Suppressed %s at line_remote_ops.py:%d: %s", type(_srm_exc).__name__, 847, _srm_exc)

            test_timer = threading.Timer(20.0, _send_test_progress)
            test_timer.daemon = True

        def _run_tests_and_push() -> dict[str, Any]:
            global _PATCH_RUN_ACTIVE
            try:
                import tempfile as _p444_tf
                _p444_rt = (os.getenv("QUANT_LOCAL_RUNTIME_DIR") or "").strip()
                _p444_cache_dir = str((Path(_p444_rt) / "pytest_cache") if _p444_rt else (Path(r"C:\quant_envs\runtime\pytest_cache") if os.name == "nt" else (Path(_p444_tf.gettempdir()) / "quant_pytest_cache")))
                tests_dir = proj_root / "tests"
                tfiles = sorted(tests_dir.glob("test_p[0-9]*.py"), key=lambda p: p.stat().st_mtime)[-15:] if tests_dir.exists() else []
                base_args = [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={_p444_cache_dir}", "-m", "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e", "-q"]
                args = [*base_args, *[str(f) for f in tfiles]] if tfiles else base_args
                proc = subprocess.run(args, cwd=str(proj_root), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
                tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-600:]
                ok = proc.returncode == 0
                msg = f"{'✅' if ok else '❌'} 系統健檢測試結束 (rc={proc.returncode})：\n{tail}"
                if test_timer is not None:
                    test_timer.cancel()
                mode = _deliver_reply_first(
                    msg,
                    reply_token=reply_token,
                    replier=replier,
                    pusher=pusher,
                    reply_state=test_reply_state,
                )
                return {"ok": ok, "returncode": proc.returncode, "delivery_mode": mode}
            except Exception as exc:
                if test_timer is not None:
                    test_timer.cancel()
                _deliver_reply_first(
                    f"❌ 系統健檢執行失敗：{exc}",
                    reply_token=reply_token,
                    replier=replier,
                    pusher=pusher,
                    reply_state=test_reply_state,
                )
                return {"ok": False, "error": str(exc)}
            finally:
                if test_timer is not None:
                    test_timer.cancel()
                with _PATCH_RUN_LOCK:
                    _PATCH_RUN_ACTIVE = False

        if async_exec:
            try:
                if test_timer is not None:
                    test_timer.start()
                threading.Thread(target=_run_tests_and_push, daemon=True).start()
            except Exception as exc:
                if test_timer is not None:
                    test_timer.cancel()
                with _PATCH_RUN_LOCK:
                    _PATCH_RUN_ACTIVE = False
                if reply_token:
                    replier(reply_token, [f"❌ 測試執行緒啟動失敗：{exc}"])
                return {"ok": False, "action": "RUN_TESTS_FAILED", "error": str(exc)}
            return {"ok": True, "action": "RUN_TESTS_DISPATCHED"}
        res = _run_tests_and_push()
        return {"ok": bool(res.get("ok")), "action": "RUN_TESTS_DONE", "result": res}

    if cmd in ("測試與推送", "測試並推送", "pytest與push", "pytest+push") or low in ("pytest_push", "test_push", "test_and_push", "pytest_and_push"):
        with _PATCH_RUN_LOCK:
            if _PATCH_RUN_ACTIVE:
                busy_msg = "⏳ 目前已有補包或測試推送任務正在執行中，請稍候再試。"
                if reply_token:
                    replier(reply_token, [busy_msg])
                return {"ok": False, "action": "PYTEST_PUSH_BUSY", "message": busy_msg}
            _PATCH_RUN_ACTIVE = True

        tp_reply_state: dict[str, Any] = {"used": False, "lock": threading.Lock()}
        tp_timer: threading.Timer | None = None
        if async_exec and reply_token:
            def _send_tp_progress() -> None:
                with tp_reply_state["lock"]:
                    if tp_reply_state["used"]:
                        return
                    tp_reply_state["used"] = True
                try:
                    replier(reply_token, ["🧪 正在執行 pytest 驗證，通過後將自動安全 git commit & push；完成後會回報結果！"])
                except Exception as _srm_exc:
                    _logger.debug("Suppressed %s at line_remote_ops.py:%d: %s", type(_srm_exc).__name__, 920, _srm_exc)

            tp_timer = threading.Timer(20.0, _send_tp_progress)
            tp_timer.daemon = True

        def _run_pytest_and_git_push() -> dict[str, Any]:
            global _PATCH_RUN_ACTIVE
            try:
                import tempfile as _p448_tf
                _p448_rt = (os.getenv("QUANT_LOCAL_RUNTIME_DIR") or "").strip()
                _p448_cache_dir = str((Path(_p448_rt) / "pytest_cache") if _p448_rt else (Path(r"C:\quant_envs\runtime\pytest_cache") if os.name == "nt" else (Path(_p448_tf.gettempdir()) / "quant_pytest_cache")))
                tests_dir = proj_root / "tests"
                tfiles = sorted(tests_dir.glob("test_p[0-9]*.py"), key=lambda p: p.stat().st_mtime)[-15:] if tests_dir.exists() else []
                base_args = [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={_p448_cache_dir}", "-m", "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e", "-q"]
                args = [*base_args, *[str(f) for f in tfiles]] if tfiles else base_args
                proc = subprocess.run(args, cwd=str(proj_root), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
                tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-500:]
                pytest_ok = proc.returncode == 0
                git_res: dict[str, Any] = {}
                if pytest_ok:
                    git_res = auto_git_commit_and_push(proj_root, "line_pytest_push")
                    g_ok = bool(git_res.get("ok")) or bool(git_res.get("skipped"))
                    g_sum = str(git_res.get("summary") or "完成")
                    hdr = "✅ 測試通過並完成 Git 推送" if g_ok else "⚠️ 測試通過但 Git 推送失敗"
                    msg = f"{hdr}\n🧪 pytest (rc=0)：\n{tail}\n🚀 Git：{g_sum}"
                    overall_ok = g_ok
                else:
                    msg = f"❌ pytest 失敗 (rc={proc.returncode})，已中止 git push：\n{tail}"
                    overall_ok = False
                if tp_timer is not None:
                    tp_timer.cancel()
                mode = _deliver_reply_first(
                    msg,
                    reply_token=reply_token,
                    replier=replier,
                    pusher=pusher,
                    reply_state=tp_reply_state,
                )
                return {
                    "ok": overall_ok,
                    "pytest_ok": pytest_ok,
                    "returncode": proc.returncode,
                    "git_push": git_res,
                    "delivery_mode": mode,
                }
            except Exception as exc:
                if tp_timer is not None:
                    tp_timer.cancel()
                _deliver_reply_first(
                    f"❌ 測試與推送執行異常：{exc}",
                    reply_token=reply_token,
                    replier=replier,
                    pusher=pusher,
                    reply_state=tp_reply_state,
                )
                return {"ok": False, "pytest_ok": False, "error": str(exc)}
            finally:
                if tp_timer is not None:
                    tp_timer.cancel()
                with _PATCH_RUN_LOCK:
                    _PATCH_RUN_ACTIVE = False

        if async_exec:
            try:
                if tp_timer is not None:
                    tp_timer.start()
                threading.Thread(target=_run_pytest_and_git_push, daemon=True).start()
            except Exception as exc:
                if tp_timer is not None:
                    tp_timer.cancel()
                with _PATCH_RUN_LOCK:
                    _PATCH_RUN_ACTIVE = False
                if reply_token:
                    replier(reply_token, [f"❌ 測試推送執行緒啟動失敗：{exc}"])
                return {"ok": False, "action": "PYTEST_AND_PUSH_FAILED", "error": str(exc)}
            return {"ok": True, "action": "PYTEST_AND_PUSH_DISPATCHED"}
        res = _run_pytest_and_git_push()
        return {"ok": bool(res.get("ok")), "action": "PYTEST_AND_PUSH_DONE", "result": res}

    if cmd.startswith("交辦 ") or cmd.startswith("任務 ") or low.startswith("todo "):
        body = cmd.split(" ", 1)[1].strip()
        if not body:
            msg = "⚠️ 請在「交辦」後方填寫任務內容，例如：交辦 幫我建立 BRAIN Lab Python Alpha 範本"
            if reply_token:
                replier(reply_token, [msg])
            return {"ok": False, "action": "TASK_EMPTY"}
        task = enqueue_line_task(proj_root, body, user_id=user_id)
        try:
            append_to_owner_inbox(proj_root, task, body)
        except TypeError:
            try:
                _q_data_ib = _load_json(proj_root / "data_persistence" / "line_task_queue.json", {"next_id": 1, "tasks": []})
                _all_tasks_ib = [t for t in (_q_data_ib.get("tasks") or []) if isinstance(t, dict)]
                _rebuild_owner_inbox_md(proj_root, _all_tasks_ib)
            except Exception as _ib2_exc:
                _logger.debug("OWNER_INBOX.md rebuild skipped: %s", _ib2_exc)
        except Exception as _ib_exc:
            _logger.debug("OWNER_INBOX.md sync skipped: %s", _ib_exc)
        steps_txt = "\n".join(f"  {i}. {s}" for i, s in enumerate(task["steps"], 1))
        msg = (
            f"📌 已收單並拆解任務 [{task['id']}]（{task['category']}）\n"
            f"內容：{task['title']}\n"
            f"拆解步驟：\n{steps_txt}\n\n"
            "已寫入雲端同步佇列 data_persistence/line_task_queue.json，後續補包就緒後可直接回覆「套用全部補包並重啟」執行。"
        )
        if reply_token:
            replier(reply_token, [msg])
        return {"ok": True, "action": "TASK_ENQUEUED", "task": task, "message": msg}

    if cmd in ("任務清單", "待辦", "交辦清單") or low in ("tasks", "todos"):
        msg = format_task_list_message(proj_root)
        if reply_token:
            replier(reply_token, [msg])
        return {"ok": True, "action": "LIST_TASKS", "message": msg}

    if cmd.startswith("完成任務 ") or low.startswith("done "):
        tid = cmd.split(" ", 1)[1].strip()
        ok, msg = complete_line_task(proj_root, tid)
        if reply_token:
            replier(reply_token, [msg])
        return {"ok": ok, "action": "COMPLETE_TASK", "message": msg}

    if cmd.startswith("刪除任務 ") or cmd.startswith("刪任務 ") or low.startswith("del ") or low.startswith("delete "):
        tid = cmd.split(" ", 1)[1].strip()
        ok, msg = delete_line_task(proj_root, tid)
        if reply_token:
            replier(reply_token, [msg])
        return {"ok": ok, "action": "DELETE_TASK", "message": msg}

    if cmd in ("清空任務", "清空任務清單", "刪除全部任務", "刪除所有任務", "清除任務") or low in ("clear tasks", "clear_tasks", "delete_all_tasks"):
        ok, msg = clear_all_line_tasks(proj_root)
        if reply_token:
            replier(reply_token, [msg])
        return {"ok": ok, "action": "CLEAR_TASKS", "message": msg}

    return None
def _infer_roles_and_needs_doc(raw_text: str) -> tuple[list[str], bool]:
    low = str(raw_text or "").lower()
    roles: list[str] = []
    if any(k in low for k in ("調查", "研究", "查", "superalpha", "brain lab", "python alpha", "論文", "知識庫", "文件", "help center")):
        roles.append("研究員")
    if any(k in low for k in ("調優", "sharpe", "fitness", "power pool", "送出", "挖礦", "換手", "相關")):
        roles.append("調優師")
    if any(k in low for k in ("實作", "程式", "升級", "補包", "修改", "修", "linebot", "line bot", "bot", "寫")):
        roles.append("工程師")
    if any(k in low for k in ("重啟", "告警", "登入", "persona", "排程", "測試", "健檢")):
        roles.append("運維")
    if not roles:
        roles = ["研究員", "工程師"]
    needs_doc = any(k in low for k in ("官網", "help center", "文件", "登入", "截圖", "superalpha", "lab"))
    return roles, needs_doc


def append_to_owner_inbox(proj_root: Path, task: dict[str, Any], raw_text: str) -> Path:
    """Append a structured Markdown work item into `<proj_root>/OWNER_INBOX.md` (strict LF)."""
    inbox_path = proj_root / "OWNER_INBOX.md"
    roles, needs_doc = _infer_roles_and_needs_doc(raw_text)
    role_chain = " → ".join(roles)
    header = (
        "# OWNER_INBOX — LINE 自然語言交辦收件匣\n\n"
        "> 由 LINE Bot 自動寫入並同步至 Google Drive。雲端 Gemini / 每日排程會讀取 `PENDING` 項目，"
        "拆解並產出沙盒驗證過的 `_staging/install_*.py` 補包，再透過 LINE `套用全部補包並重啟` 零 agy 額度落地。\n\n"
    )
    with _OWNER_INBOX_LOCK:
        existing = inbox_path.read_text(encoding="utf-8") if inbox_path.exists() else header
        if not existing.endswith("\n"):
            existing += "\n"
        steps_md = "\n".join(f"  - [ ] {s}" for s in (task.get("steps") or []))
        doc_note = "（若需補官網文件/截圖將以 LINE 通知）" if needs_doc else ""
        entry = (
            f"## [{task['id']}] ({task['status']} | {task['category']} | 指派：{role_chain}) — {task['created_at_tpe']} UTC+8\n"
            f"- **原始交辦**：{raw_text.strip()}\n"
            f"- **拆解步驟**：{doc_note}\n"
            f"{steps_md}\n\n"
        )
        atomic_write_text(inbox_path, existing + entry, encoding="utf-8", normalize_lf=True)
    return inbox_path


def capture_natural_language_inbox(
    cmd: str,
    *,
    proj_root: Path,
    reply_token: str = "",
    user_id: str = "",
    replier: Callable[..., Any],
) -> dict[str, Any] | None:
    """Capture any non-command natural-language message (>= 6 chars) directly into OWNER_INBOX.md."""
    body = " ".join(str(cmd or "").strip().split())
    if len(body) < 6:
        return None
    task = enqueue_line_task(proj_root, body, user_id=user_id)
    roles, needs_doc = _infer_roles_and_needs_doc(body)
    task["roles"] = roles
    append_to_owner_inbox(proj_root, task, body)
    role_str = "→".join(roles)
    hint = "（需要你補官網文件時會用 LINE 通知你）" if needs_doc else "（完成補包後會通知你直接回覆「套用全部補包並重啟」落地）"
    msg = f"📥 已收到！已記入 OWNER_INBOX.md（{task['id']}｜{role_str}），團隊會自動拆解處理{hint}。"
    if reply_token:
        replier(reply_token, [msg])
    return {"ok": True, "action": "OWNER_INBOX_CAPTURED", "task": task, "message": msg}
