"""
notifications/line_remote_ops.py (P247)
Zero-agy-token remote operations & structured task decomposition for LINE Bot.

Security invariants:
- Strictly forbids arbitrary shell execution.
- Only allows running whitelisted `_staging/install_[a-zA-Z0-9_]+.py` scripts with `--root <proj_root>`.
- Never modifies `.env`, SQLite DBs, `BRAIN_AUTO_SUBMIT_ENABLED`, or `live_order_entry_approved`.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from quant_core.io_utils import atomic_write_json

TAIPEI_TZ = timezone(timedelta(hours=8))
_VALID_PATCH_NAME_RE = re.compile(r"^install_[A-Za-z0-9_]+\.py$")
_PATCH_RUN_LOCK = threading.Lock()
_PATCH_RUN_ACTIVE = False


def _now_tpe_str() -> str:
    return datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _load_json(path: Path, default: Any) -> Any:
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def _save_json_atomic(path: Path, payload: Any) -> None:
    atomic_write_json(path, payload, indent=2, ensure_ascii=False, allow_nan=False)


def list_staging_installers(proj_root: Path, *, limit: int = 10) -> list[dict[str, Any]]:
    staging_dir = (proj_root / "_staging").resolve()
    if not staging_dir.exists() or not staging_dir.is_dir():
        return []
    applied_log = _load_json(proj_root / "data_persistence" / "line_applied_patches.json", {})
    applied_map = applied_log.get("applied", {}) if isinstance(applied_log, dict) else {}
    items: list[dict[str, Any]] = []
    for p in staging_dir.iterdir():
        if not p.is_file() or not _VALID_PATCH_NAME_RE.match(p.name):
            continue
        st = p.stat()
        mtime_str = datetime.fromtimestamp(st.st_mtime, tz=TAIPEI_TZ).strftime("%m-%d %H:%M")
        items.append(
            {
                "name": p.name,
                "size_kb": round(st.st_size / 1024.0, 1),
                "mtime": st.st_mtime,
                "mtime_str": mtime_str,
                "applied_at": (applied_map.get(p.name) or {}).get("applied_at"),
            }
        )
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items[: max(1, int(limit))]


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


def format_patch_list_message(proj_root: Path) -> str:
    items = list_staging_installers(proj_root, limit=10)
    if not items:
        return "📦 _staging 目前沒有 install_*.py 補包。"
    lines = ["📦 _staging 可套用補包（最新 10 筆）："]
    for idx, it in enumerate(items, 1):
        tag = f" ✅({it['applied_at'][5:16]})" if it.get("applied_at") else " 🆕"
        lines.append(f"{idx}. {it['name']} ({it['mtime_str']}, {it['size_kb']}KB){tag}")
    lines.append("\n回覆「套用最新補包」或「套用補包 <檔名>」即可零 agy 額度遠端套用。")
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
        name = Path(p_raw).name.lower()
        if (
            name == ".env"
            or name.startswith(".env.")
            or p_low.endswith((".db", ".sqlite", ".sqlite3", ".db-wal", ".db-shm"))
            or p_low.startswith("_staging/")
            or p_low.startswith("_staging\\")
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

        _git("add", "--", *safe_paths)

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
                cur_next = int(reg.get("next_patch_id") or 0)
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


def run_whitelisted_installer(
    proj_root: Path,
    target_path: Path,
    *,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    primary_flag = _resolve_installer_root_flag(target_path)
    alt_flag = "--repo-root" if primary_flag == "--root" else "--root"
    candidate_cmds = [
        [sys.executable, str(target_path), primary_flag, str(proj_root)],
        [sys.executable, str(target_path), alt_flag, str(proj_root)],
        [sys.executable, str(target_path)],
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
            if "unrecognized arguments:" not in stderr_s:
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
        matched_tests = sorted(tests_dir.glob(f"test_{ptag}_*.py")) if tests_dir.exists() else []
        if matched_tests:
            try:
                tproc = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", *[str(t) for t in matched_tests]],
                    cwd=str(proj_root),
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                test_summary = (tproc.stdout or tproc.stderr or "").strip().splitlines()[-1] if (tproc.stdout or tproc.stderr) else f"rc={tproc.returncode}"
                if tproc.returncode != 0:
                    ok = False
            except Exception as texc:
                test_summary = f"pytest_err:{texc}"

    _sync_patch_registries(proj_root, target_path.name, ok=ok, test_summary=test_summary)

    deleted_after_apply = False
    if ok:
        try:
            if target_path.exists():
                target_path.unlink()
                deleted_after_apply = True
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
            "透過 LINE 回覆「套用最新補包」零 agy 額度落地",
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
    "拆解並產出沙盒驗證過的 `_staging/install_*.py` 補包，再透過 LINE `套用最新補包` 零 agy 額度落地。\n\n"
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
    inbox_path.write_text("".join(parts), encoding="utf-8", newline="\n")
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
        cmd in ("套用最新補包", "套用補包")
        or cmd.startswith("套用補包 ")
        or low == "apply_latest"
        or low.startswith("apply ")
    ):
        arg = ""
        if cmd.startswith("套用補包 "):
            arg = cmd[len("套用補包 "):].strip()
        elif low.startswith("apply "):
            arg = cmd[len("apply "):].strip()
        target, err = resolve_whitelisted_installer(proj_root, arg or None)
        if err or target is None:
            msg = f"⚠️ {err}"
            if reply_token:
                replier(reply_token, [msg])
            return {"ok": False, "action": "APPLY_PATCH_REJECTED", "error": err}

        global _PATCH_RUN_ACTIVE
        with _PATCH_RUN_LOCK:
            if _PATCH_RUN_ACTIVE:
                msg = "⏳ 目前已有補包正在套用中，請稍候完成通知。"
                if reply_token:
                    replier(reply_token, [msg])
                return {"ok": False, "action": "APPLY_PATCH_BUSY"}
            _PATCH_RUN_ACTIVE = True

        def _exec_and_push() -> dict[str, Any]:
            global _PATCH_RUN_ACTIVE
            try:
                res = run_whitelisted_installer(proj_root, target)
                if res.get("ok"):
                    t_line = f"\n🧪 測試：{res['test_summary']}" if res.get("test_summary") else ""
                    d_line = f"\n🗑️ 已自動刪除 _staging/{res['name']}" if res.get("deleted_after_apply") else ""
                    gp = res.get("git_push") if isinstance(res.get("git_push"), dict) else {}
                    g_line = f"\n🚀 Git：{gp.get('summary')}" if gp.get("summary") else ""
                    out_msg = (
                        f"✅ 補包套用成功：{res['name']}{t_line}{d_line}{g_line}\n"
                        "如需讓挖礦排程載入新程式，請回覆「平滑重啟」。"
                    )
                else:
                    t_err = f"測試失敗：{res['test_summary']}\n" if res.get("test_summary") else ""
                    detail = res.get("error") or res.get("stderr") or res.get("stdout") or "未知錯誤"
                    out_msg = f"❌ 補包套用失敗：{res['name']}\n{t_err}{str(detail)[:400]}"
                pusher(out_msg)
                return res
            finally:
                with _PATCH_RUN_LOCK:
                    _PATCH_RUN_ACTIVE = False

        if reply_token:
            replier(reply_token, [f"⏳ 開始套用 _staging/{target.name}（零 agy 額度），完成後立即推播結果..."])
        if async_exec:
            threading.Thread(target=_exec_and_push, daemon=True).start()
            return {"ok": True, "action": "APPLY_PATCH_DISPATCHED", "patch": target.name}
        res = _exec_and_push()
        return {"ok": bool(res.get("ok")), "action": "APPLY_PATCH_DONE", "result": res}

    if cmd in ("跑測試", "系統健檢") or low in ("pytest", "health", "run_tests"):
        def _run_tests_and_push() -> dict[str, Any]:
            tests_dir = proj_root / "tests"
            tfiles = sorted(tests_dir.glob("test_p2*.py")) if tests_dir.exists() else []
            args = [sys.executable, "-m", "pytest", "-q", *[str(f) for f in tfiles]] if tfiles else [sys.executable, "-m", "pytest", "-q"]
            try:
                proc = subprocess.run(args, cwd=str(proj_root), capture_output=True, text=True, timeout=120)
                tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-600:]
                ok = proc.returncode == 0
                pusher(f"{'✅' if ok else '❌'} 系統健檢測試結束 (rc={proc.returncode})：\n{tail}")
                return {"ok": ok, "returncode": proc.returncode}
            except Exception as exc:
                pusher(f"❌ 系統健檢執行失敗：{exc}")
                return {"ok": False, "error": str(exc)}

        if reply_token:
            replier(reply_token, ["🧪 正在背景執行單元測試，完成後推播結果..."])
        if async_exec:
            threading.Thread(target=_run_tests_and_push, daemon=True).start()
            return {"ok": True, "action": "RUN_TESTS_DISPATCHED"}
        res = _run_tests_and_push()
        return {"ok": bool(res.get("ok")), "action": "RUN_TESTS_DONE", "result": res}

    if cmd.startswith("交辦 ") or cmd.startswith("任務 ") or low.startswith("todo "):
        body = cmd.split(" ", 1)[1].strip()
        if not body:
            msg = "⚠️ 請在「交辦」後方填寫任務內容，例如：交辦 幫我建立 BRAIN Lab Python Alpha 範本"
            if reply_token:
                replier(reply_token, [msg])
            return {"ok": False, "action": "TASK_EMPTY"}
        task = enqueue_line_task(proj_root, body, user_id=user_id)
        steps_txt = "\n".join(f"  {i}. {s}" for i, s in enumerate(task["steps"], 1))
        msg = (
            f"📌 已收單並拆解任務 [{task['id']}]（{task['category']}）\n"
            f"內容：{task['title']}\n"
            f"拆解步驟：\n{steps_txt}\n\n"
            "已寫入雲端同步佇列 data_persistence/line_task_queue.json，後續補包就緒後可直接回覆「套用最新補包」執行。"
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
        "拆解並產出沙盒驗證過的 `_staging/install_*.py` 補包，再透過 LINE `套用最新補包` 零 agy 額度落地。\n\n"
    )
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
    inbox_path.write_text(existing + entry, encoding="utf-8", newline="\n")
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
    hint = "（需要你補官網文件時會用 LINE 通知你）" if needs_doc else "（完成補包後會通知你直接回覆「套用最新補包」落地）"
    msg = f"📥 已收到！已記入 OWNER_INBOX.md（{task['id']}｜{role_str}），團隊會自動拆解處理{hint}。"
    if reply_token:
        replier(reply_token, [msg])
    return {"ok": True, "action": "OWNER_INBOX_CAPTURED", "task": task, "message": msg}
