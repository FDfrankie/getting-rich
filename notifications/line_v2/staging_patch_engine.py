from __future__ import annotations

import logging
import math
import os
import py_compile
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from notifications.line_v2.state_store import TAIPEI_TZ, LineStateStore

_logger = logging.getLogger(__name__)

VALID_PATCH_NAME_RE = re.compile(r"^install_[A-Za-z0-9_]+\.py$")
DEFAULT_CLOUD_STAGING_DIR = Path(r"G:\我的雲端硬碟\炒幣\_staging")

_P618_LINE_V2_STAGING_ENGINE = True


def default_staging_dirs(proj_root: Path, extra_dirs: Sequence[Path] | None = None) -> list[Path]:
    dirs: list[Path] = [Path(proj_root) / "_staging"]
    if extra_dirs is not None:
        for d in extra_dirs:
            dp = Path(d)
            if dp not in dirs:
                dirs.append(dp)
    elif os.name == "nt":
        env_cloud = (os.getenv("QUANT_CLOUD_STAGING_DIR") or "").strip()
        cloud_p = Path(env_cloud) if env_cloud else DEFAULT_CLOUD_STAGING_DIR
        try:
            if cloud_p.resolve() != (Path(proj_root) / "_staging").resolve() and cloud_p.exists():
                dirs.append(cloud_p)
        except OSError:
            if cloud_p.exists():
                dirs.append(cloud_p)
    return dirs


def patch_sort_key(name: str, mtime: float = 0.0) -> tuple[int, float, str]:
    m = re.search(r"install_(?:[a-z_]+_)?p(\d+)", str(name or ""), flags=re.IGNORECASE)
    pnum = int(m.group(1)) if m else 999999
    safe_mt = float(mtime) if (isinstance(mtime, (int, float)) and not isinstance(mtime, bool) and math.isfinite(float(mtime))) else 0.0
    return (pnum, safe_mt, str(name or ""))


def extract_target_rel_paths(installer_path: Path) -> list[str]:
    try:
        src = installer_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    found: set[str] = set()
    for m in re.findall(r'["\']([a-zA-Z0-9_]+/[a-zA-Z0-9_./-]+\.py)["\']', src):
        if not m.startswith("http"):
            found.add(m.replace("\\", "/"))
    for a, b in re.findall(r'Path\(["\']([^"\']+)["\']\)\s*/\s*["\']([^"\']+\.py)["\']', src):
        found.add(f"{a}/{b}".replace("\\", "/"))
    return sorted(found)


def scan_dual_staging(
    proj_root: Path,
    *,
    staging_dirs: Sequence[Path] | None = None,
    applied_map: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    dirs = default_staging_dirs(proj_root, staging_dirs)
    if applied_map is None:
        applied_map = LineStateStore(repo_root=proj_root).list_applied_patches()
    by_name: dict[str, dict[str, Any]] = {}
    for sd in dirs:
        try:
            sd_res = sd.resolve()
        except OSError:
            continue
        if not sd_res.exists() or not sd_res.is_dir():
            continue
        for entry in sd_res.iterdir():
            if not entry.is_file() or not VALID_PATCH_NAME_RE.match(entry.name):
                continue
            try:
                resolved = entry.resolve()
                if resolved.parent != sd_res:
                    continue
                st = resolved.stat()
            except OSError:
                continue
            rec = by_name.get(entry.name)
            if rec is None:
                applied_entry = applied_map.get(entry.name)
                applied_at = applied_entry.get("applied_at") if isinstance(applied_entry, dict) else None
                by_name[entry.name] = {
                    "name": entry.name,
                    "primary_path": resolved,
                    "all_paths": [resolved],
                    "size_kb": round(st.st_size / 1024.0, 1),
                    "mtime": float(st.st_mtime),
                    "mtime_str": datetime.fromtimestamp(st.st_mtime, tz=TAIPEI_TZ).strftime("%m-%d %H:%M"),
                    "applied_at": applied_at,
                }
            else:
                if resolved not in rec["all_paths"]:
                    rec["all_paths"].append(resolved)
                if float(st.st_mtime) > float(rec["mtime"]):
                    rec["primary_path"] = resolved
                    rec["mtime"] = float(st.st_mtime)
                    rec["mtime_str"] = datetime.fromtimestamp(st.st_mtime, tz=TAIPEI_TZ).strftime("%m-%d %H:%M")
    items = list(by_name.values())
    items.sort(key=lambda x: patch_sort_key(x["name"], x["mtime"]))
    return items


def resolve_safe_installer_path(filename: str, staging_dirs: Sequence[Path]) -> tuple[Path | None, str]:
    raw_name = str(filename or "").strip()
    clean_name = Path(raw_name).name
    if not clean_name or clean_name != raw_name or not VALID_PATCH_NAME_RE.match(clean_name):
        return None, f"REJECTED_INVALID_PATCH_NAME:{filename}"
    for sd in staging_dirs:
        try:
            sd_res = sd.resolve()
            cand = (sd_res / clean_name).resolve()
        except OSError:
            continue
        if cand.parent == sd_res and cand.is_file():
            return cand, ""
    return None, f"PATCH_NOT_FOUND:{clean_name}"


def _snapshot_targets(proj_root: Path, rel_paths: Sequence[str]) -> dict[str, bytes | None]:
    snap: dict[str, bytes | None] = {}
    root_res = proj_root.resolve()
    for rel in rel_paths:
        try:
            tp = (root_res / rel).resolve()
            if root_res not in tp.parents:
                continue
        except OSError:
            continue
        if tp.is_file():
            snap[rel] = tp.read_bytes()
        else:
            snap[rel] = None
    return snap


def _restore_snapshot(proj_root: Path, snap: dict[str, bytes | None]) -> list[str]:
    restored: list[str] = []
    root_res = proj_root.resolve()
    for rel, content in snap.items():
        tp = (root_res / rel).resolve()
        if root_res not in tp.parents:
            continue
        try:
            if content is None:
                if tp.exists():
                    tp.unlink()
                    restored.append(rel)
            else:
                tp.parent.mkdir(parents=True, exist_ok=True)
                tp.write_bytes(content)
                restored.append(rel)
        except OSError as exc:
            _logger.warning("rollback restore failed for %s: %s", rel, exc)
    return restored


def delete_patch_everywhere(
    patch_name: str,
    staging_dirs: Sequence[Path],
) -> list[str]:
    if not VALID_PATCH_NAME_RE.match(str(patch_name or "")):
        return []
    removed: list[str] = []
    for sd in staging_dirs:
        try:
            sd_res = sd.resolve()
            cand = (sd_res / patch_name).resolve()
        except OSError:
            continue
        if cand.parent == sd_res and cand.is_file() and cand.name.lower() != "readme.md":
            try:
                cand.unlink()
                removed.append(str(cand))
            except OSError as exc:
                _logger.warning("dual delete failed for %s: %s", cand, exc)
    return removed


def trigger_crypto_restart_flag(proj_root: Path, *, reason: str = "line_v2_patch") -> Path:
    flag_path = proj_root / "data_persistence" / "crypto_restart_request.flag"
    flag_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(TAIPEI_TZ).isoformat()
    flag_path.write_text(f"{ts} reason={reason}\n", encoding="utf-8", newline="\n")
    return flag_path


def run_chunked_git_stage(proj_root: Path, safe_paths: Sequence[str], *, timeout_sec: int = 60, max_chunk: int = 40, max_chars: int = 4000) -> tuple[bool, str]:
    chunk: list[str] = []
    chunk_chars = 0

    def _stage(batch: list[str]) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                ["git", "add", "--", *batch],
                cwd=str(proj_root),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except OSError:
            return subprocess.run(
                ["git", "-c", "core.longpaths=true", "add", "--pathspec-from-file=-"],
                cwd=str(proj_root),
                input="\n".join(batch) + "\n",
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )

    for sp in safe_paths:
        sp_len = len(sp) + 3
        if chunk and (len(chunk) >= max_chunk or chunk_chars + sp_len > max_chars):
            res = _stage(chunk)
            if res.returncode != 0:
                return False, (res.stderr or res.stdout or "").strip()[:200]
            chunk = []
            chunk_chars = 0
        chunk.append(sp)
        chunk_chars += sp_len
    if chunk:
        res = _stage(chunk)
        if res.returncode != 0:
            return False, (res.stderr or res.stdout or "").strip()[:200]
    return True, "ok"


def apply_patch_transactional(
    proj_root: Path,
    installer_path: Path,
    *,
    staging_dirs: Sequence[Path] | None = None,
    run_tests: bool = True,
    delete_after_apply: bool = True,
    trigger_sync_script: bool = False,
    request_crypto_restart: bool = False,
    timeout_sec: int = 120,
    subprocess_run: Any = None,
) -> dict[str, Any]:
    dirs = default_staging_dirs(proj_root, staging_dirs)
    runner = subprocess_run or subprocess.run
    if not VALID_PATCH_NAME_RE.match(installer_path.name):
        return {"ok": False, "name": installer_path.name, "error": "INVALID_PATCH_NAME"}
    if not installer_path.is_file():
        return {"ok": False, "name": installer_path.name, "error": "PATCH_NOT_FOUND"}

    rel_targets = extract_target_rel_paths(installer_path)
    snapshot = _snapshot_targets(proj_root, rel_targets)
    try:
        proc = runner(
            [sys.executable, "-B", str(installer_path), "--root", str(proj_root)],
            cwd=str(proj_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
    except Exception as exc:
        restored = _restore_snapshot(proj_root, snapshot)
        return {"ok": False, "name": installer_path.name, "error": str(exc), "rolled_back": restored}

    ok = proc.returncode == 0
    stdout_s = (proc.stdout or "").strip()[-900:]
    stderr_s = (proc.stderr or "").strip()[-500:]
    test_summary = ""
    if not ok:
        restored = _restore_snapshot(proj_root, snapshot)
        return {
            "ok": False,
            "name": installer_path.name,
            "returncode": proc.returncode,
            "stdout": stdout_s,
            "stderr": stderr_s,
            "rolled_back": restored,
        }

    compile_err = ""
    for rel in rel_targets:
        tp = proj_root / rel
        if tp.is_file() and tp.suffix == ".py":
            try:
                py_compile.compile(str(tp), doraise=True)
            except Exception as exc:
                compile_err = f"py_compile_failed:{rel}:{exc}"
                break
    if compile_err:
        restored = _restore_snapshot(proj_root, snapshot)
        return {
            "ok": False,
            "name": installer_path.name,
            "error": compile_err,
            "rolled_back": restored,
        }

    if run_tests:
        m_patch = re.match(r"^install_(p\d+)_", installer_path.name, re.IGNORECASE)
        if m_patch:
            ptag = m_patch.group(1).lower()
            tests_dir = proj_root / "tests"
            exact = tests_dir / f"test_{installer_path.stem[len('install_'):]}.py"
            matched = [exact] if exact.is_file() else (sorted(tests_dir.glob(f"test_{ptag}_*.py")) if tests_dir.is_dir() else [])
            if matched:
                cache_dir = Path(r"C:\quant_envs\runtime\pytest_cache") if os.name == "nt" else Path("/tmp/quant_pytest_cache")
                tproc = runner(
                    [sys.executable, "-B", "-m", "pytest", "-o", f"cache_dir={cache_dir}", "-q", *[str(t) for t in matched]],
                    cwd=str(proj_root),
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                t_lines = [ln.strip() for ln in (tproc.stdout or tproc.stderr or "").splitlines() if ln.strip()]
                test_summary = t_lines[-1] if t_lines else f"rc={tproc.returncode}"
                if tproc.returncode != 0:
                    restored = _restore_snapshot(proj_root, snapshot)
                    return {
                        "ok": False,
                        "name": installer_path.name,
                        "error": f"pytest_failed:{test_summary}",
                        "test_summary": test_summary,
                        "rolled_back": restored,
                    }

    LineStateStore(repo_root=proj_root).record_applied_patch(installer_path.name, ok=True, test_summary=test_summary)
    removed_paths = delete_patch_everywhere(installer_path.name, dirs) if delete_after_apply else []
    sync_ok = None
    if trigger_sync_script and os.name == "nt":
        sync_ps = Path(r"C:\quant\sync_crypto.ps1")
        if sync_ps.is_file():
            sproc = runner(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(sync_ps)],
                capture_output=True,
                text=True,
                timeout=90,
            )
            sync_ok = sproc.returncode == 0
    restart_flag = str(trigger_crypto_restart_flag(proj_root, reason=installer_path.name)) if request_crypto_restart else None
    return {
        "ok": True,
        "name": installer_path.name,
        "returncode": 0,
        "stdout": stdout_s,
        "stderr": stderr_s,
        "test_summary": test_summary,
        "removed_paths": removed_paths,
        "sync_ok": sync_ok,
        "restart_flag": restart_flag,
    }
