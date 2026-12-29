"""P559 tests: 64-bit ctypes signatures, single-instance lock, spool replay, and win_ocr_image.ps1 safety."""
from __future__ import annotations

import ast
import ctypes
from ctypes import wintypes
import io
import json
from pathlib import Path
import subprocess
import urllib.error
import urllib.request

import pytest

from scripts import labs_ocr_bridge as mod

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeFn:
    def __init__(self) -> None:
        self.argtypes = None
        self.restype = None


class _FakeLib:
    def __init__(self) -> None:
        self._fns: dict[str, _FakeFn] = {}

    def __getattr__(self, name: str) -> _FakeFn:
        if name not in self._fns:
            self._fns[name] = _FakeFn()
        return self._fns[name]


class _FakeResp:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *args) -> bool:
        return False


def test_ctypes_64bit_argtypes_and_restype_configured() -> None:
    user32 = _FakeLib()
    gdi32 = _FakeLib()
    cb_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM) if hasattr(ctypes, "WINFUNCTYPE") else ctypes.c_void_p

    mod._configure_user32_types(user32, cb_type)
    mod._configure_gdi32_types(gdi32)

    assert user32.IsWindowVisible.argtypes == [wintypes.HWND]
    assert user32.IsWindowVisible.restype is wintypes.BOOL
    assert user32.GetWindowTextLengthW.argtypes == [wintypes.HWND]
    assert user32.GetWindowTextLengthW.restype is ctypes.c_int
    assert user32.GetWindowTextW.argtypes == [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    assert user32.GetWindowTextW.restype is ctypes.c_int
    assert user32.IsIconic.argtypes == [wintypes.HWND]
    assert user32.IsIconic.restype is wintypes.BOOL
    assert user32.EnumWindows.argtypes == [cb_type, wintypes.LPARAM]
    assert user32.EnumWindows.restype is wintypes.BOOL
    assert user32.SetProcessDPIAware.argtypes == []
    assert user32.SetProcessDPIAware.restype is wintypes.BOOL
    assert user32.GetWindowRect.restype is wintypes.BOOL
    assert user32.GetWindowRect.argtypes[0] is wintypes.HWND
    assert user32.GetWindowDC.argtypes == [wintypes.HWND]
    assert user32.GetWindowDC.restype is wintypes.HDC
    assert user32.PrintWindow.argtypes == [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    assert user32.PrintWindow.restype is wintypes.BOOL
    assert user32.ReleaseDC.argtypes == [wintypes.HWND, wintypes.HDC]
    assert user32.ReleaseDC.restype is ctypes.c_int

    assert gdi32.CreateCompatibleDC.argtypes == [wintypes.HDC]
    assert gdi32.CreateCompatibleDC.restype is wintypes.HDC
    assert gdi32.CreateCompatibleBitmap.argtypes == [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    assert gdi32.CreateCompatibleBitmap.restype is wintypes.HBITMAP
    assert gdi32.SelectObject.argtypes == [wintypes.HDC, wintypes.HGDIOBJ]
    assert gdi32.SelectObject.restype is wintypes.HGDIOBJ
    assert gdi32.GetDIBits.argtypes == [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.UINT,
    ]
    assert gdi32.GetDIBits.restype is ctypes.c_int
    assert gdi32.DeleteObject.argtypes == [wintypes.HGDIOBJ]
    assert gdi32.DeleteObject.restype is wintypes.BOOL
    assert gdi32.DeleteDC.argtypes == [wintypes.HDC]
    assert gdi32.DeleteDC.restype is wintypes.BOOL


def test_labs_ocr_bridge_ast_uses_typed_win32_wrappers_and_hgdi_error() -> None:
    src = (REPO_ROOT / "scripts" / "labs_ocr_bridge.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    assert "_configure_user32_types" in fn_names
    assert "_configure_gdi32_types" in fn_names
    assert "acquire_single_instance_lock" in fn_names
    assert "release_single_instance_lock" in fn_names
    assert "replay_spooled_ingest" in fn_names
    assert "_HGDI_ERROR" in src
    assert "ctypes.windll.user32" not in src
    assert "ctypes.windll.gdi32" not in src


def test_single_instance_lock_blocks_duplicate_and_releases_cleanly(tmp_path: Path) -> None:
    lock_file = tmp_path / "labs_ocr_bridge.lock"
    fh1 = mod.acquire_single_instance_lock(lock_file)
    try:
        with pytest.raises(RuntimeError, match="Another labs_ocr_bridge instance"):
            mod.acquire_single_instance_lock(lock_file)
    finally:
        mod.release_single_instance_lock(fh1)

    fh2 = mod.acquire_single_instance_lock(lock_file)
    mod.release_single_instance_lock(fh2)
    fh3 = mod.acquire_single_instance_lock(lock_file)
    mod.release_single_instance_lock(fh3)


def test_post_recipes_retries_and_spools_then_drains_on_recovery(tmp_path: Path, monkeypatch) -> None:
    spool_file = tmp_path / "ocr_ingest_spool.jsonl"
    import threading as _th
    _main_tid = _th.get_ident()
    _orig_sleep = mod.time.sleep
    sleeps: list[float] = []
    monkeypatch.setattr(mod.time, "sleep", lambda s: sleeps.append(s) if _th.get_ident() == _main_tid else _orig_sleep(s))

    attempts = {"count": 0}

    def _always_fail(req, timeout=10.0):
        attempts["count"] += 1
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", _always_fail)
    recipes1 = [{"recipe": "F|wy=0.5,wc=0.5,wd=0.4,a=0.2", "sharpe": 2.1, "fitness": 1.6, "turnover": 0.2}]
    res_fail = mod.post_recipes_to_ingest(
        recipes1,
        ingest_url="http://127.0.0.1:8788/labs_ingest",
        retries=3,
        backoff_sec=0.05,
        spool_path=spool_file,
    )
    assert res_fail["ok"] is False
    assert res_fail["spooled"] is True
    assert res_fail["attempts"] == 4
    assert attempts["count"] == 4
    assert len(sleeps) == 3
    assert spool_file.exists()

    lines = [ln for ln in spool_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["recipes"] == recipes1

    sent_payloads: list[dict] = []

    def _succeed(req, timeout=10.0):
        sent_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp({"ok": True, "new_written": 1})

    monkeypatch.setattr(urllib.request, "urlopen", _succeed)
    recipes2 = [{"recipe": "P|ba=0.1,sa=0.2,wv=0.7", "sharpe": 2.5, "fitness": 1.9, "turnover": 0.18}]
    res_ok = mod.post_recipes_to_ingest(
        recipes2,
        ingest_url="http://127.0.0.1:8788/labs_ingest",
        retries=3,
        backoff_sec=0.05,
        spool_path=spool_file,
    )
    assert res_ok["ok"] is True
    assert res_ok["spool_replayed"] == 1
    assert res_ok["spool_remaining"] == 0
    assert not spool_file.exists()
    assert len(sent_payloads) == 2
    assert sent_payloads[0]["recipes"] == recipes2
    assert sent_payloads[1]["recipes"] == recipes1


def test_post_recipes_http_error_does_not_retry_or_spool(tmp_path: Path, monkeypatch) -> None:
    spool_file = tmp_path / "ocr_ingest_spool.jsonl"
    calls = {"count": 0}

    def _http_400(req, timeout=10.0):
        calls["count"] += 1
        raise urllib.error.HTTPError(
            req.full_url,
            400,
            "Bad Request",
            None,
            io.BytesIO(b"invalid json"),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _http_400)
    res = mod.post_recipes_to_ingest(
        [{"recipe": "F|wy=0.5,wc=0.5,wd=0.4,a=0.2"}],
        spool_path=spool_file,
    )
    assert res["ok"] is False
    assert res["status_code"] == 400
    assert calls["count"] == 1
    assert not spool_file.exists()


def test_replay_spool_partial_failure_keeps_fifo_and_drops_corrupt(tmp_path: Path, monkeypatch) -> None:
    spool_file = tmp_path / "ocr_ingest_spool.jsonl"
    e1 = json.dumps({"ingest_url": "http://127.0.0.1:8788/labs_ingest", "recipes": [{"recipe": "R1"}]})
    e2 = json.dumps({"ingest_url": "http://127.0.0.1:8788/labs_ingest", "recipes": [{"recipe": "R2"}]})
    e3 = json.dumps({"ingest_url": "http://127.0.0.1:8788/labs_ingest", "recipes": [{"recipe": "R3"}]})
    spool_file.write_text("\n".join(["{bad json", e1, e2, e3]) + "\n", encoding="utf-8", newline="\n")

    seen: list[str] = []

    def _fail_on_second(req, timeout=10.0):
        data = json.loads(req.data.decode("utf-8"))
        name = data["recipes"][0]["recipe"]
        seen.append(name)
        if name == "R2":
            raise TimeoutError("timed out")
        return _FakeResp({"ok": True})

    monkeypatch.setattr(urllib.request, "urlopen", _fail_on_second)
    rp = mod.replay_spooled_ingest(spool_path=spool_file)
    assert rp["replayed"] == 1
    assert rp["dropped"] == 1
    assert rp["remaining"] == 2
    assert rp["drained"] is False
    assert seen == ["R1", "R2"]

    left = [json.loads(ln)["recipes"][0]["recipe"] for ln in spool_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert left == ["R2", "R3"]


def test_win_ocr_image_ps1_static_invariants_and_ast_parse() -> None:
    ps1_path = REPO_ROOT / "scripts" / "win_ocr_image.ps1"
    raw = ps1_path.read_text(encoding="utf-8")
    assert "Wait(-1)" not in raw
    assert "Wait(25000)" in raw
    assert "throw" in raw

    finally_idx = raw.index("finally")
    finally_block = raw[finally_idx:]
    assert "$bitmap.Dispose()" in finally_block
    assert "$decoder.Dispose()" in finally_block
    assert "$stream.Dispose()" in finally_block
    assert "[System.IDisposable]" in finally_block

    ps_cmd = (
        "$tokens = $null; $errors = $null; "
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{str(ps1_path)}', [ref]$tokens, [ref]$errors); "
        "Write-Output $errors.Count"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "0", f"ParseErrors={proc.stdout.strip()} {proc.stderr}"
