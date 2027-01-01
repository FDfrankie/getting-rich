#!/usr/bin/env python3
"""
scripts/labs_ocr_bridge.py (P266)
Autonomous Windows-native OCR bridge for Amazon DCV BRAIN Labs.
- Supports Big-Font Punctuation-Free Checksum Protocol:
    LABS F <sh*100> <fit*100> <tvr*1000> <wy*100> <wc*100> <wd*100> <a*100> C<sum%97>
    LABS P <sh*100> <fit*100> <tvr*1000> <ba*100> <sa*100> <wv*100> C<sum%97>
    LABS A <sh*100> <fit*100> <tvr*1000> <wd*100> <ws*100> <a*100> C<sum%97>
  with automatic O/o->0, I/l->1 digit repair and strict mod-97 checksum verification.
- Keeps full backward compatibility with legacy `S=... F=... T=... | F|...` lines.
- Tries Win32 PrintWindow first; automatically falls back to DWM desktop ImageGrab in the same cycle.
"""
from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import argparse
import ctypes
from ctypes import wintypes
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at labs_ocr_bridge.py:%d: %s", type(_srm_exc).__name__, 37, _srm_exc)

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DEFAULT_WINDOW_KEYWORDS = (
    "worldquant brain",
    "brain labs",
    "jupyterlab",
    ".ipynb",
    "sagemaker",
    "worldquantbrain",
)

DEFAULT_EXCLUDE_KEYWORDS = (
    "gemini",
    "chatgpt",
    "powershell",
    "antigravity",
)

_OCR_LINE_RE = re.compile(
    r"S\s*=\s*(?P<sh>[+-]?\d+(?:\.\d+)?)\s+"
    r"F\s*=\s*(?P<fit>[+-]?\d+(?:\.\d+)?)\s+"
    r"T\s*=\s*(?P<tvr>[+-]?\d+(?:\.\d+)?)\s*"
    r"[|Il1¦!/]?\s*"
    r"(?P<fam>[FAPSDVGKQMRBTLE])\s*[|Il1¦!/]?\s*"
    r"(?P<params>(?:[a-zA-Z]{1,4}\s*=\s*[+-]?\d+(?:\.\d+)?(?:\s*,\s*)?){2,})"
)
_KV_PAIR_RE = re.compile(r"([a-zA-Z]{1,4})\s*=\s*([+-]?\d+(?:\.\d+)?)")
_VALID_KEYS = {
    "F": ("wy", "wc", "wd", "a"),
    "A": ("wd", "ws", "a"),
    "P": ("ba", "sa", "wv"),
    "S": ("win", "a", "dir"),
    "D": ("win", "a", "dir"),
    "V": ("win", "a", "dir"),
    "G": ("wg", "wv", "a"),
    "K": ("win", "a", "dir"),
    "Q": ("wq", "win", "a"),
    "M": ("wl", "wr", "a"),
    "R": ("sub", "a", "dir"),
    "B": ("f1", "f2", "wb", "a"),
    "T": ("win", "a", "dir"),
    "L": ("win", "a", "dir"),
    "E": ("win", "a", "dir"),
}

_BIGFONT_RE = re.compile(
    r"\b(?:LABS|LA8S|L4BS|1ABS)\s+(?P<fam>[FAPSDVGKQMRBTLE])\s+(?P<body>[0-9OoIlQDØøθ|\s]{8,96}?)\s+[Cc]\s*(?P<chk>[0-9OoIlQDØøθ]{2})\b"
)

_DIGIT_FIX = str.maketrans({
    "O": "0",
    "o": "0",
    "Q": "0",
    "D": "0",
    "Ø": "0",
    "ø": "0",
    "θ": "0",
    "I": "1",
    "l": "1",
    "|": "1",
})

_PUNCT_TRANSLATE = str.maketrans({
    "·": ".",
    "•": ".",
    "。": ".",
    "‧": ".",
    "∙": ".",
    "，": ",",
    "＝": "=",
    "＋": "+",
    "－": "-",
    "—": "-",
    "–": "-",
    "｜": "|",
    "丨": "|",
    "¦": "|",
})


def _fmt_dec(val_int: int) -> str:
    return f"{val_int / 100.0:.2f}".rstrip("0").rstrip(".") or "0"


def parse_bigfont_checksum_line(raw_line: str) -> dict[str, Any] | None:
    """Parse `LABS <F|P|A> <ints...> C<mod97>` with OCR digit repair & strict checksum."""
    m = _BIGFONT_RE.search(str(raw_line or ""))
    if not m:
        return None
    fam = m.group("fam").upper()
    keys = _VALID_KEYS.get(fam)
    if not keys:
        return None
    raw_tokens = m.group("body").translate(_DIGIT_FIX).split()
    expected_len = 3 + len(keys)
    if len(raw_tokens) not in (expected_len, expected_len + 1):
        return None
    try:
        nums = [int(tok) for tok in raw_tokens]
        chk = int(m.group("chk").translate(_DIGIT_FIX))
    except ValueError:
        return None
    if (sum(nums) % 97) != chk:
        return None
    sh = round(nums[0] / 100.0, 2)
    fit = round(nums[1] / 100.0, 2)
    tvr = round(nums[2] / 1000.0, 3)
    has_mode = len(nums) == 4 + len(keys)
    mode_suffix = f",m={nums[-1]}" if has_mode else ""
    if fam == "B":
        params = f"f1={nums[3]},f2={nums[4]},wb={_fmt_dec(nums[5])},a={_fmt_dec(nums[6])}{mode_suffix}"
    elif fam in ("S", "D", "V", "K", "T", "L", "E"):
        params = f"win={nums[3]},a={_fmt_dec(nums[4])},dir={nums[5]}{mode_suffix}"
    elif fam == "Q":
        params = f"wq={_fmt_dec(nums[3])},win={nums[4]},a={_fmt_dec(nums[5])}{mode_suffix}"
    elif fam == "M":
        params = f"wl={nums[3]},wr={_fmt_dec(nums[4])},a={_fmt_dec(nums[5])}{mode_suffix}"
    elif fam == "R":
        params = f"sub={nums[3]},a={_fmt_dec(nums[4])},dir={nums[5]}{mode_suffix}"
    else:
        params = ",".join(f"{k}={_fmt_dec(nums[3 + i])}" for i, k in enumerate(keys)) + mode_suffix
    return {
        "recipe": f"{fam}|{params}",
        "sharpe": sh,
        "fitness": fit,
        "turnover": tvr,
    }


def normalize_ocr_line(raw_line: str) -> str:
    """Clean Windows OCR punctuation & Chinese-locale spacing quirks."""
    s = str(raw_line or "").translate(_PUNCT_TRANSLATE).strip()
    if not s:
        return ""
    s = re.sub(r"([+-])\s+(\d)", r"\1\2", s)
    s = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", s)
    s = re.sub(r"\s*=\s*", "=", s)
    s = re.sub(r"\s*,\s*", ",", s)
    s = re.sub(r"\s+", " ", s)
    return s


def parse_ocr_leaderboard_text(raw_text: str) -> list[dict[str, Any]]:
    """Parse Big-Font Checksum lines first (incl. cross-line stitch fallback), then legacy OCR lines."""
    out: list[dict[str, Any]] = []
    seen_recipes: set[str] = set()
    raw_lines = [ln for ln in str(raw_text or "").splitlines() if ln.strip()]
    candidate_lines: list[str] = list(raw_lines)
    for idx in range(len(raw_lines) - 1):
        pair_line = f"{raw_lines[idx].strip()} {raw_lines[idx + 1].strip()}"
        if any(tag in pair_line for tag in ("LABS", "LA8S", "L4BS", "1ABS")):
            candidate_lines.append(pair_line)
    for raw_line in candidate_lines:
        item = parse_bigfont_checksum_line(raw_line)
        if item is not None:
            if item["recipe"] not in seen_recipes:
                seen_recipes.add(item["recipe"])
                out.append(item)
            continue

        line = normalize_ocr_line(raw_line)
        if not line:
            continue
        m = _OCR_LINE_RE.search(line)
        if not m:
            continue
        fam = m.group("fam").upper()
        allowed = _VALID_KEYS.get(fam, ())
        kv: dict[str, str] = {}
        for k, v in _KV_PAIR_RE.findall(m.group("params")):
            kl = k.lower()
            if kl in allowed:
                kv[kl] = v
        if len(kv) < 2:
            continue
        ordered_params = ",".join(f"{k}={kv[k]}" for k in allowed if k in kv)
        recipe = f"{fam}|{ordered_params}"
        if recipe in seen_recipes:
            continue
        seen_recipes.add(recipe)
        import math as _ocr_math
        _ocr_parse_guard = "P659_OCR_PARSE_FINITE_GUARD"
        _ = _ocr_parse_guard
        try:
            sh = float(m.group("sh"))
            fit = float(m.group("fit"))
            tvr = float(m.group("tvr"))
        except ValueError:
            continue
        if not (_ocr_math.isfinite(sh) and _ocr_math.isfinite(fit) and _ocr_math.isfinite(tvr)) or tvr < 0.0:
            continue
        out.append({
            "recipe": recipe,
            "sharpe": sh,
            "fitness": fit,
            "turnover": tvr,
        })
    return out


def match_window_title(
    title: str,
    keywords: tuple[str, ...] = DEFAULT_WINDOW_KEYWORDS,
    exclude_keywords: tuple[str, ...] = DEFAULT_EXCLUDE_KEYWORDS,
) -> bool:
    low = str(title or "").lower()
    if any(ex.lower() in low for ex in exclude_keywords if ex):
        return False
    return any(k.lower() in low for k in keywords if k)


_HGDI_ERROR = ctypes.c_void_p(-1).value


def _configure_user32_types(user32: Any, wnd_enum_proc: Any | None = None) -> Any:
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    if wnd_enum_proc is not None:
        user32.EnumWindows.argtypes = [wnd_enum_proc, wintypes.LPARAM]
    else:
        user32.EnumWindows.argtypes = [ctypes.c_void_p, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.SetProcessDPIAware.argtypes = []
    user32.SetProcessDPIAware.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetWindowDC.argtypes = [wintypes.HWND]
    user32.GetWindowDC.restype = wintypes.HDC
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    return user32


def _configure_gdi32_types(gdi32: Any) -> Any:
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.GetDIBits.argtypes = [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    return gdi32


def _is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=str(path), prefix=".labs_ocr_probe_", delete=True):
            return True
    except OSError:
        return False


def _resolve_state_dir() -> Path:
    candidates: list[Path] = []
    env_state = os.getenv("QUANT_LOCAL_STATE_DIR", "").strip()
    if env_state:
        candidates.append(Path(env_state))
    if os.name == "nt":
        candidates.append(Path(r"C:\quant_envs\state"))
    env_rt = os.getenv("QUANT_LOCAL_RUNTIME_DIR", "").strip()
    if env_rt:
        candidates.append(Path(env_rt))
    if os.name == "nt":
        candidates.append(Path(r"C:\quant_envs\runtime"))
    candidates.append(BASE_DIR / "data_persistence")
    candidates.append(Path(tempfile.gettempdir()) / "labs_ocr_state")
    for cand in candidates:
        if _is_dir_writable(cand):
            return cand
    return Path(tempfile.gettempdir())


def _resolve_spool_path(spool_path: str | Path | None = None) -> Path:
    if spool_path is not None:
        return Path(spool_path)
    return _resolve_state_dir() / "ocr_ingest_spool.jsonl"


def _resolve_lock_path(lock_path: str | Path | None = None) -> Path:
    if lock_path is not None:
        return Path(lock_path)
    return _resolve_state_dir() / "labs_ocr_bridge.lock"


def acquire_single_instance_lock(lock_path: str | Path | None = None) -> Any:
    """Acquire an exclusive non-blocking OS file lock (msvcrt.locking / fcntl.flock)."""
    lp = _resolve_lock_path(lock_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lp, "a+", encoding="utf-8")
    try:
        fh.seek(0)
        if fh.read(1) == "":
            fh.write(" ")
            fh.flush()
        fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        return fh
    except Exception as exc:
        try:
            fh.close()
        except Exception as _close_exc:
            _logger.debug("Lock handle close failed: %s", _close_exc)
        raise RuntimeError(f"Another labs_ocr_bridge instance holds lock {lp}: {exc}") from exc


def release_single_instance_lock(lock_fh: Any) -> None:
    """Release OS file lock acquired by acquire_single_instance_lock."""
    if lock_fh is None:
        return
    lp_name = getattr(lock_fh, "name", None)
    try:
        lock_fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    except Exception as exc:
        _logger.debug("Lock release warning: %s", exc)
    finally:
        try:
            lock_fh.close()
        except Exception as exc:
            _logger.debug("Lock close warning: %s", exc)


def list_visible_windows() -> list[tuple[int, str, bool]]:
    """Return list of (hwnd, title, is_minimized) on Windows; empty list on non-Windows."""
    if os.name != "nt":
        return []
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32 = _configure_user32_types(ctypes.WinDLL("user32", use_last_error=True), WNDENUMPROC)
    results: list[tuple[int, str, bool]] = []

    def _cb(hwnd, _lparam):
        if not hwnd:
            return True
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if title:
            results.append((int(hwnd), title, bool(user32.IsIconic(hwnd))))
        return True

    user32.EnumWindows(WNDENUMPROC(_cb), 0)
    return results


def find_labs_window(
    keywords: tuple[str, ...] = DEFAULT_WINDOW_KEYWORDS,
    exclude_keywords: tuple[str, ...] = DEFAULT_EXCLUDE_KEYWORDS,
) -> tuple[int | None, str, bool]:
    """Find best matching (hwnd, title, is_minimized) for BRAIN Labs browser window."""
    for hwnd, title, minimized in list_visible_windows():
        if match_window_title(title, keywords, exclude_keywords):
            return hwnd, title, minimized
    return None, "", False


def _prepare_image_for_ocr(img: Any, *, upscale: float = 2.0, max_width: int = 4400) -> Any:
    """Upscale UI text 2x via LANCZOS for much higher Windows OCR accuracy."""
    from PIL import Image, ImageEnhance

    w, h = img.size
    if upscale > 1.0 and w > 0 and h > 0:
        scale = min(float(upscale), max_width / float(w))
        if scale > 1.05:
            resampling = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
            img = img.resize((int(round(w * scale)), int(round(h * scale))), resampling)
    try:
        img = ImageEnhance.Contrast(img).enhance(1.15)
    except Exception as _srm_exc:
        _logger.debug("Suppressed %s at labs_ocr_bridge.py:%d: %s", type(_srm_exc).__name__, 296, _srm_exc)
    return img


def capture_hwnd_printwindow(hwnd: int, out_path: Path) -> bool:
    """Capture a specific Windows HWND (even when occluded behind other windows) via PrintWindow."""
    if os.name != "nt":
        return False
    from PIL import Image

    user32 = _configure_user32_types(ctypes.WinDLL("user32", use_last_error=True))
    gdi32 = _configure_gdi32_types(ctypes.WinDLL("gdi32", use_last_error=True))
    try:
        user32.SetProcessDPIAware()
    except Exception as _srm_exc:
        _logger.debug("Suppressed %s at labs_ocr_bridge.py:%d: %s", type(_srm_exc).__name__, 311, _srm_exc)

    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return False
    w = int(rect.right - rect.left)
    h = int(rect.bottom - rect.top)
    if w < 100 or h < 100:
        return False

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    hwnd_dc = user32.GetWindowDC(hwnd)
    if not hwnd_dc:
        return False
    mem_dc = None
    bmp = None
    old_obj = None
    try:
        mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
        if not mem_dc:
            return False
        bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
        if not bmp:
            return False
        old_obj = gdi32.SelectObject(mem_dc, bmp)
        if not old_obj or old_obj == _HGDI_ERROR:
            return False
        PW_RENDERFULLCONTENT = 0x00000002
        ok = bool(user32.PrintWindow(hwnd, mem_dc, PW_RENDERFULLCONTENT))
        if not ok:
            ok = bool(user32.PrintWindow(hwnd, mem_dc, 0))
        if not ok:
            return False

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = w
        bmi.biHeight = -h
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0

        buf_size = w * h * 4
        buf = ctypes.create_string_buffer(buf_size)
        lines = gdi32.GetDIBits(mem_dc, bmp, 0, h, buf, ctypes.byref(bmi), 0)
        if lines <= 0:
            return False

        img = Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", 0, 1)
        extrema = img.convert("L").getextrema()
        if not extrema or extrema[1] <= 5:
            return False
        img = _prepare_image_for_ocr(img)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_path, format="PNG")
        return True
    finally:
        if old_obj and old_obj != _HGDI_ERROR and mem_dc:
            try:
                gdi32.SelectObject(mem_dc, old_obj)
            except Exception as _srm_exc:
                _logger.debug("SelectObject restore failed: %s", _srm_exc)
        if bmp:
            try:
                gdi32.DeleteObject(bmp)
            except Exception as _srm_exc:
                _logger.debug("DeleteObject failed: %s", _srm_exc)
        if mem_dc:
            try:
                gdi32.DeleteDC(mem_dc)
            except Exception as _srm_exc:
                _logger.debug("DeleteDC failed: %s", _srm_exc)
        if hwnd_dc:
            try:
                user32.ReleaseDC(hwnd, hwnd_dc)
            except Exception as _srm_exc:
                _logger.debug("ReleaseDC failed: %s", _srm_exc)


def capture_fullscreen_to_png(out_path: Path) -> tuple[Path, str]:
    """Capture composited DWM desktop pixels (always sees GPU-accelerated <canvas>)."""
    from PIL import ImageGrab

    try:
        img = ImageGrab.grab(all_screens=True)
    except TypeError:
        img = ImageGrab.grab()
    img = _prepare_image_for_ocr(img)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path, "fullscreen_dwm"


def capture_screen_to_png(
    out_path: Path,
    *,
    keywords: tuple[str, ...] = DEFAULT_WINDOW_KEYWORDS,
    prefer_fullscreen: bool = False,
) -> tuple[Path, str]:
    """Capture Labs window via PrintWindow, or desktop ImageGrab when prefer_fullscreen=True."""
    if not prefer_fullscreen:
        hwnd, title, minimized = find_labs_window(keywords)
        if hwnd is not None:
            if minimized:
                print(f"[LABS_OCR] WARN: 視窗「{title[:40]}」目前被最小化，請還原視窗。", flush=True)
            elif capture_hwnd_printwindow(hwnd, out_path):
                return out_path, f"printwindow:{title[:36]}"
    return capture_fullscreen_to_png(out_path)


def run_windows_ocr(image_path: Path, *, ps1_path: Path | None = None, timeout_sec: int = 30) -> str:
    script = ps1_path or (BASE_DIR / "scripts" / "win_ocr_image.ps1")
    proc = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-ImagePath",
            str(image_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"win_ocr_failed(rc={proc.returncode}): {proc.stderr.strip()[:200]}")
    return proc.stdout


def _atomic_write_lines(path: Path, lines: list[str]) -> None:
    if not lines:
        try:
            path.unlink(missing_ok=True)
        except OSError as _exc_l618:
            _logger.debug("Suppressed %s at labs_ocr_bridge.py:618: %s", type(_exc_l618).__name__, _exc_l618)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = "".join(ln if ln.endswith("\n") else f"{ln}\n" for ln in lines)
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError as _exc_l633:
            _logger.debug("Suppressed %s at labs_ocr_bridge.py:633: %s", type(_exc_l633).__name__, _exc_l633)
        raise


def _sanitize_ocr_json(obj: Any) -> Any:
    import math as _ocr_math
    _ocr_io_guard = "P659_OCR_SPOOL_POST_SANITIZE"
    _ = _ocr_io_guard
    if isinstance(obj, float):
        return obj if _ocr_math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_ocr_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_ocr_json(v) for v in obj]
    return obj


def _append_spool_entry(
    spool_file: Path,
    recipes: list[dict[str, Any]],
    ingest_url: str,
    error: str,
) -> bool:
    try:
        spool_file.parent.mkdir(parents=True, exist_ok=True)
        record = _sanitize_ocr_json({
            "ingest_url": str(ingest_url or ""),
            "recipes": recipes,
            "queued_at": datetime.now().isoformat(),
            "error": str(error)[:240],
        })
        line = json.dumps(record, ensure_ascii=False, allow_nan=False, default=str) + "\n"
        with open(spool_file, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        return True
    except (OSError, TypeError, ValueError) as exc:
        _logger.debug("Spool append failed (%s): %s", spool_file, exc)
        return False


def _post_json_once(
    ingest_url: str,
    recipes: list[dict[str, Any]],
    *,
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    import math as _ocr_math
    try:
        t_val = float(timeout_sec)
        safe_timeout = min(max(1.0, t_val), 60.0) if _ocr_math.isfinite(t_val) else 10.0
    except (TypeError, ValueError):
        safe_timeout = 10.0
    payload = _sanitize_ocr_json({"recipes": recipes})
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False, default=str).encode("utf-8")
    req = urllib.request.Request(
        ingest_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=safe_timeout) as resp:
        parsed = json.loads(resp.read().decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {"raw_response": parsed}


def replay_spooled_ingest(
    *,
    default_ingest_url: str = "http://127.0.0.1:8788/labs_ingest",
    spool_path: str | Path | None = None,
    timeout_sec: float = 10.0,
    max_items: int = 100,
) -> dict[str, Any]:
    target = _resolve_spool_path(spool_path)
    if not target.exists():
        return {"replayed": 0, "dropped": 0, "remaining": 0, "drained": True, "spool_path": str(target)}
    try:
        raw_lines = [ln for ln in target.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    except OSError as exc:
        return {"replayed": 0, "dropped": 0, "remaining": 0, "drained": False, "error": str(exc)[:200], "spool_path": str(target)}
    if not raw_lines:
        _atomic_write_lines(target, [])
        return {"replayed": 0, "dropped": 0, "remaining": 0, "drained": True, "spool_path": str(target)}

    replayed = 0
    dropped = 0
    remaining: list[str] = []
    limit = max(1, int(max_items))
    for idx, line in enumerate(raw_lines):
        if idx >= limit:
            remaining.extend(raw_lines[idx:])
            break
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            dropped += 1
            continue
        if not isinstance(entry, dict):
            dropped += 1
            continue
        recipes = entry.get("recipes")
        if not isinstance(recipes, list) or not recipes:
            dropped += 1
            continue
        url = str(entry.get("ingest_url") or default_ingest_url)
        try:
            _post_json_once(url, recipes, timeout_sec=timeout_sec)
            replayed += 1
        except urllib.error.HTTPError as exc:
            status_code = int(getattr(exc, "code", 0))
            if status_code >= 500:
                remaining.extend(raw_lines[idx:])
                break
            dropped += 1
        except (urllib.error.URLError, TimeoutError, OSError):
            remaining.extend(raw_lines[idx:])
            break

    try:
        _atomic_write_lines(target, remaining)
    except OSError as exc:
        _logger.debug("Spool atomic rewrite failed (%s): %s", target, exc)
    return {
        "replayed": replayed,
        "dropped": dropped,
        "remaining": len(remaining),
        "drained": len(remaining) == 0,
        "spool_path": str(target),
    }


def post_recipes_to_ingest(
    recipes: list[dict[str, Any]],
    *,
    ingest_url: str = "http://127.0.0.1:8788/labs_ingest",
    timeout_sec: float = 10.0,
    retries: int = 3,
    backoff_sec: float = 0.5,
    spool_path: str | Path | None = None,
    replay_spool: bool = True,
) -> dict[str, Any]:
    target_spool = _resolve_spool_path(spool_path)
    max_retries = max(0, int(retries))
    last_exc: Exception | None = None
    attempts = 0
    for attempt in range(max_retries + 1):
        attempts += 1
        try:
            parsed = _post_json_once(ingest_url, recipes, timeout_sec=timeout_sec)
            if replay_spool and target_spool.exists():
                rp = replay_spooled_ingest(
                    default_ingest_url=ingest_url,
                    spool_path=target_spool,
                    timeout_sec=timeout_sec,
                )
                parsed["spool_replayed"] = rp["replayed"]
                parsed["spool_remaining"] = rp["remaining"]
            return parsed
        except urllib.error.HTTPError as exc:
            http_code = int(getattr(exc, "code", 0) or 0)
            err_txt = ""
            try:
                err_txt = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception as _srm_exc:
                _logger.debug("Suppressed %s at labs_ocr_bridge.py:%d: %s", type(_srm_exc).__name__, 466, _srm_exc)
            if http_code in (408, 429) or http_code >= 500:
                last_exc = RuntimeError(f"HTTP {http_code}: {err_txt or exc}")
                if attempt < max_retries:
                    delay = min(2.0, float(backoff_sec) * (2 ** attempt))
                    if delay > 0:
                        time.sleep(delay)
                continue
            return {"ok": False, "status_code": http_code, "error": err_txt or str(exc)}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt < max_retries:
                delay = min(2.0, float(backoff_sec) * (2 ** attempt))
                if delay > 0:
                    time.sleep(delay)

    err_msg = str(last_exc) if last_exc is not None else "unknown_network_error"
    spooled = _append_spool_entry(target_spool, recipes, ingest_url, err_msg)
    return {
        "ok": False,
        "spooled": spooled,
        "spool_path": str(target_spool),
        "attempts": attempts,
        "error": err_msg[:300],
    }


def _print_debug_ocr(capture_mode: str, raw_text: str) -> None:
    lines = [ln.strip() for ln in str(raw_text or "").splitlines() if ln.strip()]
    interesting = [
        ln for ln in lines
        if not ln.startswith(("[LABS", "RAW:", "BIG:"))
        and any(tok in ln for tok in ("LABS", "LA8S", "wy", "ba", "wd", "S=", "BRAIN", "Labs"))
    ]
    print(f"[LABS_OCR_DEBUG] mode={capture_mode} total_lines={len(lines)} interesting={len(interesting)}", flush=True)
    for ln in (interesting or lines)[:25]:
        print(f"  RAW: {ln}", flush=True)
        bf = parse_bigfont_checksum_line(ln)
        if bf:
            print(f"  BIG: {bf}", flush=True)


def run_ocr_cycle(
    *,
    ingest_url: str = "http://127.0.0.1:8788/labs_ingest",
    keywords: tuple[str, ...] = DEFAULT_WINDOW_KEYWORDS,
    prefer_fullscreen: bool = False,
    ocr_fn: Callable[[], str] | None = None,
    fallback_ocr_fn: Callable[[], str] | None = None,
    debug: bool = False,
) -> dict[str, Any]:
    capture_mode = "mock"
    if ocr_fn is not None:
        raw_text = ocr_fn()
        if debug:
            _print_debug_ocr(capture_mode, raw_text)
        recipes = parse_ocr_leaderboard_text(raw_text)
        if not recipes and fallback_ocr_fn is not None:
            capture_mode = "mock_fullscreen_fallback"
            raw_text = fallback_ocr_fn()
            if debug:
                _print_debug_ocr(capture_mode, raw_text)
            recipes = parse_ocr_leaderboard_text(raw_text)
    else:
        tmp_png = Path(tempfile.gettempdir()) / f"labs_ocr_frame_{os.getpid()}.png"
        try:
            _, capture_mode = capture_screen_to_png(
                tmp_png,
                keywords=keywords,
                prefer_fullscreen=prefer_fullscreen,
            )
            raw_text = run_windows_ocr(tmp_png)
            if debug:
                _print_debug_ocr(capture_mode, raw_text)
            recipes = parse_ocr_leaderboard_text(raw_text)

            if not recipes and capture_mode.startswith("printwindow:"):
                _, fb_mode = capture_fullscreen_to_png(tmp_png)
                fb_text = run_windows_ocr(tmp_png)
                if debug:
                    _print_debug_ocr(f"{capture_mode}->{fb_mode}", fb_text)
                fb_recipes = parse_ocr_leaderboard_text(fb_text)
                if fb_recipes:
                    recipes = fb_recipes
                    capture_mode = f"auto_fallback:{fb_mode}"
                else:
                    capture_mode = f"{capture_mode}+dwm"
        finally:
            try:
                tmp_png.unlink(missing_ok=True)
            except OSError as _exc_l861:
                _logger.debug("Suppressed %s at labs_ocr_bridge.py:861: %s", type(_exc_l861).__name__, _exc_l861)

    if not recipes:
        return {
            "ok": True,
            "parsed": 0,
            "new_written": 0,
            "capture_mode": capture_mode,
            "status": "no_leaderboard_on_screen",
        }
    res = post_recipes_to_ingest(recipes, ingest_url=ingest_url)
    res["ocr_parsed"] = len(recipes)
    res["capture_mode"] = capture_mode
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="BRAIN Labs Big-Font Checksum OCR Bridge (P272)")
    parser.add_argument("--interval", type=int, default=20, help="Seconds between OCR polls")
    parser.add_argument("--url", default="http://127.0.0.1:8788/labs_ingest")
    parser.add_argument("--window-keywords", default=",".join(DEFAULT_WINDOW_KEYWORDS))
    parser.add_argument("--fullscreen", action="store_true", help="Always use DWM desktop ImageGrab")
    parser.add_argument("--once", action="store_true", help="Run a single OCR poll and exit")
    parser.add_argument("--debug", action="store_true", help="Print raw OCR lines and decoded recipes")
    parser.add_argument("--list-windows", action="store_true", help="List visible Windows titles and exit")
    args = parser.parse_args()

    if args.list_windows:
        for hwnd, title, minimized in list_visible_windows():
            print(f"hwnd={hwnd} min={minimized} | {title}")
        return 0

    keywords = tuple(k.strip() for k in args.window_keywords.split(",") if k.strip())
    try:
        lock_fh = acquire_single_instance_lock()
    except RuntimeError as exc:
        print(f"[LABS_OCR] {exc}; exiting cleanly.", flush=True)
        return 0

    try:
        mode_label = "fullscreen DWM" if args.fullscreen else "PrintWindow + auto DWM fallback"
        print(f"[LABS_OCR] Started P272 (interval={args.interval}s, Y-row-stitch + big-font checksum + {mode_label})", flush=True)
        try:
            rp = replay_spooled_ingest(default_ingest_url=args.url)
            if rp.get("replayed") or rp.get("remaining"):
                print(
                    f"[LABS_OCR] Startup spool replay: replayed={rp.get('replayed', 0)} "
                    f"remaining={rp.get('remaining', 0)} dropped={rp.get('dropped', 0)}",
                    flush=True,
                )
        except Exception as exc:
            print(f"[LABS_OCR] Startup spool replay WARN: {type(exc).__name__}: {exc}", flush=True)

        while True:
            ts = datetime.now().strftime("%H:%M:%S")
            try:
                res = run_ocr_cycle(
                    ingest_url=args.url,
                    keywords=keywords,
                    prefer_fullscreen=args.fullscreen,
                    debug=args.debug,
                )
                print(
                    f"[LABS_OCR] {ts} mode={res.get('capture_mode', '?')} "
                    f"parsed={res.get('ocr_parsed', res.get('parsed', 0))} "
                    f"qualified={res.get('qualified', 0)} new_written={res.get('new_written', 0)} "
                    f"total={res.get('total_ingested', '?')}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[LABS_OCR] {ts} WARN: {type(exc).__name__}: {exc}", flush=True)
            if args.once:
                return 0
            time.sleep(max(10, int(args.interval)))
    finally:
        release_single_instance_lock(lock_fh)


if __name__ == "__main__":
    raise SystemExit(main())
