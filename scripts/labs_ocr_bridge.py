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
        try:
            sh = float(m.group("sh"))
            fit = float(m.group("fit"))
            tvr = float(m.group("tvr"))
        except ValueError:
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


def list_visible_windows() -> list[tuple[int, str, bool]]:
    """Return list of (hwnd, title, is_minimized) on Windows; empty list on non-Windows."""
    if os.name != "nt":
        return []
    user32 = ctypes.windll.user32
    results: list[tuple[int, str, bool]] = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(hwnd, _lparam):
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

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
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
    mem_dc = 0
    bmp = 0
    old_obj = 0
    try:
        mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
        if not mem_dc:
            return False
        bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
        if not bmp:
            return False
        old_obj = gdi32.SelectObject(mem_dc, bmp)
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
        if old_obj and mem_dc:
            gdi32.SelectObject(mem_dc, old_obj)
        if bmp:
            gdi32.DeleteObject(bmp)
        if mem_dc:
            gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, hwnd_dc)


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


def post_recipes_to_ingest(
    recipes: list[dict[str, Any]],
    *,
    ingest_url: str = "http://127.0.0.1:8788/labs_ingest",
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    body = json.dumps({"recipes": recipes}, ensure_ascii=False, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(
        ingest_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
            return parsed if isinstance(parsed, dict) else {"raw_response": parsed}
    except urllib.error.HTTPError as exc:
        err_txt = ""
        try:
            err_txt = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at labs_ocr_bridge.py:%d: %s", type(_srm_exc).__name__, 466, _srm_exc)
        return {"ok": False, "status_code": int(getattr(exc, "code", 0)), "error": err_txt or str(exc)}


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
            except OSError:
                pass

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
    mode_label = "fullscreen DWM" if args.fullscreen else "PrintWindow + auto DWM fallback"
    print(f"[LABS_OCR] Started P272 (interval={args.interval}s, Y-row-stitch + big-font checksum + {mode_label})", flush=True)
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


if __name__ == "__main__":
    raise SystemExit(main())
