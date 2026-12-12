#!/usr/bin/env python3
"""
scripts/setup_line_rich_menu.py (P139)
One-click create, render, upload, and activate the 6-button dark-theme LINE Rich Menu.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.line_biometrics_reminder import _load_dotenv_if_present

# P219_RICH_MENU_UPGRADE
RICH_MENU_SPEC = {
    "size": {"width": 2500, "height": 1686},
    "selected": True,
    "name": "QuantOps_P219",
    "chatBarText": "選單",
    "areas": [
        {"bounds": {"x": 0, "y": 0, "width": 833, "height": 843}, "action": {"type": "message", "text": "Persona 驗證"}},
        {"bounds": {"x": 833, "y": 0, "width": 834, "height": 843}, "action": {"type": "message", "text": "即時狀態"}},
        {"bounds": {"x": 1667, "y": 0, "width": 833, "height": 843}, "action": {"type": "message", "text": "收益報表"}},
        {"bounds": {"x": 0, "y": 843, "width": 833, "height": 843}, "action": {"type": "message", "text": "詳細說明"}},
        {"bounds": {"x": 833, "y": 843, "width": 834, "height": 843}, "action": {"type": "message", "text": "持倉與菁英"}},
        {"bounds": {"x": 1667, "y": 843, "width": 833, "height": 843}, "action": {"type": "message", "text": "官網連結"}},
    ],
}


def _load_rich_menu_fonts():
    from PIL import ImageFont

    for font_path in (
        r"C:\Windows\Fonts\msjhbd.ttc",
        r"C:\Windows\Fonts\msjh.ttc",
        r"C:\Windows\Fonts\kaiu.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, 74), ImageFont.truetype(font_path, 44)
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=64), ImageFont.load_default(size=40)
    except TypeError:
        default = ImageFont.load_default()
        return default, default


def render_rich_menu_png(out_path: Path) -> Path:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (2500, 1686), (16, 20, 30))
    draw = ImageDraw.Draw(img)
    title_font, sub_font = _load_rich_menu_fonts()
    cells = [
        (0, 0, (46, 204, 113), "Persona 驗證", "Auto Poll / Reauth"),
        (1, 0, (52, 152, 219), "即時狀態", "Live Status / Queue"),
        (2, 0, (243, 156, 18), "收益報表", "Vault / Crypto PnL"),
        (0, 1, (46, 204, 113), "詳細說明", "Report Glossary"),
        (1, 1, (155, 89, 182), "持倉與菁英", "Positions / Top Alphas"),
        (2, 1, (52, 152, 219), "官網連結", "BRAIN / Binance"),
    ]
    cw, ch = 833, 843
    for col, row, accent, title, sub in cells:
        x0, y0 = col * cw + 18, row * ch + 18
        x1, y1 = x0 + cw - 36, y0 + ch - 36
        draw.rounded_rectangle([x0, y0, x1, y1], radius=36, fill=(24, 30, 44), outline=(52, 63, 86), width=4)
        cx, cy = (x0 + x1) // 2, y0 + 250
        draw.ellipse([cx - 88, cy - 88, cx + 88, cy + 88], outline=accent, width=12)
        draw.ellipse([cx - 24, cy - 24, cx + 24, cy + 24], fill=accent)
        draw.text((cx, cy + 165), title, fill=(240, 244, 248), font=title_font, anchor="mm")
        draw.text((cx, cy + 260), sub, fill=(148, 163, 184), font=sub_font, anchor="mm")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def _api(url: str, token: str, *, method: str = "POST", data: bytes | None = None, content_type: str = "application/json") -> dict:
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Authorization": f"Bearer {token}", "Content-Type": content_type},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        raw = r.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {"ok": True}


def main() -> int:
    _load_dotenv_if_present(BASE_DIR)
    token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
    if not token:
        print("ERROR: LINE_CHANNEL_ACCESS_TOKEN not set in .env", file=sys.stderr)
        return 1
    png_path = render_rich_menu_png(BASE_DIR / "_staging" / "rich_menu_p139.png")
    try:
        created = _api(
            "https://api.line.me/v2/bot/richmenu",
            token,
            data=json.dumps(RICH_MENU_SPEC, ensure_ascii=False).encode("utf-8"),
        )
        rm_id = created["richMenuId"]
        _api(
            f"https://api-data.line.me/v2/bot/richmenu/{rm_id}/content",
            token,
            data=png_path.read_bytes(),
            content_type="image/png",
        )
        _api(f"https://api.line.me/v2/bot/user/all/richmenu/{rm_id}", token, data=b"")
    finally:
        try:
            png_path.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        existing = _api("https://api.line.me/v2/bot/richmenu/list", token, method="GET").get("richmenus") or []
        for old_rm in existing:
            old_id = str(old_rm.get("richMenuId") or "")
            if old_id and old_id != rm_id and str(old_rm.get("name") or "").startswith("QuantOps_"):
                _api(f"https://api.line.me/v2/bot/richmenu/{old_id}", token, method="DELETE")
    except Exception:
        pass
    print(json.dumps({"ok": True, "richMenuId": rm_id}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
