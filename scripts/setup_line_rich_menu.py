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

RICH_MENU_SPEC = {
    "size": {"width": 2500, "height": 1686},
    "selected": True,
    "name": "QuantOps_P139",
    "chatBarText": "選單",
    "areas": [
        {"bounds": {"x": 0, "y": 0, "width": 833, "height": 843}, "action": {"type": "message", "text": "Persona 驗證"}},
        {"bounds": {"x": 833, "y": 0, "width": 834, "height": 843}, "action": {"type": "message", "text": "即時狀態"}},
        {"bounds": {"x": 1667, "y": 0, "width": 833, "height": 843}, "action": {"type": "message", "text": "收益報表"}},
        {"bounds": {"x": 0, "y": 843, "width": 833, "height": 843}, "action": {"type": "message", "text": "告警已讀"}},
        {"bounds": {"x": 833, "y": 843, "width": 834, "height": 843}, "action": {"type": "message", "text": "平滑重啟"}},
        {"bounds": {"x": 1667, "y": 843, "width": 833, "height": 843}, "action": {"type": "message", "text": "wq_brain"}},
    ],
}


def render_rich_menu_png(out_path: Path) -> Path:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (2500, 1686), (16, 20, 30))
    draw = ImageDraw.Draw(img)
    cells = [
        (0, 0, (46, 204, 113), "Persona Auth", "Auto Poll"),
        (1, 0, (52, 152, 219), "Live Status", "Session / Queue"),
        (2, 0, (243, 156, 18), "PnL Report", "Vault / Crypto"),
        (0, 1, (46, 204, 113), "Ack Alerts", "Clear Unread"),
        (1, 1, (155, 89, 182), "Safe Restart", "Runner Ops"),
        (2, 1, (52, 152, 219), "wq_brain", "QUANT OPS"),
    ]
    cw, ch = 833, 843
    for col, row, accent, title, sub in cells:
        x0, y0 = col * cw + 18, row * ch + 18
        x1, y1 = x0 + cw - 36, y0 + ch - 36
        draw.rounded_rectangle([x0, y0, x1, y1], radius=36, fill=(24, 30, 44), outline=(52, 63, 86), width=4)
        cx, cy = (x0 + x1) // 2, y0 + 280
        draw.ellipse([cx - 90, cy - 90, cx + 90, cy + 90], outline=accent, width=10)
        draw.text((cx - 120, cy + 140), title, fill=(240, 244, 248))
        draw.text((cx - 110, cy + 210), sub, fill=(148, 163, 184))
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
    try:
        png_path.unlink(missing_ok=True)
    except Exception:
        pass
    print(json.dumps({"ok": True, "richMenuId": rm_id}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
