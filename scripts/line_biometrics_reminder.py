#!/usr/bin/env python3
"""
scripts/line_biometrics_reminder.py (P138)
CLI runner for LINE Messaging API 4-hour BRAIN Biometrics mobile login reminder.

Usage:
    python -B scripts/line_biometrics_reminder.py --check
    python -B scripts/line_biometrics_reminder.py --test
    python -B scripts/line_biometrics_reminder.py --check --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def _load_dotenv_if_present(root: Path) -> None:
    """Read KEY=VALUE pairs from C:\\quant_envs\\secrets\\.env (priority) and local .env into os.environ."""
    candidates: list[Path] = []
    try:
        from data_persistence.env_loader import resolve_quant_env_path
        resolved = resolve_quant_env_path(repo_root=root)
        if resolved is not None:
            candidates.append(resolved)
    except Exception:
        pass
    local_env = root / ".env"
    if local_env not in candidates:
        candidates.append(local_env)

    for env_path in candidates:
        if not env_path.exists():
            continue
        try:
            for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                if k.startswith("export "):
                    k = k[7:].strip()
                v = v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                    v = v[1:-1]
                if k and k not in os.environ:
                    os.environ[k] = v
        except Exception:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description="LINE 4h BRAIN Biometrics Mobile Login Reminder")
    parser.add_argument("--check", action="store_true", help="Check BRAIN auth state and send reminder if due")
    parser.add_argument("--test", action="store_true", help="Send a one-off test LINE message now")
    parser.add_argument("--force", action="store_true", help="Bypass quiet hours / cooldown / interval")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate without sending HTTP request")
    args = parser.parse_args()

    _load_dotenv_if_present(BASE_DIR)

    from notifications.line_notifier import (
        DEFAULT_BRAIN_LOGIN_URL,
        check_and_remind_brain_biometrics,
        send_line_push_message,
    )

    if args.test:
        msg = (
            "[Antigravity Quant] LINE 4小時 BRAIN 登入提醒測試成功！\n"
            f"手機登入捷徑：{DEFAULT_BRAIN_LOGIN_URL}"
        )
        res = {"dry_run": True, "message": msg} if args.dry_run else send_line_push_message(msg)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if (args.dry_run or res.get("ok")) else 1

    res = check_and_remind_brain_biometrics(force=bool(args.force), dry_run=bool(args.dry_run))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
