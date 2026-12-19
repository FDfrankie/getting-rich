from __future__ import annotations

import ast
import json
import sqlite3
from pathlib import Path

from notifications.line_bot_handler import _build_deep_diagnostic_report
from web_ui.telemetry_reader import TelemetryReader

ROOT = Path(__file__).resolve().parents[1]
CORE_DIRS = ("worldquant_brain", "crypto_trading", "quant_core", "web_ui", "notifications", "scripts")


def test_zero_silent_except_pass_across_core_dirs() -> None:
    hits: list[str] = []
    for d in CORE_DIRS:
        for p in sorted((ROOT / d).rglob("*.py")):
            src = p.read_text(encoding="utf-8-sig")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler):
                    if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                        ename = ast.unparse(node.type) if node.type is not None else "BARE"
                        if ename in ("BARE", "Exception", "BaseException"):
                            hits.append(f"{p.relative_to(ROOT)}:{node.lineno}")
    assert hits == [], f"Found silent except:pass blocks: {hits}"


def test_webui_and_line_srm_observability(tmp_path: Path, monkeypatch) -> None:
    st_dir = tmp_path / "state"
    dp_dir = tmp_path / "data_persistence"
    st_dir.mkdir(parents=True, exist_ok=True)
    dp_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(st_dir))

    (st_dir / "miner_circuit_breaker.json").write_text(
        json.dumps({"submodules": {"ai_tuned_pool_loader": {"status": "OPEN"}, "near_miss_rescuer": {"status": "CLOSED"}}}),
        encoding="utf-8",
        newline="\n",
    )
    ev_db = st_dir / "ev_priority_queue.db"
    conn = sqlite3.connect(str(ev_db))
    conn.executescript(
        """
        CREATE TABLE ev_priority_queue (queue_id TEXT PRIMARY KEY, status TEXT);
        CREATE TABLE negative_hypotheses (hyp_id TEXT PRIMARY KEY);
        INSERT INTO ev_priority_queue VALUES ('q1', 'PENDING'), ('q2', 'PENDING'), ('q3', 'POPPED');
        INSERT INTO negative_hypotheses VALUES ('n1'), ('n2'), ('n3');
        """
    )
    conn.commit()
    conn.close()

    (dp_dir / "superalpha_basket_candidates.json").write_text(
        json.dumps({"baskets": [{"basket_id": "B1"}, {"basket_id": "B2"}]}),
        encoding="utf-8",
        newline="\n",
    )
    (dp_dir / "execution_drift_report.json").write_text(
        json.dumps(
            {
                "implementation_shortfall": {
                    "matched_orders": 14,
                    "avg_fee_bps": 4.93,
                    "alerts": [],
                    "implementation_shortfall": {"mean_bps": 0.0, "p95_bps": 0.0002},
                }
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    (dp_dir / "approved_crypto_profiles.json").write_text(
        json.dumps({"live_order_entry_approved": False, "profiles": []}),
        encoding="utf-8",
        newline="\n",
    )

    tr = TelemetryReader()
    tr.base_dir = tmp_path
    bf = tr.get_brain_forensics(force_refresh=True)
    assert bf["srm_health"]["circuit_breaker_open_count"] == 1
    assert bf["srm_health"]["ev_queue_pending"] == 2
    assert bf["srm_health"]["ev_queue_negative"] == 3
    assert bf["srm_health"]["superalpha_baskets_count"] == 2

    cp = tr.get_crypto_portfolio_overview(force_refresh=True)
    assert cp["execution_drift"]["matched_orders"] == 14
    assert cp["execution_drift"]["avg_fee_bps"] == 4.93

    txt = _build_deep_diagnostic_report(tmp_path, st_dir)
    assert "SRM 健康度" in txt
    assert "OPEN=1" in txt
    assert "EVQ 2/3" in txt
    assert "4.93bps" in txt
