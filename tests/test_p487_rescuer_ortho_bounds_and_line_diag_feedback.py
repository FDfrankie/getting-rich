from __future__ import annotations

import json
from pathlib import Path

from notifications.line_bot_handler import _build_deep_diagnostic_report
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.near_miss_rescuer import build_near_miss_rescue_mutations


def test_p487_non_usa_concentrated_weight_and_ortho_bounds() -> None:
    jpn_vneut_expr = "vector_neut(ts_decay_linear(rank(fnd109_quantitative_target_score), 6), rank(returns))"
    muts_cw = build_near_miss_rescue_mutations(
        jpn_vneut_expr,
        sharpe=3.94,
        fitness=7.34,
        turnover=0.16,
        fail_reason="CONCENTRATED_WEIGHT=FAIL (value=0.2756); LOW_DURATION=FAIL",
        region="JPN",
        current_neutralization="SUBINDUSTRY",
    )
    by_cw = {m["strategy"]: m for m in muts_cw}
    assert "check_winsor_trunc025" in by_cw
    assert by_cw["check_winsor_trunc025"]["truncation"] == 0.025
    cw_expr = str(by_cw["check_winsor_trunc025"]["expression"])
    assert cw_expr.startswith("winsorize(zscore(")
    lint_res = lint_fastexpr(cw_expr, {"region": "JPN", "delay": 1, "maxTrade": "ON", "truncation": 0.025}, consultant_mode=True)
    assert all(w.get("code") != "FE18" for w in (lint_res.get("warnings") or []))

    base_expr = "rank(ts_zscore(fnd6_ebitda, 63))"
    muts_corr = build_near_miss_rescue_mutations(
        base_expr,
        sharpe=1.90,
        fitness=1.35,
        turnover=0.18,
        fail_reason="OLD_SIMULATION | CLUSTER_TEST=FAIL | PROD_CORRELATION=FAIL",
        region="GBR",
        current_neutralization="STATISTICAL",
    )
    by_corr = {m["strategy"]: m for m in muts_corr}
    assert "winsorize(zscore(vector_neut(" in str(by_corr["old_sim_fresh_decorr_resim"]["expression"])
    assert "winsorize(zscore(vector_neut(" in str(by_corr["corr_cluster_stat_decay8"]["expression"])
    assert str(by_corr["corr_tsreg_returns"]["expression"]).startswith("winsorize(zscore(ts_regression(")


def test_p487_line_deep_diagnostic_surfaces_continuous_feedback(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    st = tmp_path / "state"
    dp.mkdir(parents=True, exist_ok=True)
    st.mkdir(parents=True, exist_ok=True)

    report_empty = _build_deep_diagnostic_report(tmp_path, st)
    assert "系統深度診斷" in report_empty
    assert "持續回饋" not in report_empty

    (dp / "continuous_feedback_state.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "updated_at_utc": "2026-12-19T17:25:00+00:00",
                "brain": {
                    "recommended_corr_threshold": 0.15,
                    "corr_auc": 0.882,
                    "cooled_down_regions": ["USA"],
                },
                "crypto": {
                    "symbol_risk_multipliers": {
                        "LTC/USDT": 1.2,
                        "SOL/USDT": 1.1,
                        "SUI/USDT": 0.5543,
                        "XRP/USDT": 1.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    report_fb = _build_deep_diagnostic_report(tmp_path, st)
    assert "持續回饋" in report_fb
    assert "thr=0.15" in report_fb
    assert "corrAUC 0.882" in report_fb
    assert "冷卻 USA" in report_fb
    assert "LTC/USDT=1.20x" in report_fb
    assert "SUI/USDT=0.55x" in report_fb
    assert "XRP/USDT=1.00x" not in report_fb
