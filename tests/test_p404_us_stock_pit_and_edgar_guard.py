from __future__ import annotations

import numpy as np
import pandas as pd

from us_stock.ml_ranker import USStockMLRanker
from us_stock.sec_edgar_client import (
    compute_form4_cluster_buy_score,
    compute_pead_sue_score,
    parse_company_facts_pit,
)


def test_sec_edgar_pit_and_form4_guards() -> None:
    malformed_payload = {
        "facts": {
            "us-gaap": {
                "Assets": {"units": {"USD": ["bad_row", {"form": "10-K", "filed": "2026-02-01", "end": "2025-12-31", "val": 1000.0}]}},
                "GrossProfit": "not_a_dict",
            }
        }
    }
    df_pit = parse_company_facts_pit(malformed_payload)
    assert isinstance(df_pit, pd.DataFrame)
    assert len(df_pit) == 1
    assert float(df_pit["assets"].iloc[0]) == 1000.0

    assert compute_pead_sue_score(None, "2026-05-01") is None
    assert compute_pead_sue_score(["bad", None], "2026-05-01") is None

    filings = [
        {"filed": "2026-04-10", "transactionCode": "P", "is_10b5_1": "false", "insider_name": "CEO", "shares": 1000, "price": 50.0},
        {"filed": "2026-04-12", "transactionCode": "P", "is_10b5_1": "0", "insider_name": "CFO", "shares": 500, "price": 50.0},
        {"filed": "2026-04-13", "transactionCode": "P", "is_10b5_1": False, "insider_name": "DIR_ZERO", "shares": 0, "price": 50.0},
    ]
    res = compute_form4_cluster_buy_score(filings, "2026-04-20")
    assert res["distinct_insiders"] == 2
    assert res["total_buy_usd"] == 75000.0
    assert res["cluster_buy_score"] > 0.0

    assert compute_form4_cluster_buy_score("not_a_list", "2026-04-20")["distinct_insiders"] == 0


def test_ml_ranker_nat_duplicate_index_and_non_mapping_guards() -> None:
    idx = pd.to_datetime(["2026-01-02", "2026-01-03", "2026-01-03", None, "2026-01-06"])
    df = pd.DataFrame(
        {
            "Close": [100.0, 101.0, 102.0, 103.0, 104.0],
            "Volume": [1000.0, 1100.0, 1200.0, 1300.0, 1400.0],
        },
        index=idx,
    )
    pit_fund = pd.DataFrame(
        {"gross_profitability": [0.35]},
        index=pd.to_datetime(["2026-01-01"]),
    )
    feats = USStockMLRanker.extract_price_features(
        df,
        pit_fundamentals=pit_fund,
        quarterly_eps_records=[{"filed": "2025-11-01", "end": "2025-09-30", "eps": 1.2}],
        form4_filings=[{"filed": "2026-01-01", "transactionCode": "P", "is_10b5_1": "false", "insider_name": "A", "shares": 10, "price": 100.0}],
    )
    assert len(feats) == 3
    assert feats.index.is_unique
    assert not feats.index.isna().any()
    assert float(feats["gross_profitability"].iloc[0]) == 0.35

    assert USStockMLRanker.build_brain_screener_wide_panel("invalid") == {}
    wide = USStockMLRanker.build_brain_screener_wide_panel({"AAPL": df, "BAD": "not_df"})
    assert "close" in wide
    assert list(wide["close"].columns) == ["AAPL"]
    assert np.isfinite(wide["close"]["AAPL"].values).all()
