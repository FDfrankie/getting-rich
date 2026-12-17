"""US Equity Cross-Sectional Multi-Factor Ranker & BRAIN Local Screener Wide-Panel Bridge."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class USStockMLRanker:
    """PIT-safe US equity ranker using 20-day excess returns and 21-day embargo."""

    TARGET_COLUMN = "target_fwd_20d_excess"
    EMBARGO_TRADING_DAYS = 21

    def __init__(self) -> None:
        self.feature_cols: list[str] = []
        self.model: Any = None

    @staticmethod
    def _to_utc_naive_index(idx: Any) -> pd.DatetimeIndex:
        dt_idx = pd.to_datetime(idx)
        if dt_idx.tz is not None:
            dt_idx = dt_idx.tz_convert("UTC").tz_localize(None)
        return dt_idx

    _P390_MARKER = "p390_audit_log_and_ml_ranker_guard"

    @staticmethod
    def extract_price_features(
        df: pd.DataFrame,
        pit_fundamentals: pd.DataFrame | None = None,
        quarterly_eps_records: list[dict[str, object]] | None = None,
        form4_filings: list[dict[str, object]] | None = None,
    ) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame) or df.empty or "Close" not in df.columns or "Volume" not in df.columns:
            raise ValueError("df must be a non-empty DataFrame with Close and Volume columns")
        out = df.copy()
        orig_idx_name = out.index.name
        _p404_idx_marker = "P404_ML_RANKER_NAT_DUP_INDEX_GUARD"
        out.index = USStockMLRanker._to_utc_naive_index(out.index)
        out = out[out.index.notna()].sort_index()
        if not out.index.is_unique:
            out = out[~out.index.duplicated(keep="last")]
        c = pd.to_numeric(out["Close"], errors="coerce")
        v = pd.to_numeric(out["Volume"], errors="coerce")
        ret = c.pct_change(fill_method=None)

        out["mom_12_1"] = c.shift(21).div(c.shift(252)).sub(1.0)
        out["mom_3m"] = c.pct_change(63, fill_method=None)
        out["rev_1m"] = -c.pct_change(21, fill_method=None)
        out["vol_20d"] = ret.rolling(20, min_periods=20).std(ddof=1) * np.sqrt(252.0)
        out["vol_60d"] = ret.rolling(60, min_periods=60).std(ddof=1) * np.sqrt(252.0)
        out["vol_scaled_mom"] = out["mom_12_1"] / (out["vol_60d"] + 1e-6)
        out["adv_20d_log"] = np.log1p((c * v).rolling(20, min_periods=10).mean().clip(lower=0.0))

        pos_63 = (ret > 0).rolling(63, min_periods=40).mean()
        neg_63 = (ret < 0).rolling(63, min_periods=40).mean()
        out["fip_63d"] = np.sign(out["mom_3m"]).fillna(0.0) * (pos_63 - neg_63)

        _p404_pit_marker = "P404_ML_RANKER_PIT_TYPE_GUARD"
        if isinstance(pit_fundamentals, pd.DataFrame) and not pit_fundamentals.empty:
            fcols = [
                col
                for col in ("gross_profitability", "cash_accrual_quality", "operating_margin")
                if col in pit_fundamentals.columns
            ]
            if fcols:
                f_aligned = pit_fundamentals[fcols].copy()
                f_aligned.index = USStockMLRanker._to_utc_naive_index(f_aligned.index)
                f_aligned = f_aligned[f_aligned.index.notna()].sort_index()
                if not f_aligned.empty:
                    out_left = out.copy()
                    out_left["_dt"] = out_left.index
                    f_right = f_aligned.copy()
                    f_right["_dt"] = f_right.index
                    merged = pd.merge_asof(
                        out_left.sort_values("_dt", kind="mergesort"),
                        f_right.sort_values("_dt", kind="mergesort"),
                        on="_dt",
                        direction="backward",
                        allow_exact_matches=False,
                    ).set_index("_dt")
                    merged.index.name = orig_idx_name
                    out = merged

        if quarterly_eps_records:
            from us_stock.sec_edgar_client import compute_pead_sue_score

            sue_vals: list[float] = []
            for dt in out.index:
                s = compute_pead_sue_score(quarterly_eps_records, as_of_date=pd.Timestamp(dt).strftime("%Y-%m-%d"))
                sue_vals.append(np.nan if s is None else float(s))
            out["pead_sue_score"] = sue_vals

        if form4_filings:
            from us_stock.sec_edgar_client import compute_form4_cluster_buy_score

            f4_scores: list[float] = []
            f4_cnts: list[int] = []
            for dt in out.index:
                res = compute_form4_cluster_buy_score(form4_filings, as_of_date=pd.Timestamp(dt).strftime("%Y-%m-%d"))
                f4_scores.append(float(res["cluster_buy_score"]))
                f4_cnts.append(int(res["distinct_insiders"]))
            out["form4_cluster_buy_score"] = f4_scores
            out["form4_distinct_insiders"] = f4_cnts

        out["raw_fwd_20d"] = c.shift(-20).div(c).sub(1.0)
        return out.replace([np.inf, -np.inf], np.nan)

    def prepare_panel(
        self,
        price_map: Mapping[str, pd.DataFrame],
        fundamentals_map: Mapping[str, pd.DataFrame] | None = None,
        sector_map: Mapping[str, str] | None = None,
        eps_records_map: Mapping[str, list[dict[str, object]]] | None = None,
        form4_filings_map: Mapping[str, list[dict[str, object]]] | None = None,
    ) -> pd.DataFrame:
        panels: list[pd.DataFrame] = []
        fmap = fundamentals_map or {}
        smap = sector_map or {}
        emap = eps_records_map or {}
        f4map = form4_filings_map or {}
        for sym, df in price_map.items():
            if df is None or len(df) < 260:
                continue
            p = self.extract_price_features(
                df,
                fmap.get(sym),
                quarterly_eps_records=emap.get(sym),
                form4_filings=f4map.get(sym),
            )
            p["symbol"] = sym
            p["sector"] = smap.get(sym, "UNKNOWN")
            panels.append(p)
        if not panels:
            raise ValueError("No valid US equity data for panel construction")

        combined = pd.concat(panels, axis=0, sort=False).sort_index(kind="mergesort")
        for col in (
            "mom_12_1",
            "vol_scaled_mom",
            "fip_63d",
            "gross_profitability",
            "cash_accrual_quality",
            "pead_sue_score",
            "form4_cluster_buy_score",
        ):
            if col in combined.columns:
                combined[f"sec_rank_{col}"] = combined.groupby([combined.index, "sector"])[col].rank(pct=True)
        cs_med = combined.groupby(level=0)["raw_fwd_20d"].transform("median")
        combined[self.TARGET_COLUMN] = combined["raw_fwd_20d"] - cs_med
        return combined

    @staticmethod
    def build_brain_screener_wide_panel(price_map: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        """Build the exact wide-table dict[str, DataFrame] expected by worldquant_brain/local_cs_screener.py."""
        fields_map = {
            "close": "Close",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "volume": "Volume",
        }
        _p404_wide_marker = "P404_ML_RANKER_WIDE_MAPPING_GUARD"
        if not isinstance(price_map, Mapping):
            return {}
        wide: dict[str, pd.DataFrame] = {}
        for key, col in fields_map.items():
            series_dict = {}
            for sym, df in price_map.items():
                if isinstance(df, pd.DataFrame) and not df.empty and col in df.columns:
                    s = pd.to_numeric(df[col], errors="coerce")
                    s.index = USStockMLRanker._to_utc_naive_index(df.index)
                    s = s[s.index.notna()].sort_index()
                    s = s[~s.index.duplicated(keep="last")]
                    series_dict[sym] = s
            if series_dict:
                wide[key] = pd.DataFrame(series_dict).sort_index()
        if "close" in wide:
            wide["returns"] = wide["close"].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
            if "high" in wide and "low" in wide:
                wide["vwap"] = (wide["high"] + wide["low"] + wide["close"]) / 3.0
        return wide

    @staticmethod
    def export_panel_for_brain_screener(
        price_map: Mapping[str, pd.DataFrame],
        out_path: str | Path,
    ) -> Path:
        """Export wide-table US panel as .pkl compatible with LocalCrossSectionalScreener (or .parquet if requested)."""
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        wide = USStockMLRanker.build_brain_screener_wide_panel(price_map)
        if target.suffix.lower() == ".parquet":
            stacked = pd.concat(wide, axis=1)
            stacked.to_parquet(target, index=True)
        else:
            pd.to_pickle(wide, target)
        return target
