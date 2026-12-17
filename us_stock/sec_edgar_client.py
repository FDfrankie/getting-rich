"""Point-in-Time US Equity Fundamentals via official free SEC EDGAR CompanyFacts API."""
from __future__ import annotations

import os
import time
from typing import Any

import pandas as pd
import requests

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"

GAAP_TAGS: dict[str, tuple[str, ...]] = {
    "assets": ("Assets",),
    "gross_profit": ("GrossProfit",),
    "revenues": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss",),
    "ocf": ("NetCashProvidedByUsedInOperatingActivities",),
    "liabilities": ("Liabilities",),
    "equity": ("StockholdersEquity",),
}


_P391_MARKER = "p391_sec_edgar_and_env_loader_guard"


def parse_company_facts_pit(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse SEC EDGAR CompanyFacts JSON into a `filed`-date indexed PIT DataFrame."""
    import math
    from datetime import date

    if not isinstance(payload, dict):
        return pd.DataFrame()
    us_gaap = (payload.get("facts") or {}).get("us-gaap") or {}
    rows: dict[str, dict[str, float]] = {}

    def _parse_iso(raw: Any) -> date | None:
        s = str(raw or "").strip()[:10]
        if not s:
            return None
        try:
            return date.fromisoformat(s)
        except ValueError:
            return None

    for canonical, tags in GAAP_TAGS.items():
        best_records: dict[tuple[str, str, str], tuple[tuple[int, int], float]] = {}
        _p404_facts_marker = "P404_SEC_EDGAR_FACTS_SHAPE_GUARD"
        if not isinstance(us_gaap, dict):
            break
        for tag_idx, tag in enumerate(tags):
            tag_obj = us_gaap.get(tag)
            if not isinstance(tag_obj, dict):
                continue
            units = tag_obj.get("units")
            if not isinstance(units, dict):
                continue
            usd_items = units.get("USD")
            if not isinstance(usd_items, list):
                continue
            for item in usd_items:
                if not isinstance(item, dict):
                    continue
                form = str(item.get("form") or "").strip()
                if form not in {"10-K", "10-Q"}:
                    continue
                filed_dt = _parse_iso(item.get("filed"))
                val = item.get("val")
                if filed_dt is None or isinstance(val, bool) or not isinstance(val, (int, float)):
                    continue
                f_val = float(val)
                if not math.isfinite(f_val):
                    continue
                filed_s = filed_dt.isoformat()
                end_dt = _parse_iso(item.get("end"))
                end_s = end_dt.isoformat() if end_dt is not None else ""
                start_dt = _parse_iso(item.get("start"))
                dur_days = (end_dt - start_dt).days if (end_dt is not None and start_dt is not None and end_dt >= start_dt) else 999999
                key = (end_s, filed_s, form)
                rank = (tag_idx, dur_days)
                prev = best_records.get(key)
                if prev is None or rank < prev[0]:
                    best_records[key] = (rank, f_val)

        if not best_records:
            continue

        earliest_filed_for_end: dict[str, str] = {}
        latest_end_for_filed: dict[str, str] = {}
        for end_s, filed_s, _form in best_records:
            if not end_s:
                continue
            if end_s not in earliest_filed_for_end or filed_s < earliest_filed_for_end[end_s]:
                earliest_filed_for_end[end_s] = filed_s
            if filed_s not in latest_end_for_filed or end_s > latest_end_for_filed[filed_s]:
                latest_end_for_filed[filed_s] = end_s

        for (end_s, filed_s, _form), (_rank, f_val) in sorted(best_records.items()):
            if end_s:
                if end_s != latest_end_for_filed.get(filed_s):
                    continue
                if filed_s != earliest_filed_for_end.get(end_s):
                    continue
            rows.setdefault(filed_s, {})[canonical] = f_val

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    df = df.sort_index().ffill()

    if "gross_profit" in df.columns and "assets" in df.columns:
        df["gross_profitability"] = df["gross_profit"] / df["assets"].replace(0.0, pd.NA)
    if "ocf" in df.columns and "net_income" in df.columns and "assets" in df.columns:
        df["cash_accrual_quality"] = (df["ocf"] - df["net_income"]) / df["assets"].replace(0.0, pd.NA)
    if "operating_income" in df.columns and "revenues" in df.columns:
        df["operating_margin"] = df["operating_income"] / df["revenues"].replace(0.0, pd.NA)
    return df


class SecEdgarClient:
    """Rate-limited (<= 8 req/s) SEC EDGAR client enforcing true `filed`-date Point-in-Time alignment."""

    def __init__(self, user_agent: str | None = None, min_interval_sec: float = 0.14) -> None:
        self.user_agent = user_agent or os.getenv("SEC_EDGAR_USER_AGENT", "AntigravityQuant research@example.com")
        self.min_interval_sec = float(min_interval_sec)
        self._last_req = 0.0
        self._ticker_to_cik: dict[str, int] | None = None

    def _get_json(self, url: str, timeout: int = 20) -> dict[str, Any]:
        wait = self.min_interval_sec - (time.monotonic() - self._last_req)
        if wait > 0:
            time.sleep(wait)
        resp = requests.get(
            url,
            headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=timeout,
        )
        self._last_req = time.monotonic()
        resp.raise_for_status()
        return resp.json()

    def load_ticker_cik_map(self) -> dict[str, int]:
        if self._ticker_to_cik is None:
            raw = self._get_json(SEC_TICKERS_URL)
            self._ticker_to_cik = {
                str(v["ticker"]).upper(): int(v["cik_str"])
                for v in raw.values()
                if "ticker" in v and "cik_str" in v
            }
        return self._ticker_to_cik

    def fetch_pit_fundamentals(self, ticker: str) -> pd.DataFrame:
        cik_map = self.load_ticker_cik_map()
        cik = cik_map.get(ticker.upper())
        if cik is None:
            return pd.DataFrame()
        return parse_company_facts_pit(self._get_json(SEC_FACTS_URL.format(cik=cik)))


def compute_pead_sue_score(
    quarterly_eps_records: list[dict[str, object]],
    as_of_date: str,
) -> float | None:
    """Compute strictly Point-in-Time Standardized Unexpected Earnings (SUE) using filed < as_of_date."""
    import math
    from datetime import date

    as_of_s = str(as_of_date or "").strip()[:10]
    if not as_of_s:
        return None
    try:
        as_of_dt = date.fromisoformat(as_of_s)
    except ValueError:
        return None

    _p404_sue_marker = "P404_SEC_EDGAR_SUE_ITER_GUARD"
    if not quarterly_eps_records or isinstance(quarterly_eps_records, (str, bytes)):
        return None
    eligible: list[dict[str, object]] = []
    for r in quarterly_eps_records:
        if not isinstance(r, dict):
            continue
        filed_s = str(r.get("filed") or "").strip()[:10]
        if not filed_s:
            continue
        try:
            filed_dt = date.fromisoformat(filed_s)
        except ValueError:
            continue
        if filed_dt >= as_of_dt:
            continue
        eps_raw = r.get("eps")
        if eps_raw is None or isinstance(eps_raw, bool):
            continue
        try:
            eps_val = float(eps_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(eps_val):
            continue
        eligible.append(r)

    by_end: dict[str, dict[str, object]] = {}
    for r in eligible:
        end_key = str(r.get("end") or r.get("filed") or "").strip()[:10]
        if not end_key:
            continue
        prev = by_end.get(end_key)
        if prev is None or str(r.get("filed") or "").strip()[:10] >= str(prev.get("filed") or "").strip()[:10]:
            by_end[end_key] = r
    ordered = [by_end[k] for k in sorted(by_end.keys())]
    if len(ordered) < 5:
        return None
    eps_vals = [float(r["eps"]) for r in ordered]
    yoy_diffs = [eps_vals[i] - eps_vals[i - 4] for i in range(4, len(eps_vals))]
    recent = yoy_diffs[-8:]
    if len(recent) < 2:
        return None
    mean_d = sum(recent) / len(recent)
    var_d = sum((x - mean_d) ** 2 for x in recent) / max(1, len(recent) - 1)
    std_d = math.sqrt(var_d)
    if std_d < 1e-9:
        return 0.0
    return round((recent[-1] - mean_d) / std_d, 4)


def compute_form4_cluster_buy_score(
    filings: list[dict[str, object]],
    as_of_date: str,
    *,
    lookback_days: int = 30,
) -> dict[str, float | int]:
    """Compute strictly PIT SEC Form 4 open-market insider cluster buy score (code=='P', non-10b5-1)."""
    import math
    from datetime import date, timedelta

    as_of_s = str(as_of_date or "").strip()[:10]
    if not as_of_s:
        return {"distinct_insiders": 0, "total_buy_usd": 0.0, "cluster_buy_score": 0.0}
    try:
        as_of_dt = date.fromisoformat(as_of_s)
    except ValueError:
        return {"distinct_insiders": 0, "total_buy_usd": 0.0, "cluster_buy_score": 0.0}
    if isinstance(lookback_days, bool):
        safe_lb = 30
    else:
        try:
            safe_lb = max(1, int(lookback_days))
        except (TypeError, ValueError):
            safe_lb = 30
    cutoff_dt = as_of_dt - timedelta(days=safe_lb)

    distinct_insiders: set[str] = set()
    total_usd = 0.0
    _p404_f4_marker = "P404_SEC_EDGAR_FORM4_BOOL_AND_INSIDER_GUARD"
    if filings is None or isinstance(filings, (str, bytes)):
        _filings_iter = []
    else:
        try:
            _filings_iter = list(filings)
        except TypeError:
            _filings_iter = []
    for f in _filings_iter:
        if not isinstance(f, dict):
            continue
        filed_s = str(f.get("filed") or "").strip()[:10]
        if not filed_s:
            continue
        try:
            f_dt = date.fromisoformat(filed_s)
        except ValueError:
            continue
        if f_dt > as_of_dt or f_dt < cutoff_dt:
            continue
        if str(f.get("transactionCode") or "").upper() != "P":
            continue
        raw_10b5 = f.get("is_10b5_1")
        if isinstance(raw_10b5, str):
            is_plan = raw_10b5.strip().lower() in ("1", "true", "yes", "y")
        else:
            is_plan = bool(raw_10b5)
        if is_plan:
            continue
        raw_shares = f.get("shares")
        raw_price = f.get("price")
        if isinstance(raw_shares, bool) or isinstance(raw_price, bool):
            continue
        try:
            shares = float(raw_shares or 0.0)
            price = float(raw_price or 0.0)
        except (TypeError, ValueError):
            continue
        if math.isfinite(shares) and math.isfinite(price) and shares > 0.0 and price > 0.0:
            total_usd += shares * price
            insider = str(f.get("insider_name") or f.get("rptOwnerCik") or "").strip()
            if insider:
                distinct_insiders.add(insider)

    n_insiders = len(distinct_insiders)
    cluster_score = round(math.log1p(total_usd) * (1.0 + 0.25 * (n_insiders - 2)), 4) if n_insiders >= 2 else 0.0
    return {
        "distinct_insiders": n_insiders,
        "total_buy_usd": round(total_usd, 2),
        "cluster_buy_score": cluster_score,
    }
