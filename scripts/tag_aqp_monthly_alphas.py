from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AQP_CANDIDATES: list[dict[str, str]] = [
    {
        "alpha_id": "mL0PgNwW",
        "title": "Credit-Risk vs Operational Energy-Efficiency Residualization",
        "description": (
            "Idea: Isolate idiosyncratic shifts in long-horizon corporate credit stress that are orthogonal to "
            "structural operational energy-efficiency changes. Firms whose 10-year probability of default diverges "
            "relative to their rolling relationship with operational energy efficiency exhibit mispriced balance-sheet "
            "and capital-allocation risk within industry peers, generating a persistent cross-sectional risk-repricing signal.\n\n"
            "Rationale for data used: annualized_pd_10_year_jc7 captures long-term structural default risk over a "
            "10-year horizon, reflecting balance-sheet leverage and refinancing sensitivity rather than transient short-term "
            "noise. mdl176_energy_efficiency captures firm-level operational energy efficiency, which structurally co-moves "
            "with capital intensity and operating margin resilience. Pairing a credit-risk dataset with an operational "
            "efficiency model creates an orthogonal cross-domain signal with low crowding against standard price-volume "
            "or pure accounting factors.\n\n"
            "Rationale for operators used: vec_avg() aggregates the vector energy-efficiency field into a clean daily "
            "scalar, and ts_backfill(..., 20) preserves signal coverage across asynchronous fundamental/model update dates "
            "without look-ahead. Cross-sectional rank() followed by winsorize(..., std=3.5) normalizes both series onto "
            "comparable outlier-resistant scales prior to estimation. ts_regression(..., 60, lag=0, rettype=0) extracts "
            "the 60-day rolling residual of credit risk on energy efficiency, isolating the pure orthogonal component. "
            "Finally, group_rank(..., industry) paired with SUBINDUSTRY neutralization, decay=4, and truncation=0.08 "
            "ensures balanced peer-relative exposure, controlled turnover (12.2%), and tight drawdown (5.2%)."
        ),
    },
    {
        "alpha_id": "vRZ8ZR6z",
        "title": "Bearish-Floor Analyst Consensus Earnings Yield Regime Shift",
        "description": (
            "Idea: Capture asymmetric repricing when the most conservative sell-side earnings floor improves relative "
            "to a firm's own trailing one-year valuation regime. Rather than chasing noisy consensus mean or optimistic "
            "high EPS forecasts, upward shifts in the lowest analyst EPS estimate scaled by market capitalization signal "
            "that downside fundamental tail risk is compressing faster than equity prices adjust.\n\n"
            "Rationale for data used: anl4_afv4_eps_low represents the lowest analyst EPS estimate in the consensus "
            "distribution, acting as an institutional downside anchor that is less vulnerable to sell-side optimism bias "
            "and headline crowding. Scaling by cap converts the bearish EPS floor into a worst-case earnings yield, "
            "directly linking conservative fundamental expectations to current market valuation across USA TOP3000 equities.\n\n"
            "Rationale for operators used: Dividing anl4_afv4_eps_low by cap produces a comparable valuation yield across "
            "firms of all sizes. ts_zscore(..., 252) standardizes each stock's conservative earnings yield against its own "
            "full 1-year (252-trading-day) historical distribution, capturing regime-level fundamental improvement while "
            "filtering out static sector valuation differences. Outer rank() creates a uniform cross-sectional distribution "
            "with zero parameter bloat (only 3 operators), and SUBINDUSTRY neutralization with decay=2 and truncation=0.08 "
            "delivers ultra-low turnover (8.6%), strong margin (16.0 bps), and disciplined risk control (4.95% drawdown)."
        ),
    },
    {
        "alpha_id": "leEOmjP7",
        "title": "Deferred Employee Compensation Liability Shock & Adaptive Turnover Control",
        "description": (
            "Idea: Exploit short-horizon accounting accruals in deferred employee compensation and benefit liabilities "
            "relative to market capitalization as an early proxy for unpriced human-capital investment, retention incentives, "
            "and operating momentum. Within tightly defined subindustries, abrupt positive surprises in compensation-benefit "
            "liabilities scaled by firm value often reflect accrued performance bonuses or workforce expansion before full "
            "revenue and earnings recognition.\n\n"
            "Rationale for data used: employee_compensation_benefit_liabilities is a granular balance-sheet obligation "
            "tracking deferred wages, bonuses, and employee benefit accruals that receives far less crowded attention than "
            "headline revenue or net income. Normalizing by cap measures the economic magnitude of the human-capital "
            "accrual relative to total equity value across the USA TOP3000 universe.\n\n"
            "Rationale for operators used: ts_delta(..., 2) isolates fresh changes in the liability-to-cap ratio, and "
            "ts_zscore(..., 20) standardizes those short-term shocks against each stock's trailing 20-day volatility. "
            "group_rank(..., subindustry) enforces strict peer-group comparison so structural labor-intensity differences "
            "between sectors do not distort weights. ts_decay_linear(..., 5) smooths transient noise, while "
            "ts_target_tvr_decay(..., lambda_min=0, lambda_max=1, target_tvr=0.18) dynamically adapts decay to maintain "
            "cost-efficient turnover alongside SUBINDUSTRY neutralization and truncation=0.08 (4.16% drawdown, 2.07 Sharpe)."
        ),
    },
    {
        "alpha_id": "88VrLO3X",
        "title": "Return-Orthogonalized Closing Price Level Residual (Backup #4)",
        "description": (
            "Idea: Extract the cross-sectional price-level microstructure signal orthogonal to contemporaneous daily "
            "returns within each subindustry. By projecting out raw short-term return momentum from cross-sectionally "
            "ranked closing price levels, the residual captures persistent nominal price-tier and institutional "
            "liquidity-preference effects without taking unhedged reversal or momentum bets.\n\n"
            "Rationale for data used: closing_price_dlr2 provides clean nominal closing price levels across USA TOP3000 "
            "equities, while returns captures daily cross-sectional price movement. Orthogonalizing the former against "
            "the latter separates structural price-level positioning from transient daily return noise.\n\n"
            "Rationale for operators used: Cross-sectional rank() maps both closing_price_dlr2 and returns onto uniform "
            "distributions before vector_neut() projects out linear return exposure. group_neutralize(..., subindustry) "
            "removes peer-group price-level clustering, and ts_target_tvr_decay(..., lambda_min=0, lambda_max=1, "
            "target_tvr=0.18) with decay=2 and truncation=0.08 dynamically controls trading costs, achieving 12.9% "
            "turnover, 5.2% drawdown, and 12.4 bps margin."
        ),
    },
]


def _has_prior_aqp_tag(tags: list[str], current_tag: str) -> bool:
    cur_u = str(current_tag or "").strip().upper()
    for t in tags:
        tu = str(t or "").strip().upper()
        if tu.startswith("AQP") and tu != cur_u:
            return True
    return False


def run_aqp_tagging(*, tag: str, apply: bool = False, max_count: int = 3) -> dict[str, Any]:
    from worldquant_brain.submit_api import WorldQuantBrainClient

    client = WorldQuantBrainClient()
    if apply and (client.offline_mode or (not client.is_authenticated and not client.authenticate())):
        return {"ok": False, "error": "BRAIN_AUTH_FAILED", "tag": tag}

    results: list[dict[str, Any]] = []
    tagged_count = 0
    for item in AQP_CANDIDATES:
        if tagged_count >= max_count:
            break
        aid = item["alpha_id"]
        desc = item["description"]
        existing_tags: list[str] = []
        if apply:
            resp = client.session.get(f"{client.BASE_URL}/alphas/{aid}", timeout=20.0)
            if resp.status_code != 200:
                results.append({"alpha_id": aid, "status": "FETCH_FAILED", "http": resp.status_code})
                continue
            adata = resp.json() if resp.content else {}
            existing_tags = [str(t).strip() for t in (adata.get("tags") or []) if str(t).strip()]
            if _has_prior_aqp_tag(existing_tags, tag):
                results.append({"alpha_id": aid, "status": "SKIPPED_PRIOR_AQP_TAG", "existing_tags": existing_tags})
                continue
            merged_tags = list(dict.fromkeys(existing_tags + [tag]))
            res = client.patch_alpha_description(aid, desc, tags=merged_tags)
            results.append({"alpha_id": aid, "status": "PATCHED" if res.get("success") else "PATCH_FAILED", "merged_tags": merged_tags, "resp": res})
            if res.get("success"):
                tagged_count += 1
        else:
            results.append({
                "alpha_id": aid,
                "status": "DRY_RUN_READY",
                "tag": tag,
                "desc_chars": len(desc),
                "title": item["title"],
            })
            tagged_count += 1

    return {"ok": True, "apply": apply, "tag": tag, "tagged_count": tagged_count, "results": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Tag up to 3 USA Alphas for WorldQuant BRAIN AQP monthly cycle")
    parser.add_argument("--tag", default="AQP202612", help="Active AQP monthly tag (e.g. AQP202612 or AQP202611)")
    parser.add_argument("--apply", action="store_true", help="Actually PATCH tags and descriptions to BRAIN API")
    args = parser.parse_args()
    out = run_aqp_tagging(tag=args.tag, apply=bool(args.apply))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
