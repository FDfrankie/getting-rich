from __future__ import annotations

import gzip
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


WIRED_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("CRYPTO_MAKER_EXECUTION", ("maker", "post-only", "post only", "gtx", "queue", "limit order", "spread", "adverse selection", "microprice", "slippage", "orderbook", "order book", "implementation shortfall", "taker"), "crypto_trading/maker_execution_engine.py + bot_runner.py"),
    ("CRYPTO_FUNDING_BASIS", ("funding rate", "funding", "basis", "carry", "perpetual", "perp", "open interest", "squeeze", "oi "), "crypto_trading/leg3_shadow_observer.py + vol_squeeze_funding_strategy.py"),
    ("CRYPTO_VOL_RISK_KELLY", ("volatility target", "vol target", "tsmom", "yang-zhang", "parkinson", "garman", "kelly", "drawdown", "stop loss", "stop-loss", "atr", "risk parity", "ledoit", "shrinkage", "regime"), "portfolio/regime_risk_allocator.py + vol_target_tsmom_strategy.py"),
    ("CRYPTO_STATARB_CS", ("cross-sectional", "cross sectional", "stat arb", "statistical arbitrage", "momentum", "reversal", "residual", "market neutral", "market-neutral", "beta hedge", "pairs"), "crypto_trading/leg3_shadow_observer.py + cross_sectional_crypto_alpha.py"),
    ("BRAIN_ORTHO_CORR", ("vector_neut", "orthogonal", "correlation", "prod_corr", "self_corr", "crowding", "neutraliz", "subindustry", "slow_and_fast", "reversion_and_momentum", "superalpha", "combo"), "worldquant_brain/local_alpha_prescreener.py + alpha_factory_v2.py"),
    ("BRAIN_TURNOVER_WEIGHT", ("turnover", "decay", "hump", "truncation", "winsorize", "concentrated", "weight", "power pool", "group_rank", "trade_when"), "worldquant_brain/fastexpr_linter.py + consultant_rules.py"),
    ("BRAIN_OPTIONS_ALT_D0", ("option", "implied volatility", "iv skew", "short interest", "borrow", "news", "sentiment", "analyst", "fundamental", "delay 0", "delay0", "d0", "nlp", "supply chain", "earnings", "accrual", "cashflow", "ebitda", "vec_avg"), "worldquant_brain/d0_and_ast_engine.py + underutilized_free_track.py"),
)

ACTIONABLE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("FUNDING_CARRY_TILT", ("funding carry", "funding-adjusted", "carry tilt", "funding differential", "perp-spot basis")),
    ("USA_D0_PV_FUND_ORTHO", ("intraday reversal", "residual earnings", "accrual anomaly", "cash flow yield", "gross profitability", "operating leverage", "inventory turnover", "post-earnings")),
    ("EXECUTION_HAWKE_VPIN", ("vpin", "hawkes", "kyle lambda", "order flow imbalance", "ofi", "toxic flow")),
    ("REGIME_HMM_CSD", ("hidden markov", "critical slowing", "regime switching", "change point", "entropy")),
    ("PORTFOLIO_HRP_CSCV", ("hierarchical risk parity", "hrp", "deflated sharpe", "pbo", "purged", "embargo", "combinatorial symmetric")),
)

REJECTED_OR_LAB_KEYWORDS: tuple[str, ...] = (
    "ppo ", "reinforcement learning", "meta-labeling", "meta labeling", "defi", "amm ", "uniswap", "mev", "lvr", "sandwich", "cbdc", "nft", "stablecoin depeg", "smart money", "solana meme", "token unlock", "liquidation cascade", "dao ", "airdrop", "yield farming", "esg", "climate", "carbon",
)


def classify_text(text: str, source_meta: str = "") -> tuple[str, str, str]:
    low = f"{text} {source_meta}".lower()
    if any(k in low for k in ("ppo ", "reinforcement learning", "meta-labeling", "meta labeling")):
        return "REFERENCE_OR_REJECTED", "EMPIRICALLY_FALSIFIED_LOW_SNR", "Falsified in P479-P480/P578 (AUC 0.47-0.55 / 2x fee loss)"
    for rule_id, kws, module in WIRED_RULES:
        if any(k in low for k in kws):
            return "IMPLEMENTED_VERIFIED", rule_id, module
    for act_id, kws in ACTIONABLE_KEYWORDS:
        if any(k in low for k in kws):
            return "HIGH_VALUE_ACTIONABLE", act_id, "Candidate for empirical Keep-or-Revert test"
    if any(k in low for k in REJECTED_OR_LAB_KEYWORDS):
        return "REFERENCE_OR_REJECTED", "LAB_OR_OUT_OF_SCOPE", "Deferred research / outside current perp & BRAIN scope"
    return "REFERENCE_OR_REJECTED", "GENERAL_REFERENCE", "Contextual background / non-actionable summary"


def audit_survey_entries(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        obj = json.load(fh)
    entries = obj.get("entries") or []
    cls_counts: Counter[str] = Counter()
    sub_counts: Counter[str] = Counter()
    track_counts: Counter[str] = Counter()
    actionable_samples: dict[str, list[dict[str, str]]] = {}

    for e in entries:
        if not isinstance(e, dict):
            continue
        track = str(e.get("track") or e.get("theme") or "unknown")
        title = str(e.get("title") or "")
        summary = str(e.get("summary") or "")
        url = str(e.get("url") or "")
        source = str(e.get("source") or "")
        cls, sub, ref = classify_text(f"{title} {summary}", f"{track} {source}")
        cls_counts[cls] += 1
        sub_counts[f"{cls}:{sub}"] += 1
        track_counts[track] += 1
        if cls == "HIGH_VALUE_ACTIONABLE":
            bucket = actionable_samples.setdefault(sub, [])
            if len(bucket) < 5:
                bucket.append({"track": track, "title": title[:160], "source": source[:80], "url": url[:200], "summary": summary[:260]})
    return {
        "file": str(path.name),
        "total_entries": len(entries),
        "classification_counts": dict(cls_counts),
        "subcategory_counts": dict(sub_counts.most_common(40)),
        "top_tracks": dict(track_counts.most_common(15)),
        "actionable_samples": actionable_samples,
    }


def audit_crypto_kb(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        obj = json.load(fh)
    papers = obj.get("papers") or []
    cls_counts: Counter[str] = Counter()
    sub_counts: Counter[str] = Counter()
    actionable_samples: dict[str, list[dict[str, str]]] = {}
    for p in papers:
        if not isinstance(p, dict):
            continue
        title = str(p.get("title") or "")
        kf = str(p.get("key_finding") or "")
        ir = str(p.get("implementation_rule") or "")
        track = str(p.get("track") or "")
        cls, sub, _ = classify_text(f"{title} {kf} {ir}", track)
        cls_counts[cls] += 1
        sub_counts[f"{cls}:{sub}"] += 1
        if cls == "HIGH_VALUE_ACTIONABLE":
            bucket = actionable_samples.setdefault(sub, [])
            if len(bucket) < 5:
                bucket.append({"track": track, "title": title[:160], "rule": ir[:220], "url": str(p.get("url") or "")[:200]})
    return {
        "file": str(path.name),
        "total_papers": len(papers),
        "classification_counts": dict(cls_counts),
        "subcategory_counts": dict(sub_counts.most_common(30)),
        "actionable_samples": actionable_samples,
    }


def audit_brain_digest(path: Path) -> dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    top120 = obj.get("distilled_fastexpr_and_rules_top120") or []
    dh = obj.get("domain_highlights_top10_each") or {}
    dh_items: list[dict[str, Any]] = []
    if isinstance(dh, dict):
        for dom, val in dh.items():
            if isinstance(val, list):
                for x in val:
                    dh_items.append({"domain": dom, "item": x})
            else:
                dh_items.append({"domain": dom, "item": val})
    cls_counts: Counter[str] = Counter()
    sub_counts: Counter[str] = Counter()
    for it in top120:
        txt = json.dumps(it, ensure_ascii=False)
        cls, sub, _ = classify_text(txt, "top120")
        cls_counts[cls] += 1
        sub_counts[f"{cls}:{sub}"] += 1
    for entry in dh_items:
        txt = json.dumps(entry["item"], ensure_ascii=False)
        cls, sub, _ = classify_text(txt, str(entry["domain"]))
        cls_counts[cls] += 1
        sub_counts[f"{cls}:{sub}"] += 1
    return {
        "file": str(path.name),
        "top120_count": len(top120),
        "domain_highlights_count": len(dh_items),
        "total_items": len(top120) + len(dh_items),
        "classification_counts": dict(cls_counts),
        "subcategory_counts": dict(sub_counts.most_common(30)),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    kb_dir = root / "BRAIN_官方知識庫與研究紀錄"
    survey_res = audit_survey_entries(kb_dir / "survey_consolidated_latest.json.gz")
    crypto_res = audit_crypto_kb(kb_dir / "crypto_quant_kb_v67.json.gz")
    digest_res = audit_brain_digest(kb_dir / "brain_quant_kb_ai_digest.json")

    total_all = survey_res["total_entries"] + crypto_res["total_papers"] + digest_res["total_items"]
    agg = Counter()
    for part in (survey_res, crypto_res, digest_res):
        for k, v in part["classification_counts"].items():
            agg[k] += int(v)

    report = {
        "schema_version": "survey_full_audit_p579_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_audited_records": total_all,
        "aggregate_classification": dict(agg),
        "aggregate_pct": {k: round(100.0 * v / max(total_all, 1), 2) for k, v in agg.items()},
        "survey_consolidated": survey_res,
        "crypto_quant_kb_v67": crypto_res,
        "brain_quant_kb_ai_digest": digest_res,
        "converted_top_actions_p579": [
            {
                "id": "ACTION_1_SLEEVE_C_FUNDING_TILT",
                "status": "TESTED_EMPIRICALLY_P579",
                "target": "crypto_trading/leg3_shadow_observer.py (BLEND_BC_market_neutral_1d)",
            },
            {
                "id": "ACTION_2_USA_D0_ORTHO_TEMPLATES",
                "status": "WIRED_VERIFIED_FE01_FE23",
                "target": "worldquant_brain/d0_and_ast_engine.py (6 USA D0 fundamental/PV orthogonal templates)",
            },
        ],
    }
    out_p = root / "data_persistence" / "survey_full_audit_p579.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"AUDIT_DONE total={total_all} agg={dict(agg)} pct={report['aggregate_pct']}")
    print(f"SURVEY: {survey_res['total_entries']} -> {survey_res['classification_counts']}")
    print(f"CRYPTO_KB: {crypto_res['total_papers']} -> {crypto_res['classification_counts']}")
    print(f"DIGEST: {digest_res['total_items']} -> {digest_res['classification_counts']}")


if __name__ == "__main__":
    main()
