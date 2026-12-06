#!/usr/bin/env python3
"""Fuse and clean WorldQuant BRAIN KB v162 and Crypto Quant KB v66 (with wave14-wave18 deltas).

Reads:
  - BRAIN_官方知識庫與研究紀錄/worldquant_brain_official_kb_v161_clean_quant.json.gz (or _archive_superseded/)
  - Existing worldquant_brain_official_kb_v162_clean_quant.json.gz (preserves official tutorial/doc/op/dataset sections)
  - BRAIN_官方知識庫與研究紀錄/crypto_quant_kb_v65.json.gz
  - BRAIN_官方知識庫與研究紀錄/_archive_superseded/parallel_gemini_deltas/gemini_b_delta_wave14..18*.json

Outputs:
  - BRAIN_官方知識庫與研究紀錄/worldquant_brain_official_kb_v162_clean_quant.json.gz (noise < 0.5%)
  - BRAIN_官方知識庫與研究紀錄/crypto_quant_kb_v66.json.gz (noise < 1.0%)
  - Moves superseded v161 / v65 into _archive_superseded/
"""
from __future__ import annotations

import gzip
import json
import re
import shutil
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

TZ_TAIPEI = timezone(timedelta(hours=8))

BLACKLIST_DOMAINS: tuple[str, ...] = (
    "eprint.iacr.org",
    "iacr.org",
    "computer.org",
    "usenix.org",
    "drops.dagstuhl.de",
    "ndss-symposium.org",
    "petsymposium.org",
    "sigsac.org",
    "researchgate.net",
    "mdpi.com",
    "scirp.org",
    "hindawi.com",
    "scribd.com",
    "academia.edu",
    "coursehero.com",
    "chegg.com",
    "youtube.com",
    "youtu.be",
    "medium.com",
    "towardsdatascience.com",
    "investopedia.com",
    "wikipedia.org",
    "quora.com",
    "reddit.com",
    "twitter.com",
    "x.com",
    "facebook.com",
    "linkedin.com",
    "pubmed.ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "biorxiv.org",
    "medrxiv.org",
    "thelancet.com",
    "nejm.org",
    "frontiersin.org",
    "plos.org",
    "bmj.com",
)

CRYPTO_NOISE_TOPIC_RE = re.compile(
    r"\b(zero[- ]knowledge|zk[- ]?snark|zk[- ]?stark|zkp|zk[- ]?vm|zk[- ]?rollup|homomorphic|fhe|mpc|"
    r"multi[- ]party computation|secure multi[- ]party|garbled circuit|oblivious transfer|secret sharing|"
    r"post[- ]quantum|lattice[- ]based|elliptic curve|ecdsa|schnorr|bls|musig|rasta[- ]like|"
    r"merkle|verifiable delay|vdf|threshold (?:multi[- ]?)?signature|adaptor signature|ring signature|"
    r"blind signature|digital signature|key encapsulation|key generation|distributed key|block cipher|"
    r"aes|rsa|chacha20|constant[- ]time|side[- ]channel|rowhammer|encrypt(?:ed|ion)|cipher|cryptograph|"
    r"cryptanalysis|stealth address|zkauth|anonymity|zero[- ]trust|tlsnotary|"
    r"consensus|byzantine fault|bft|raft|paxos|fork choice|proof[- ]of[- ]work|proof[- ]of[- ]stake|"
    r"staking|restaking|sharding|blob|eip-\d+|bip-\d+|nip-\d+|pectra|hardfork|validator|l1 scaling|"
    r"rollup|ibc|state channel|payment channel|cross[- ]blockchain|cross[- ]chain communication|"
    r"cross[- ]chain bridge|smart contract|solidity|vyper|move language|reentrancy|fuzzing|solfuzz|"
    r"static analysis|formal verification|compcert|vulnerability|cwe|exploit|malware|ransomware|"
    r"phishing|botnet|intrusion|sybil|eclipse attack|malicious|fraud detection|anti[- ]money laundering|"
    r"aml|kyc|wallet recovery|private information retrieval|decentralized pir|oblivious|"
    r"differential(?:ly)? privat[ey]|federated (?:learning|unlearning)|network security|cybersecurity|"
    r"access control|authentication|voting|e[- ]voting|tee|trusted execution|sgx|trustzone|rtos|"
    r"cheriot|embedded device|microgrid|edge computing|cloud storage|cosmos sdk|graphprotocol|"
    r"graph-tooling|wagmi|fedimint|filecoin|storacha|farcaster|cyfrin|aderyn|noir zk|nft scam|"
    r"storage resource trading|supply chain management|provenance|traceability|process mining|"
    r"healthcare|medical|clinical|patient|covid|pandemic|cancer|tumor|diagnosis|genomic|biomedical|"
    r"esg|carbon emission|climate change|sustainability|greenhouse|solar energy|wind turbine|"
    r"smart grid|iot|vehicular|6g|5g|wireless|uav|drone|autonomous driving|lidar|image segmentation|"
    r"object detection|face recognition|protein folding|drug discovery|recommender system|fpga|asic|"
    r"kernel|operating system|compiler|tax administration|developing countries)\b",
    re.I,
)

BRAIN_NOISE_TOPIC_RE = re.compile(
    r"\b(zero[- ]knowledge|zk[- ]?snark|zk[- ]?stark|homomorphic|post[- ]quantum|lattice[- ]based|"
    r"elliptic curve|block cipher|side[- ]channel|rowhammer|cryptanalysis|smart contract vulnerab|"
    r"malware|ransomware|phishing|botnet|intrusion detection|differential(?:ly)? privat[ey]|"
    r"federated (?:learning|unlearning)|network security|cybersecurity|rtos|cheriot|"
    r"healthcare|medical|clinical|patient|covid|pandemic|cancer|tumor|diagnosis|genomic|biomedical|"
    r"protein folding|drug discovery|radiology|pathology|surgery|hospital|nursing|vaccination|"
    r"esg|carbon emission|climate change|greenhouse|solar energy|wind turbine|smart grid|iot|vehicular|"
    r"6g|5g|wireless|uav|drone|autonomous driving|lidar|image segmentation|object detection|"
    r"face recognition|fpga|asic|operating system|compiler)\b",
    re.I,
)

QUANT_WHITELIST_RE = re.compile(
    r"\b(mev|maximal extractable value|amm|automated market maker|uniswap|cpmm|clmm|"
    r"lob|limit order book|order book|orderbook|perp|perpetual futures?|perpetual swap|funding rate|"
    r"carry trade|basis trade|implied volatility|volatility skew|iv skew|25d skew|dvol|"
    r"variance risk premium|vrp|option pricing|options market|delta[- ]neutral|gamma scalping|"
    r"hawkes|kelly criterion|fractional kelly|conformal prediction|wasserstein|cvar|value at risk|"
    r"drawdown|sharpe ratio|sortino|momentum|donchian|mean reversion|stat arb|statistical arbitrage|"
    r"cointegration|pairs trading|market microstructure|slippage|market impact|almgren[- ]chriss|"
    r"optimal execution|vwap|twap|avellaneda[- ]stoikov|market making|bid[- ]ask spread|vpin|"
    r"order flow imbalance|ofi|liquidation cascade|open interest|walk[- ]forward|hurst exponent|"
    r"alpha|cross[- ]sectional|factor investing|asset pricing|earnings|fundamental|analyst forecast)\b",
    re.I,
)

CRYPTO_QUANT_RELEVANCE_RE = re.compile(
    r"\b(trading|trader|trade|market|price|return|volatility|sharpe|sortino|alpha|factor|portfolio|"
    r"risk|cvar|drawdown|kelly|hedg|arbitrage|carry|basis|funding|perp|perpetual|futures|options?|"
    r"skew|gamma|vega|implied|liquidity|order book|orderbook|lob|amm|uniswap|dex|cex|mev|"
    r"microstructure|slippage|impact|execution|vwap|twap|spread|bid|ask|inventory|market making|"
    r"momentum|trend|mean reversion|breakout|cointegration|pairs|regime|hurst|hawkes|vpin|"
    r"liquidation|open interest|deleveraging|stablecoin|depeg|binance|bybit|okx|deribit|hyperliquid|"
    r"defi|lending|yield|clearing|margin|collateral|derivatives|etf|spot|onchain|on-chain|"
    r"garch|stochastic|kalman|backtest|forecast|cross[- ]sectional|time[- ]series|bitcoin|btc|eth|"
    r"cryptocurrency markets?|tokenization|quantile|connectedness|spillover|asset pricing|macroeconomic)\b",
    re.I,
)

BRAIN_QUANT_RELEVANCE_RE = re.compile(
    r"\b(alpha|factor|equity|equities|stock|stocks|asset pricing|portfolio|return|sharpe|sortino|"
    r"momentum|reversion|reversal|value|growth|quality|profitability|accrual|earnings|analyst|"
    r"forecast|revision|surprise|pead|fundamental|financial statement|balance sheet|cash flow|"
    r"volatility|variance|option|skew|implied|iv|vrp|hedg|risk|drawdown|var|cvar|covariance|"
    r"correlation|shrinkage|cross[- ]section|panel|neutraliz|regression|backtest|overfit|deflated|"
    r"multiple testing|fdr|fwer|turnover|transaction cost|slippage|market impact|execution|liquidity|"
    r"order book|microstructure|macro|interest rate|inflation|yield curve|credit|spread|carry|"
    r"regime|changepoint|bayesian|machine learning|gradient boosting|lightgbm|neural|transformer|"
    r"reinforcement learning|econometric|time[- ]series|quantile|worldquant|brain|fastexpr)\b",
    re.I,
)


def _host_of(url: str) -> str:
    return urllib.parse.urlparse(str(url or "").lower()).netloc.replace("www.", "")


def _is_blacklisted_domain(url: str) -> bool:
    h = _host_of(url)
    if not h:
        return False
    return any(h == b or h.endswith("." + b) for b in BLACKLIST_DOMAINS)


def _normalize_url(url: str) -> str:
    u = str(url or "").strip().lower()
    u = re.sub(r"^https?://(www\.)?", "", u).rstrip("/")
    u = re.sub(r"[?&](utm_[^&]+|fbclid=[^&]+)", "", u)
    m = re.search(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?", u)
    if m:
        return f"arxiv:{m.group(1)}"
    return u


def _normalize_title(title: str) -> str:
    t = str(title or "").lower()
    t = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", t).strip()
    return t


def is_clean_crypto_item(item: dict[str, Any]) -> tuple[bool, str]:
    url = str(item.get("url") or "")
    if _is_blacklisted_domain(url):
        return False, "domain_blacklist"
    title = str(item.get("title") or "")
    kf = str(item.get("key_finding") or "")
    blob = " ".join(
        str(item.get(k) or "")
        for k in ("title", "track", "venue", "key_finding", "implementation_rule", "summary")
    )
    wl = bool(QUANT_WHITELIST_RE.search(f"{title} {kf}"))
    if CRYPTO_NOISE_TOPIC_RE.search(blob):
        return (True, "whitelist_protected") if wl else (False, "topic_noise")
    if not wl and not CRYPTO_QUANT_RELEVANCE_RE.search(blob):
        return False, "non_trading_irrelevant"
    return True, "whitelist" if wl else "clean_quant"


def is_clean_brain_item(item: dict[str, Any]) -> tuple[bool, str]:
    url = str(item.get("url") or "")
    if _is_blacklisted_domain(url):
        return False, "domain_blacklist"
    title = str(item.get("title") or "")
    kf = str(item.get("key_finding") or "")
    blob = " ".join(
        str(item.get(k) or "")
        for k in ("title", "track", "venue", "key_finding", "implementation_rule", "summary")
    )
    wl = bool(QUANT_WHITELIST_RE.search(f"{title} {kf}"))
    if BRAIN_NOISE_TOPIC_RE.search(blob):
        return (True, "whitelist_protected") if wl else (False, "topic_noise")
    if not wl and not BRAIN_QUANT_RELEVANCE_RE.search(blob):
        return False, "non_quant_irrelevant"
    return True, "whitelist" if wl else "clean_quant"


def _dedup_key(item: dict[str, Any]) -> tuple[str, str]:
    return _normalize_url(str(item.get("url") or "")), _normalize_title(str(item.get("title") or ""))


def _audit_crypto_noise(items: list[dict[str, Any]]) -> float:
    if not items:
        return 0.0
    noisy = sum(1 for it in items if not is_clean_crypto_item(it)[0])
    return round(noisy / len(items) * 100.0, 4)


def _audit_brain_noise(items: list[dict[str, Any]]) -> float:
    if not items:
        return 0.0
    noisy = sum(1 for it in items if not is_clean_brain_item(it)[0])
    return round(noisy / len(items) * 100.0, 4)


def _write_gzip_json_verified(path: Path, payload: dict[str, Any]) -> int:
    tmp = path.with_suffix(".gz.tmp")
    raw_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    with gzip.open(tmp, "wb", compresslevel=6) as gz:
        gz.write(raw_bytes)
    with gzip.open(tmp, "rt", encoding="utf-8") as gz_check:
        parsed = json.load(gz_check)
    if not isinstance(parsed, dict):
        raise ValueError(f"Gzip verification failed for {path}")
    tmp.replace(path)
    return path.stat().st_size


def _load_deltas(deltas_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    wave_files: list[Path] = []
    for w in ("wave14", "wave15", "wave16", "wave17", "wave18"):
        wave_files.extend(sorted(deltas_dir.glob(f"*{w}*.json")))
    brain_items: list[dict[str, Any]] = []
    crypto_items: list[dict[str, Any]] = []
    loaded_names: list[str] = []
    for wf in wave_files:
        loaded_names.append(wf.name)
        data = json.loads(wf.read_text(encoding="utf-8"))
        for it in data.get("new_brain", []) or []:
            if isinstance(it, dict):
                brain_items.append(dict(it))
        for it in data.get("new_crypto", []) or []:
            if isinstance(it, dict):
                crypto_items.append(dict(it))
    return brain_items, crypto_items, loaded_names


def fuse_and_clean(kb_dir: Path) -> dict[str, Any]:
    archive_dir = kb_dir / "_archive_superseded"
    archive_dir.mkdir(parents=True, exist_ok=True)
    deltas_dir = archive_dir / "parallel_gemini_deltas"

    v161_root = kb_dir / "worldquant_brain_official_kb_v161_clean_quant.json.gz"
    v161_arch = archive_dir / "worldquant_brain_official_kb_v161_clean_quant.json.gz"
    v162_root = kb_dir / "worldquant_brain_official_kb_v162_clean_quant.json.gz"
    v162_arch = archive_dir / "worldquant_brain_official_kb_v162_clean_quant.json.gz"
    v163_path = kb_dir / "worldquant_brain_official_kb_v163_clean_quant.json.gz"
    v65_root = kb_dir / "crypto_quant_kb_v65.json.gz"
    v65_arch = archive_dir / "crypto_quant_kb_v65.json.gz"
    v66_path = kb_dir / "crypto_quant_kb_v66.json.gz"

    v161_src = v161_root if v161_root.exists() else v161_arch
    v65_src = v65_root if v65_root.exists() else v65_arch
    if not v161_src.exists():
        raise FileNotFoundError(f"Missing v161 KB: {v161_src}")
    if not v65_src.exists():
        raise FileNotFoundError(f"Missing v65 KB: {v65_src}")

    with gzip.open(v161_src, "rt", encoding="utf-8") as f:
        brain_kb = json.load(f)
    v162_src = v162_root if v162_root.exists() else v162_arch
    if v162_src.exists():
        with gzip.open(v162_src, "rt", encoding="utf-8") as f:
            existing_v162 = json.load(f)
        for k, v in existing_v162.items():
            if k not in brain_kb:
                brain_kb[k] = v

    with gzip.open(v65_src, "rt", encoding="utf-8") as f:
        crypto_kb = json.load(f)

    delta_brain_raw, delta_crypto_raw, loaded_waves = _load_deltas(deltas_dir)

    # --- 1. Clean & Deduplicate Crypto KB -> v66 ---
    crypto_pre_raw = list(crypto_kb.get("papers", [])) + delta_crypto_raw
    crypto_pre_noise_pct = _audit_crypto_noise(crypto_pre_raw)
    seen_c_urls: set[str] = set()
    seen_c_titles: set[str] = set()
    crypto_kept: list[dict[str, Any]] = []
    crypto_stats: dict[str, int] = {
        "domain_blacklist": 0,
        "topic_noise": 0,
        "non_trading_irrelevant": 0,
        "duplicates_dropped": 0,
        "whitelist_protected": 0,
    }
    for it in crypto_pre_raw:
        if not isinstance(it, dict):
            continue
        ok, reason = is_clean_crypto_item(it)
        if not ok:
            crypto_stats[reason] = crypto_stats.get(reason, 0) + 1
            continue
        if reason == "whitelist_protected":
            crypto_stats["whitelist_protected"] += 1
        nu, nt = _dedup_key(it)
        if (nu and nu in seen_c_urls) or (nt and nt in seen_c_titles):
            crypto_stats["duplicates_dropped"] += 1
            continue
        if nu:
            seen_c_urls.add(nu)
        if nt:
            seen_c_titles.add(nt)
        crypto_kept.append(it)

    now_taipei = datetime.now(TZ_TAIPEI).isoformat()
    crypto_v66 = dict(crypto_kb)
    crypto_v66["kb_name"] = "crypto_quant_kb_v66"
    crypto_v66["version"] = "v66"
    crypto_v66["kb_version"] = "v66"
    crypto_v66["updated_at_taipei"] = now_taipei
    crypto_v66["papers"] = crypto_kept
    crypto_v66["total_papers"] = len(crypto_kept)
    crypto_v66["total_unique_papers"] = len(crypto_kept)
    crypto_v66["v66_fusion_hygiene"] = {
        "fused_at_taipei": now_taipei,
        "waves_fused": loaded_waves,
        "pre_clean_count": len(crypto_pre_raw),
        "post_clean_count": len(crypto_kept),
        "pre_clean_noise_pct": crypto_pre_noise_pct,
        "post_clean_noise_pct": _audit_crypto_noise(crypto_kept),
        "filter_stats": crypto_stats,
    }
    v66_bytes = _write_gzip_json_verified(v66_path, crypto_v66)

    # --- 2. Clean & Deduplicate BRAIN KB -> v162 ---
    brain_paper_keys = ("papers", "net_new_papers", "V76_papers", "V77_papers", "V78_R2_R3_papers", "V79_R1_R3_papers")
    seen_b_urls: set[str] = set()
    seen_b_titles: set[str] = set()
    brain_raw_all: list[dict[str, Any]] = []
    brain_kept_all: list[dict[str, Any]] = []
    brain_stats: dict[str, int] = {
        "domain_blacklist": 0,
        "topic_noise": 0,
        "non_quant_irrelevant": 0,
        "duplicates_dropped": 0,
        "whitelist_protected": 0,
    }

    for section_key, section_val in list(brain_kb.items()):
        if not isinstance(section_val, dict):
            continue
        for list_key in brain_paper_keys:
            items = section_val.get(list_key)
            if not isinstance(items, list):
                continue
            cleaned_list: list[dict[str, Any]] = []
            for it in items:
                if not isinstance(it, dict):
                    continue
                brain_raw_all.append(it)
                ok, reason = is_clean_brain_item(it)
                if not ok:
                    brain_stats[reason] = brain_stats.get(reason, 0) + 1
                    continue
                if reason == "whitelist_protected":
                    brain_stats["whitelist_protected"] += 1
                nu, nt = _dedup_key(it)
                if (nu and nu in seen_b_urls) or (nt and nt in seen_b_titles):
                    brain_stats["duplicates_dropped"] += 1
                    continue
                if nu:
                    seen_b_urls.add(nu)
                if nt:
                    seen_b_titles.add(nt)
                cleaned_list.append(it)
                brain_kept_all.append(it)
            section_val[list_key] = cleaned_list

    # Also fuse wave14-wave18 new_brain cleanly into a dedicated v162 section
    wave_brain_kept: list[dict[str, Any]] = []
    for it in delta_brain_raw:
        brain_raw_all.append(it)
        ok, reason = is_clean_brain_item(it)
        if not ok:
            brain_stats[reason] = brain_stats.get(reason, 0) + 1
            continue
        if reason == "whitelist_protected":
            brain_stats["whitelist_protected"] += 1
        nu, nt = _dedup_key(it)
        if (nu and nu in seen_b_urls) or (nt and nt in seen_b_titles):
            brain_stats["duplicates_dropped"] += 1
            continue
        if nu:
            seen_b_urls.add(nu)
        if nt:
            seen_b_titles.add(nt)
        wave_brain_kept.append(it)
        brain_kept_all.append(it)

    brain_pre_noise_pct = _audit_brain_noise(brain_raw_all)
    brain_kb["version"] = "v163_clean_quant"
    brain_kb["kb_version"] = "v163_clean_quant"
    brain_kb["updated_at_taipei"] = now_taipei
    brain_kb["v163_wave14_to_wave18_quant_fusion"] = {
        "fused_at_taipei": now_taipei,
        "waves_fused": loaded_waves,
        "net_new_papers_count": len(wave_brain_kept),
        "papers": wave_brain_kept,
    }
    live_catalog_path = Path(r"C:\quant_envs\state\brain_live_catalog_full.json.gz")
    if live_catalog_path.exists():
        with gzip.open(live_catalog_path, "rt", encoding="utf-8") as f:
            brain_kb["live_api_complete_catalog_2026_12_06"] = json.load(f)
    brain_kb["v163_clean_quant_hygiene_audit"] = {
        "pre_clean_paper_count": len(brain_raw_all),
        "post_clean_paper_count": len(brain_kept_all),
        "pre_clean_noise_pct": brain_pre_noise_pct,
        "post_clean_noise_pct": _audit_brain_noise(brain_kept_all),
        "filter_stats": brain_stats,
    }
    v163_bytes = _write_gzip_json_verified(v163_path, brain_kb)

    # Archive superseded v161 / v162 / v65 if still at KB root
    archived_files: list[str] = []
    for old_path, arch_path in ((v161_root, v161_arch), (v162_root, v162_arch), (v65_root, v65_arch)):
        if old_path.exists():
            shutil.move(str(old_path), str(arch_path))
            archived_files.append(old_path.name)

    return {
        "v163_path": str(v163_path),
        "v163_bytes": v163_bytes,
        "v163_pre_clean_count": len(brain_raw_all),
        "v163_post_clean_count": len(brain_kept_all),
        "v163_wave_added": len(wave_brain_kept),
        "v163_pre_noise_pct": brain_pre_noise_pct,
        "v163_post_noise_pct": _audit_brain_noise(brain_kept_all),
        "v163_stats": brain_stats,
        "live_catalog_fused": live_catalog_path.exists(),
        "v66_path": str(v66_path),
        "v66_bytes": v66_bytes,
        "v66_pre_clean_count": len(crypto_pre_raw),
        "v66_post_clean_count": len(crypto_kept),
        "v66_pre_noise_pct": crypto_pre_noise_pct,
        "v66_post_noise_pct": _audit_crypto_noise(crypto_kept),
        "v66_stats": crypto_stats,
        "waves_fused": loaded_waves,
        "archived_to_superseded": archived_files,
    }


def main() -> int:
    kb_dir = Path(__file__).resolve().parent.parent / "BRAIN_官方知識庫與研究紀錄"
    summary = fuse_and_clean(kb_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
