"""Read-only 10-region WorldQuant BRAIN Live Catalog Crawler.

Safety:
- GET and OPTIONS requests ONLY. Never calls POST /authentication, POST /simulations, or submit endpoints.
- Never prints or logs cookies.t or .env secrets.
- If GET /users/self returns 401, gracefully skips without aborting (exit 0).
"""

from __future__ import annotations

import gzip
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

BASE_URL = "https://api.worldquantbrain.com"
STATE_DIR = Path(os.environ.get("QUANT_LOCAL_STATE_DIR", r"C:\quant_envs\state"))
COOKIE_PATH = STATE_DIR / "brain_session_cookies.json"
CATALOG_OUT_PATH = STATE_DIR / "brain_live_catalog_full.json.gz"
ACTIVE_PNL_OUT_PATH = STATE_DIR / "active_alphas_pnl_cache.json.gz"

REQUEST_SPACING_SEC = 0.25
MAX_429_RETRIES = 3

REGION_CONFIGS: list[dict[str, Any]] = [
    {"region": "USA", "universe": "TOP3000", "delay": 1},
    {"region": "USA", "universe": "TOP3000", "delay": 0},
    {"region": "JPN", "universe": "TOP1600", "delay": 1},
    {"region": "AMR", "universe": "TOP600", "delay": 1},
    {"region": "GBR", "universe": "TOP700", "delay": 1},
    {"region": "EUR", "universe": "TOP2500", "delay": 1},
    {"region": "DEU", "universe": "TOP500", "delay": 1},
    {"region": "ASI", "universe": "MINVOL1M", "delay": 1},
    {"region": "IND", "universe": "TOP500", "delay": 1},
    {"region": "GLB", "universe": "TOP3000", "delay": 1},
    {"region": "CHN", "universe": "TOP2000U", "delay": 1},
]


class BrainReadOnlyClient:
    """Single-threaded, rate-limited GET/OPTIONS client for BRAIN API."""

    def __init__(self, token: str) -> None:
        self.session = requests.Session()
        self.session.cookies.set("t", token, domain=".worldquantbrain.com")
        self.session.headers.update({"Accept": "application/json"})
        self._last_req_ts = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < REQUEST_SPACING_SEC:
            time.sleep(REQUEST_SPACING_SEC - elapsed)
        self._last_req_ts = time.monotonic()

    def request(self, method: str, path_or_url: str, params: dict[str, Any] | None = None) -> requests.Response:
        if method.upper() not in ("GET", "OPTIONS"):
            raise ValueError(f"Disallowed HTTP method {method!r}: read-only client supports GET/OPTIONS only.")
        url = path_or_url if path_or_url.startswith("http") else f"{BASE_URL}{path_or_url}"
        for attempt in range(MAX_429_RETRIES + 1):
            self._throttle()
            resp = self.session.request(method.upper(), url, params=params, timeout=30)
            if resp.status_code == 429 and attempt < MAX_429_RETRIES:
                retry_after = resp.headers.get("Retry-After")
                wait_sec = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else (2.0 ** (attempt + 1))
                time.sleep(min(wait_sec, 30.0))
                continue
            return resp
        return resp


def _load_cookie_token() -> str | None:
    if not COOKIE_PATH.exists():
        return None
    try:
        data = json.loads(COOKIE_PATH.read_text(encoding="utf-8"))
        cookies = data.get("cookies") if isinstance(data.get("cookies"), dict) else data
        token = cookies.get("t") if isinstance(cookies, dict) else None
        return str(token) if token else None
    except Exception:
        return None


def _write_json_gz(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    with gzip.open(path, "wb") as fh:
        fh.write(raw)


def _fetch_paginated(client: BrainReadOnlyClient, path: str, params: dict[str, Any] | None = None, limit: int = 50) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    offset = 0
    base_params = dict(params or {})
    while True:
        q = {**base_params, "limit": limit, "offset": offset}
        resp = client.request("GET", path, params=q)
        if resp.status_code != 200:
            break
        data = resp.json()
        batch = data.get("results", [])
        if not batch:
            break
        results.extend(batch)
        count = data.get("count")
        offset += len(batch)
        if count is not None and offset >= int(count):
            break
        if len(batch) < limit:
            break
    return results


def main() -> int:
    token = _load_cookie_token()
    if not token:
        print(f"[crawler] Cookie file missing or no token at {COOKIE_PATH}; skipping gracefully.")
        return 0

    client = BrainReadOnlyClient(token)
    self_resp = client.request("GET", "/users/self")
    if self_resp.status_code == 401:
        print("[crawler] GET /users/self returned 401 (session expired); skipping gracefully without aborting.")
        return 0
    if self_resp.status_code != 200:
        print(f"[crawler] GET /users/self returned {self_resp.status_code}; skipping gracefully.")
        return 0

    print("[crawler] Session verified (GET /users/self -> 200).")

    # 1. OPTIONS /simulations
    sim_options: dict[str, Any] = {}
    opt_resp = client.request("OPTIONS", "/simulations")
    if opt_resp.status_code == 200:
        sim_options = opt_resp.json()
    print(f"[crawler] OPTIONS /simulations -> {opt_resp.status_code}")

    # 2. GET /operators
    operators: list[dict[str, Any]] = []
    op_resp = client.request("GET", "/operators")
    if op_resp.status_code == 200:
        op_data = op_resp.json()
        operators = op_data if isinstance(op_data, list) else op_data.get("results", [])
    print(f"[crawler] Operators fetched: {len(operators)}")

    # 3. GET /data-sets across 10 regions + GET /data-fields for high-value datasets
    datasets_by_region: dict[str, list[dict[str, Any]]] = {}
    fields_by_dataset: dict[str, list[dict[str, Any]]] = {}
    seen_dataset_ids: set[str] = set()

    for cfg in REGION_CONFIGS:
        key = f"{cfg['region']}_{cfg['universe']}_D{cfg['delay']}"
        ds_list = _fetch_paginated(
            client,
            "/data-sets",
            params={
                "instrumentType": "EQUITY",
                "region": cfg["region"],
                "universe": cfg["universe"],
                "delay": cfg["delay"],
            },
            limit=50,
        )
        datasets_by_region[key] = ds_list
        print(f"[crawler] Datasets {key}: {len(ds_list)}")

        # Select valueScore >= 2 or top 15 by pyramidMultiplier/valueScore
        ranked = sorted(
            ds_list,
            key=lambda d: (
                float(d.get("valueScore") or 0),
                float((d.get("pyramidMultiplier") or 0) if isinstance(d.get("pyramidMultiplier"), (int, float)) else 0),
            ),
            reverse=True,
        )
        target_ds = [d for d in ranked if float(d.get("valueScore") or 0) >= 2.0]
        if len(target_ds) < 15:
            existing_ids = {d.get("id") for d in target_ds}
            for d in ranked:
                if d.get("id") not in existing_ids:
                    target_ds.append(d)
                if len(target_ds) >= 15:
                    break

        for ds in target_ds:
            ds_id = str(ds.get("id") or "")
            if not ds_id or ds_id in seen_dataset_ids:
                continue
            seen_dataset_ids.add(ds_id)
            f_list = _fetch_paginated(
                client,
                "/data-fields",
                params={
                    "instrumentType": "EQUITY",
                    "region": cfg["region"],
                    "universe": cfg["universe"],
                    "delay": cfg["delay"],
                    "dataset.id": ds_id,
                },
                limit=50,
            )
            f_sorted = sorted(f_list, key=lambda f: float(f.get("coverage") or 0), reverse=True)[:200]
            fields_by_dataset[ds_id] = f_sorted

    # 4. Read-only probes: Pyramid Multipliers, Competitions, Power Pool Themes
    probes: dict[str, Any] = {}
    for probe_name, probe_path in [
        ("pyramid_multipliers", "/users/self/pyramid-multipliers"),
        ("competitions", "/competitions"),
        ("power_pool_themes", "/power-pool-themes"),
    ]:
        p_resp = client.request("GET", probe_path)
        if p_resp.status_code in (403, 404):
            print(f"[crawler] Probe {probe_path} -> {p_resp.status_code} (skipped)")
            probes[probe_name] = {"status": p_resp.status_code, "data": None}
        elif p_resp.status_code == 200:
            probes[probe_name] = {"status": 200, "data": p_resp.json()}
            print(f"[crawler] Probe {probe_path} -> 200")
        else:
            probes[probe_name] = {"status": p_resp.status_code, "data": None}
            print(f"[crawler] Probe {probe_path} -> {p_resp.status_code}")

    catalog_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "region_configs": REGION_CONFIGS,
        "simulation_options": sim_options,
        "operators": operators,
        "datasets_by_region": datasets_by_region,
        "fields_by_dataset": fields_by_dataset,
        "probes": probes,
    }
    _write_json_gz(CATALOG_OUT_PATH, catalog_payload)

    # 5. GET /users/self/alphas?status=ACTIVE
    active_alphas = _fetch_paginated(client, "/users/self/alphas", params={"status": "ACTIVE"}, limit=50)
    is_checks_thresholds: list[dict[str, Any]] = []
    pnl_cache: list[dict[str, Any]] = []
    for alpha in active_alphas:
        is_block = alpha.get("is") or {}
        pnl_cache.append(
            {
                "id": alpha.get("id"),
                "region": (alpha.get("settings") or {}).get("region"),
                "universe": (alpha.get("settings") or {}).get("universe"),
                "delay": (alpha.get("settings") or {}).get("delay"),
                "sharpe": is_block.get("sharpe"),
                "fitness": is_block.get("fitness"),
                "turnover": is_block.get("turnover"),
                "returns": is_block.get("returns"),
                "drawdown": is_block.get("drawdown"),
                "checks": is_block.get("checks", []),
            }
        )
        for chk in is_block.get("checks", []) or []:
            is_checks_thresholds.append(
                {
                    "name": chk.get("name"),
                    "result": chk.get("result"),
                    "limit": chk.get("limit"),
                    "value": chk.get("value"),
                }
            )

    _write_json_gz(
        ACTIVE_PNL_OUT_PATH,
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "active_count": len(active_alphas),
            "is_checks_thresholds": is_checks_thresholds,
            "active_alphas": pnl_cache,
        },
    )

    total_datasets = sum(len(v) for v in datasets_by_region.values())
    print(
        f"[crawler] Done. datasets={total_datasets}, unique_ds_fields={len(fields_by_dataset)}, "
        f"operators={len(operators)}, active_alphas={len(active_alphas)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
