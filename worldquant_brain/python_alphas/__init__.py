"""Verified WorldQuant BRAIN Python Alpha catalog (P251)."""
from __future__ import annotations

from pathlib import Path

PYTHON_ALPHA_DIR = Path(__file__).resolve().parent

ALPHA_CATALOG: list[dict[str, str]] = [
    {
        "id": "py_alpha_00_smoke_mean_reversion",
        "file": "py_alpha_00_smoke_mean_reversion.py",
        "region": "USA",
        "universe": "TOP3000",
        "role": "smoke",
        "description": "Official minimal @alpha mean-reversion smoke test",
    },
    {
        "id": "py_alpha_01_stateful_ewma_vol_reversion",
        "file": "py_alpha_01_stateful_ewma_vol_reversion.py",
        "region": "USA",
        "universe": "TOP3000",
        "role": "candidate",
        "description": "Stateful EWMA volatility-regime adaptive mean reversion with turnover damping",
    },
    {
        "id": "py_alpha_02_stateful_online_beta_residual",
        "file": "py_alpha_02_stateful_online_beta_residual.py",
        "region": "USA",
        "universe": "TOP3000",
        "role": "candidate",
        "description": "Online recursive market-beta residual weighted by log volume surprise",
    },
    {
        "id": "py_alpha_03_stateful_asymmetric_drawdown_rebound",
        "file": "py_alpha_03_stateful_asymmetric_drawdown_rebound.py",
        "region": "USA",
        "universe": "TOP3000",
        "role": "candidate",
        "description": "Stateful asymmetric peak-drawdown stress and split-invariant VWAP rebound",
    },
]


def load_alpha_source(alpha_id: str) -> str:
    for item in ALPHA_CATALOG:
        if item["id"] == alpha_id:
            return (PYTHON_ALPHA_DIR / item["file"]).read_text(encoding="utf-8")
    raise KeyError(f"Unknown python alpha id: {alpha_id}")
