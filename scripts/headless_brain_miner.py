#!/usr/bin/env python3
"""CLI entrypoint for headless WorldQuant BRAIN miner (delegates to worldquant_brain.miner_service)."""
from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from worldquant_brain.miner_service import (  # noqa: E402, F401
    DEFAULT_DATASETS,
    AlphaVault,
    AuthDailyLimitError,
    BrainClient,
    LocalCrossSectionalScreener,
    TwoStageAlphaFunnel,
    _is_rate_or_auth_cooldown,
    _maybe_sync_consultant_capabilities,
    _parse_utc_iso,
    apply_consultant_quick_mode,
    authenticate_with_backoff,
    classify_verdict,
    compute_rate_limit_backoff_sec,
    fetch_available_datasets,
    fetch_dataset_fields,
    is_consultant_mode,
    is_price_volume_only,
    main,
    next_utc_midnight_plus_5m,
    run_headless_miner,
    simulate_multi_alpha,
    sync_vault_snapshot_to_drive,
    wait_in_auth_standby,
)

if __name__ == "__main__":
    main()
