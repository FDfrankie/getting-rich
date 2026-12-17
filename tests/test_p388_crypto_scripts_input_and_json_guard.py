from __future__ import annotations

import datetime
import json
import math
import sys
import types
from pathlib import Path

from scripts import fetch_historical_crypto, retrain_crypto_lgbm


def test_p388_retrain_sanitize_json_handles_bytes_datetime_and_nan(tmp_path: Path) -> None:
    payload = {
        "path": tmp_path / "model.bin",
        "raw": b"ok\xff",
        "ts": datetime.datetime(2026, 12, 17, 10, 0, tzinfo=datetime.timezone.utc),
        "nan_val": float("nan"),
        "inf_val": float("inf"),
        "err": RuntimeError("boom"),
    }
    cleaned = retrain_crypto_lgbm._sanitize_json(payload)
    encoded = json.dumps(cleaned, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["path"] == str(tmp_path / "model.bin")
    assert decoded["raw"].startswith("ok")
    assert decoded["ts"].startswith("2026-12-17T10:00:00")
    assert decoded["nan_val"] is None
    assert decoded["inf_val"] is None
    assert decoded["err"] == "boom"
    assert retrain_crypto_lgbm.main(["--max-age-days", "0"]) == 2


def test_p388_fetch_historical_crypto_validates_params_and_skips_empty(tmp_path: Path, monkeypatch) -> None:
    try:
        fetch_historical_crypto.fetch_paginated_ohlcv("BTC/USDT", timeframe="2m", days=7)
        raise AssertionError("expected ValueError for unsupported timeframe")
    except ValueError:
        pass

    try:
        fetch_historical_crypto.fetch_paginated_ohlcv("BTC/USDT", timeframe="1m", days=True)
        raise AssertionError("expected ValueError for bool days")
    except ValueError:
        pass

    assert fetch_historical_crypto.main(["--timeframe", "invalid_tf", "--days", "1"]) == 2
    assert fetch_historical_crypto.main(["--timeframe", "1m", "--days", "0"]) == 2

    fake_ccxt = types.SimpleNamespace(
        binance=lambda cfg: types.SimpleNamespace(fetch_ohlcv=lambda *a, **kw: [])
    )
    monkeypatch.setitem(sys.modules, "ccxt", fake_ccxt)
    monkeypatch.setattr(fetch_historical_crypto, "CACHE_DIR", tmp_path)
    rc = fetch_historical_crypto.main(["--symbols", "BTC/USDT", "--timeframe", "1m", "--days", "1"])
    assert rc == 0
    assert list(tmp_path.glob("*.csv")) == []
