import os

MARKET_INDEX_SYMBOL = "^TWII"

DEFAULT_WATCHLIST: list[str] = [
    "2330.TW",
    "2454.TW",
    "2317.TW",
    "2382.TW",
    "3231.TW",
    "2308.TW",
    "2603.TW",
    "2609.TW",
    "3008.TW",
    "3443.TW",
    "3661.TW",
    "2356.TW",
    "6669.TW",
    "2376.TW",
    "2002.TW",
]

PARAMS = {
    "short_ma": 5,
    "mid_ma": 20,
    "long_ma": 60,
    "volume_surge_multiplier": 1.5,
    "rsi_period": 14,
    "rsi_oversold": 30,
    "rsi_overbought": 70,
    "kd_period": 9,
    "bbands_period": 20,
    "bbands_std": 2.0,
    "atr_period": 14,
    "atr_stop_loss_multiplier": 2.0,
}

REPORT_SCHEDULE_TIME = "08:00"

def _resolve_default_reports_dir() -> str:
    env_dir = os.getenv("REPORTS_DIR", "").strip()
    if env_dir:
        return env_dir
    try:
        from data_persistence.state_paths import is_cloud_synced_path
        cloud_repo = is_cloud_synced_path(__file__)
    except ImportError:
        cloud_repo = False
    rt_dir = os.getenv("QUANT_LOCAL_RUNTIME_DIR", "").strip()
    if rt_dir or (os.name == "nt" and cloud_repo):
        return os.path.join(rt_dir or r"C:\quant_envs\runtime", "reports")
    return os.path.join(os.path.dirname(__file__), "reports")


REPORTS_DIR = _resolve_default_reports_dir()
os.makedirs(REPORTS_DIR, exist_ok=True)

WEBHOOK_SETTINGS = {
    "enable_push": False,
    "line_notify_token": os.getenv("LINE_NOTIFY_TOKEN", ""),
    "discord_webhook_url": os.getenv("DISCORD_WEBHOOK_URL", ""),
}
