import hashlib
import html
import json
import logging
import os
from pathlib import Path
import queue
import sys
import threading
import time

_logger = logging.getLogger(__name__)

for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception as _silent_exc:
            _logger.debug("web_ui/server.py:L14 suppressed exception: %s", _silent_exc)

try:
    from data_persistence.env_loader import load_quant_dotenv
    load_quant_dotenv(Path(__file__).resolve().parent.parent, override=False)
except Exception as _silent_exc:
    _logger.debug("web_ui/server.py:L20 suppressed exception: %s", _silent_exc)
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import numpy as np
try:
    from zoneinfo import ZoneInfo
    _TAIPEI_TZ = ZoneInfo("Asia/Taipei")
except Exception:
    _TAIPEI_TZ = timezone(timedelta(hours=8))

def _now_taipei() -> datetime:
    return datetime.now(_TAIPEI_TZ)
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from crypto_trading.bitunix_client import BitunixClient
from crypto_trading.exchange_normalizer import normalize_binance_balance, normalize_remote_positions
from crypto_trading.paper_broker import MarketDataService, PaperBroker
from crypto_trading.reconciliation_service import ReconciliationService
from crypto_trading.runtime_context import ConnectionState, RuntimeTradingContext
from crypto_trading.settings import TradingMode, get_settings
from crypto_trading.trading_snapshot import (
    AccountSnapshot, ConnectionSnapshot, MarketSnapshot, ReconciliationSnapshot, RiskSnapshot, TradingSnapshot,
)
from web_ui.trading_snapshot_api import get_trading_snapshot_response
from worldquant_brain.connectivity_service import BrainConnectivityService
from crypto_trading.config import (
    DEFAULT_SETTLEMENT_CURRENCY,
    DEFAULT_SYMBOL,
    INITIAL_BALANCE_USDT,
)
from crypto_trading.data_loader import CryptoDataLoader
from crypto_trading.testnet_client import BinanceTestnetClient

from taiwan_stock.market_analyzer import MarketAnalyzer
from taiwan_stock.ml_ranker import TaiwanStockMLRanker
from taiwan_stock.report_generator import ReportGenerator
from taiwan_stock.stock_screener import StockScreener

try:
    from crypto_trading.bot_runner import CryptoTradingBot
except ImportError:
    CryptoTradingBot = None

from crypto_trading.strategies.momentum_breakout import MomentumBreakoutStrategy
from crypto_trading.strategies.conditional_prob_strategy import ConditionalProbTechStrategy
from crypto_trading.strategies.brain_alpha_strategy import BrainAlphaCryptoStrategy
from crypto_trading.strategies.perp_carry_basis_strategy import PerpCarryBasisStrategy

try:
    from crypto_trading.strategies.ml_strategy import MLAlphaStrategy
except ImportError:
    MLAlphaStrategy = None
try:
    from crypto_trading.strategies.rl_strategy import RLAlphaStrategy
except ImportError:
    RLAlphaStrategy = None

from taiwan_stock.universe_registry import DEFAULT_POPULAR_WATCHLIST, MARKET_INDICES, POPULAR_WATCHLIST_IS_FULL_UNIVERSE, TaiwanUniverseRegistry, build_yuanta_style_quote_panel
from quant_core.settings import get_bool_env, get_env, get_int_env, is_auto_submit_enabled
from web_ui.auth import auth_manager
from web_ui.control_routes import ControlRoutesMixin
from web_ui.sse_hub import SSEHub
from web_ui.telemetry_reader import TelemetryReaderMixin
from worldquant_brain.sqlite_resilience import ensure_schema_from_ddl
from observability.telemetry import build_seven_domain_observability
from worldquant_brain.candidate_utility import evaluate_candidate
from worldquant_brain.alpha_miner import ContinuousAlphaMiner
from worldquant_brain.alpha_vault import AlphaVault
from worldquant_brain.brain_client import BrainClient
from worldquant_brain.brain_job_queue import BrainJobQueue
from worldquant_brain.alpha_experiment_store import AlphaExperimentStore
from worldquant_brain.brain_scheduler import BrainDailyScheduler
from worldquant_brain.simulation_budget import Candidate as BudgetCandidate, ThreeMinuteSimulationBudget
from worldquant_brain.manual_priority_queue import ManualPriorityQueue
from worldquant_brain.score_tracker import ScoreTracker, parse_score_payload
from worldquant_brain.research_memory import AlphaResearchFactoryService
from worldquant_brain.score_attribution import estimate_days_to_10k, score_refresh_at_for_taipei_date
from observability.audit_log import AuditLog
from data_persistence.state_paths import is_cloud_synced_path, resolve_sqlite_path

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
_ENV_DATA_DIR = os.getenv("DATA_DIR", "").strip()
DATA_DIR = _ENV_DATA_DIR or os.path.join(BASE_DIR, "data_persistence")
os.makedirs(DATA_DIR, exist_ok=True)
if _ENV_DATA_DIR and not is_cloud_synced_path(_ENV_DATA_DIR):
    STATE_DB_PATH = os.getenv("STATE_DB_PATH", "").strip() or os.path.join(DATA_DIR, "system_state.db")
else:
    STATE_DB_PATH = resolve_sqlite_path(
        "STATE_DB_PATH",
        "system_state.db",
        os.path.join(DATA_DIR, "system_state.db"),
    )

class QuantAppContext(TelemetryReaderMixin):
    def __init__(self):
        self._state_lock = threading.RLock()
        self.sse_hub = SSEHub()
        self._shutting_down = False
        self.market_analyzer = MarketAnalyzer()
        self.stock_screener = StockScreener()
        self.report_gen = ReportGenerator()
        self.ml_ranker = TaiwanStockMLRanker(model_type="lightgbm")
        self.tw_universe = TaiwanUniverseRegistry()

        self.alpha_vault = AlphaVault()
        self.alpha_vault.seed_initial_verified_alphas()
        self.alpha_experiments = AlphaExperimentStore(self.alpha_vault.db_path)
        self.sim_budget = ThreeMinuteSimulationBudget(minimum_interval_seconds=float(os.getenv('BRAIN_MINING_COOLDOWN_SEC', '0') or '0'), max_pending=int(os.getenv('BRAIN_QUEUE_TARGET_DEPTH', '10') or '10'), allow_multiple_per_family=True)
        self.brain_scheduler = BrainDailyScheduler(self.alpha_vault.db_path, int(os.getenv("BRAIN_DAILY_FLUSH_HOUR", "22")))
        self.manual_brain_queue = ManualPriorityQueue(self.alpha_vault.db_path)
        self.brain_score_tracker = ScoreTracker(self.alpha_vault.db_path)
        self.research_factory = AlphaResearchFactoryService(self.alpha_vault.db_path)
        try:
            from worldquant_brain.trial_registry_dsr import TrialRegistry
            self.trial_registry = TrialRegistry(self.alpha_vault.db_path)
        except Exception:
            self.trial_registry = None
        try:
            from worldquant_brain.objective_aware_scheduler import ObjectiveLaneBudget
            self.objective_lane_budget = ObjectiveLaneBudget()
            self.objective_lane_budget.validate()
        except Exception:
            self.objective_lane_budget = None
        try:
            from worldquant_brain.evidence_repository import EvidenceRepository
            self.evidence_repo = EvidenceRepository(self.alpha_vault.db_path)
            self.evidence_repo.migrate()
            _m007 = Path(__file__).resolve().parent.parent / "migrations" / "007_objective_aware_optimization.sql"
            if _m007.exists():
                with self.evidence_repo.connection() as _c007:
                    _c007.executescript(_m007.read_text(encoding="utf-8"))
        except Exception:
            self.evidence_repo = None
        self.audit_log = AuditLog(self.alpha_vault.db_path)
        self.brain_client = BrainClient()
        self.brain_job_queue = BrainJobQueue(self.brain_client, on_complete_callback=self._on_brain_job_completed, on_fail_callback=self._on_brain_job_failed, db_path=self.alpha_vault.db_path)
        self.alpha_miner = ContinuousAlphaMiner(symbol=DEFAULT_SYMBOL)
        self._refined_expr_keys: set[str] = set()

        self.testnet_client = BinanceTestnetClient(settlement=DEFAULT_SETTLEMENT_CURRENCY)
        self.reconciliation_service = ReconciliationService()
        self.bitunix_client = BitunixClient()
        if CryptoTradingBot is not None:
            try:
                from crypto_trading.multi_symbol_runner import MultiSymbolBotManager, attach_bot_safety_context
                self.bot_manager = MultiSymbolBotManager(
                    exchange_adapter=self.testnet_client,
                    reconciliation_service=self.reconciliation_service,
                )
                self.active_bot = attach_bot_safety_context(self.bot_manager.primary_bot, self.reconciliation_service)
            except ImportError:
                self.bot_manager = None
                self.active_bot = CryptoTradingBot(symbol=DEFAULT_SYMBOL, exchange_adapter=self.testnet_client)
                self.active_bot.reconciliation_service = self.reconciliation_service
        else:
            class _DummySync:
                def get_recent_orders(self, limit: int = 20):
                    return []

            class _DummyBot:
                def __init__(self, symbol):
                    self.symbol = symbol
                    self.position = 0.0
                    self.position_side = "FLAT"
                    self.balance_usdt = INITIAL_BALANCE_USDT
                    self.entry_price = 0.0
                    self.exchange_adapter = None
                    self.sync = _DummySync()

                def step(self):
                    pass

                def get_equity(self, price):
                    return self.balance_usdt

                def execute_paper_order(self, *args, **kwargs):
                    pass

            self.active_bot = _DummyBot(symbol=DEFAULT_SYMBOL)
        self.bot_running = True
        self.bot_thread = None
        self.miner_thread = None
        self.bot_strategy_name = "momentum"
        self.execution_mode = "BINANCE_TESTNET"

        self.heartbeats = {
            "trading_bot": time.time(),
            "alpha_miner": time.time(),
            "taiwan_scheduler": time.time(),
            "gdrive_sync": time.time(),
        }

        self.last_taiwan_report = ""
        self.last_taiwan_html = ""
        self.last_taiwan_market = {}
        self.last_taiwan_screener_detailed = {}
        self.last_taiwan_calc_time = 0.0
        self.bot_logs = []

        self._init_persistence()
        self._load_persisted_state()

        self._run_reconciliation_sync()
        self._start_background_worker()

    def _is_external_crypto_headless_active(self) -> bool:
        if os.getenv("PYTEST_CURRENT_TEST"):
            return False
        if os.getenv("WEBUI_EMBEDDED_BOT", "false").strip().lower() in ("1", "true", "yes"):
            return False

        def _pid_alive(pid_val: Any) -> bool:
            try:
                pid_i = int(pid_val)
            except (TypeError, ValueError):
                return False
            if pid_i <= 0 or pid_i == os.getpid():
                return False
            if os.name == "nt":
                try:
                    import ctypes
                    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid_i)
                    if not handle:
                        return False
                    try:
                        code = ctypes.c_ulong(0)
                        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
                        return bool(ok and code.value == 259)
                    finally:
                        ctypes.windll.kernel32.CloseHandle(handle)
                except Exception:
                    return False
            try:
                os.kill(pid_i, 0)
                return True
            except OSError:
                return False

        if os.getenv("CRYPTO_DISABLE_WEB_UI_BOT", "true").strip().lower() in ("1", "true", "yes", "on"):
            return True

        _st_env = os.getenv("QUANT_LOCAL_STATE_DIR", "").strip()
        _lock_cands = [os.path.join(DATA_DIR, "crypto_bot_heartbeat.lock")]
        _hb_cands = [os.path.join(DATA_DIR, "crypto_bot_heartbeat.json")]
        if _st_env:
            _lock_cands.insert(0, os.path.join(_st_env, "crypto_bot_heartbeat.lock"))
            _hb_cands.insert(0, os.path.join(_st_env, "crypto_bot_heartbeat.json"))
        elif os.name == "nt":
            _lock_cands.insert(0, r"C:\quant_envs\state\crypto_bot_heartbeat.lock")
            _hb_cands.insert(0, r"C:\quant_envs\state\crypto_bot_heartbeat.json")

        for lock_path in _lock_cands:
            if os.path.exists(lock_path):
                try:
                    with open(lock_path, "r", encoding="utf-8") as lfh:
                        if _pid_alive(lfh.read().strip()):
                            return True
                except OSError as _exc_l285:
                    _logger.debug("Suppressed %s at server.py:285: %s", type(_exc_l285).__name__, _exc_l285)

        for hb_path in _hb_cands:
            if not os.path.exists(hb_path):
                continue
            try:
                with open(hb_path, "r", encoding="utf-8") as fh:
                    payload = json.load(fh)
                if _pid_alive(payload.get("pid")):
                    return True
                raw_ts = payload.get("updated_at_utc")
                if raw_ts:
                    dt = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    if (datetime.now(timezone.utc) - dt).total_seconds() <= 600.0:
                        return True
            except Exception as _silent_exc:
                _logger.debug("crypto_bot_heartbeat parse failed: %s", _silent_exc)
            try:
                if (time.time() - os.path.getmtime(hb_path)) <= 600.0:
                    return True
            except OSError as _exc_l308:
                _logger.debug("Suppressed %s at server.py:308: %s", type(_exc_l308).__name__, _exc_l308)
        return False

    def _sync_from_external_crypto_heartbeat(self) -> float | None:
        import math as _hb_math
        _hb_guard = "P658_WEBUI_HEARTBEAT_FINITE_GUARD"
        _ = _hb_guard
        hb_path = os.path.join(DATA_DIR, "crypto_bot_heartbeat.json")

        def _finite_nonneg(val: Any) -> float | None:
            try:
                f = float(val)
            except (TypeError, ValueError):
                return None
            if not _hb_math.isfinite(f) or f < 0.0:
                return None
            return f

        try:
            with open(hb_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if not isinstance(payload, dict):
                return None
            eq = _finite_nonneg(payload.get("total_equity_usdt"))
            eq_valid = eq is not None and eq > 0.0
            syms = payload.get("symbols") if isinstance(payload.get("symbols"), list) else []
            by_sym = {
                str((row or {}).get("symbol") or "").upper(): row
                for row in syms
                if isinstance(row, dict) and row.get("symbol")
            }

            def _apply_row(bot_obj: Any, row: dict[str, Any]) -> None:
                pos_raw = row.get("position")
                try:
                    pos_f = float(pos_raw if pos_raw is not None else 0.0)
                except (TypeError, ValueError):
                    pos_f = float("nan")
                if _hb_math.isfinite(pos_f):
                    bot_obj.position = abs(pos_f)
                side_val = str(row.get("position_side") or "FLAT").strip().upper()
                if side_val in ("LONG", "SHORT", "FLAT"):
                    bot_obj.position_side = side_val
                ep_f = _finite_nonneg(row.get("entry_price") if row.get("entry_price") is not None else 0.0)
                if ep_f is not None:
                    bot_obj.entry_price = ep_f

            with self._state_lock:
                if eq_valid:
                    self.active_bot.balance_usdt = eq
                cur_sym = str(getattr(self.active_bot, "symbol", "") or "").upper()
                if cur_sym in by_sym:
                    _apply_row(self.active_bot, by_sym[cur_sym])
                mgr = getattr(self, "bot_manager", None)
                if mgr is not None and hasattr(mgr, "bots") and isinstance(mgr.bots, dict):
                    for b_key, b_obj in mgr.bots.items():
                        if eq_valid:
                            b_obj.balance_usdt = eq
                        b_sym = str(getattr(b_obj, "symbol", b_key) or "").upper()
                        if b_sym in by_sym:
                            _apply_row(b_obj, by_sym[b_sym])
            return eq if eq_valid else None
        except Exception as _silent_exc:
            _logger.debug("sync external heartbeat failed: %s", _silent_exc)
            return None

    def switch_bot_strategy(self, strat_name: str):
        with self._state_lock:
            self.bot_strategy_name = strat_name
            exec_mode = self.execution_mode
            cur_bot = self.active_bot
        adapter = (
            self.testnet_client
            if exec_mode == "BINANCE_TESTNET"
            else (self.bitunix_client if exec_mode == "BITUNIX_LIVE" else None)
        )
        lgbm_path = os.path.join(DATA_DIR, "models", "crypto_lgbm_weights.joblib")
        ppo_path = os.path.join(DATA_DIR, "models", "crypto_ppo_agent.pt")

        if strat_name in ("vol_target_tsmom", "vol_target_tsmom_4h"):
            from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
            strat = VolTargetTSMOMStrategy(timeframe="4h")
        elif strat_name in ("vol_squeeze_funding", "vol_squeeze_funding_4h"):
            from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
            strat = VolSqueezeFundingStrategy(timeframe="4h")
        elif strat_name == "native_ensemble":
            from crypto_trading.strategies.native_ensemble_strategy import NativeCryptoEnsembleStrategy
            strat = NativeCryptoEnsembleStrategy()
        elif strat_name == "cond_prob_rl":
            from crypto_trading.strategies.conditional_prob_rl_strategy import ConditionalProbRLStrategy
            strat = ConditionalProbRLStrategy()
        elif strat_name == "brain_alpha":
            strat = BrainAlphaCryptoStrategy(vault_db_path=self.alpha_vault.db_path)
        elif strat_name == "perp_carry":
            strat = PerpCarryBasisStrategy()
        elif strat_name == "cond_prob":
            strat = ConditionalProbTechStrategy()
        elif strat_name == "ml" and MLAlphaStrategy is not None:
            strat = MLAlphaStrategy(model_path=lgbm_path if os.path.exists(lgbm_path) else None)
        elif strat_name == "rl" and RLAlphaStrategy is not None:
            strat = RLAlphaStrategy(agent_weights_path=ppo_path if os.path.exists(ppo_path) else None)
        else:
            strat = MomentumBreakoutStrategy()
        if CryptoTradingBot is not None:
            with self._state_lock:
                prev_bal = float(getattr(cur_bot, "balance_usdt", INITIAL_BALANCE_USDT) or INITIAL_BALANCE_USDT)
                prev_pos = float(getattr(cur_bot, "position", 0.0) or 0.0)
                new_bot = CryptoTradingBot(symbol=cur_bot.symbol, strategy=strat, exchange_adapter=adapter)
                new_bot.reconciliation_service = self.reconciliation_service
                new_bot.balance_usdt = prev_bal
                new_bot.position = prev_pos
                rm = getattr(new_bot, "risk_manager", None)
                if rm is not None and prev_bal > 0:
                    if hasattr(rm, "reanchor_capital"):
                        rm.reanchor_capital(prev_bal)
                    else:
                        rm.initial_capital = prev_bal
                        rm.peak_capital = prev_bal
                        rm.current_capital = prev_bal
                        rm.is_halted = False
                self.active_bot = new_bot
                self._risk_capital_anchored = False
        self.add_log(f"已切換操盤策略至: 【{strat_name.upper()} 策略】(自動掛載優化權重)")

    def _record_brain_experiment_started(self, job) -> None:
        try:
            self.alpha_experiments.start_experiment(
                job.job_id, job.expression, source=getattr(job, "source", "AUTO_MINING"),
                priority=int(getattr(job, "priority", 20)), settings=getattr(job, "settings", {}),
            )
            self.audit_log.write(
                component="brain_queue", action="experiment_queued", outcome="OK",
                entity_type="brain_job", entity_id=job.job_id,
                details={"source": getattr(job, "source", "AUTO_MINING"), "priority": getattr(job, "priority", 20)},
            )
        except Exception as _silent_exc:
            _logger.debug("web_ui/server.py:L522 suppressed exception: %s", _silent_exc)

    def _release_sim_budget(self, job) -> None:
        try:
            import hashlib as _hl
            expr = str(getattr(job, "expression", "") or "").strip()
            cid = getattr(job, "_budget_cid", None) or _hl.sha256(expr.encode("utf-8")).hexdigest()[:16]
            dom = str(getattr(job, "domain", "") or "FUNDAMENTAL_CF_EV")
            if hasattr(self, "sim_budget") and self.sim_budget is not None:
                self.sim_budget.release(cid, dom)
                if expr:
                    self.sim_budget.release(expr[:40], dom)
        except Exception as _silent_exc:
            _logger.debug("web_ui/server.py:L535 suppressed exception: %s", _silent_exc)

    def _on_brain_job_failed(self, job):
        """當 WorldQuant BRAIN 模擬失敗時，記錄至經驗庫並從 Vault 清單移除不佔版面"""
        self._release_sim_budget(job)
        if getattr(self, "trial_registry", None) is not None:
            try:
                import hashlib as _hl
                _eh = _hl.sha256((getattr(job, "expression", "") or "").strip().encode("utf-8")).hexdigest()
                self.trial_registry.record_trial(
                    expression_hash=_eh,
                    settings_hash=str(getattr(job, "simulation_key", _eh)),
                    blueprint_id=str(getattr(job, "domain", "DEFAULT")),
                    metrics={"status": "FAILED"},
                    accepted=False,
                )
            except Exception as _silent_exc:
                _logger.debug("web_ui/server.py:L552 suppressed exception: %s", _silent_exc)
        try:
            self.alpha_experiments.complete_experiment(
                job.job_id,
                {
                    "status": "FAILED",
                    "failure_code": "BRAIN_SIMULATION_FAILED",
                    "safe_error": getattr(job, "safe_error", None),
                    "simulation_id": getattr(job, "alpha_id", None),
                },
            )
        except Exception as _silent_exc:
            _logger.debug("web_ui/server.py:L564 suppressed exception: %s", _silent_exc)
        try:
            vid = getattr(job, "vault_id", None)
            if vid is not None:
                self.alpha_vault.delete_alpha(int(vid))
                self.add_log(f"🗑️ [BRAIN 模擬失敗移除] 已移除無效因子 ID={vid} ({job.safe_error})")
        except Exception as _silent_exc:
            _logger.debug("web_ui/server.py:L571 suppressed exception: %s", _silent_exc)

    def _enqueue_near_miss_refinements(
        self,
        job,
        *,
        sharpe: float,
        fitness: float,
        turnover: float,
        margin: float | None,
        failed_checks: list[str] | None = None,
    ) -> int:
        try:
            expr = str(getattr(job, "expression", "") or "").strip()
            if not expr or expr in self._refined_expr_keys:
                return 0
            max_depth = int(os.getenv("BRAIN_QUEUE_MAX_DEPTH", "16"))
            if self.brain_job_queue.queue_depth() >= max_depth + 6:
                return 0
            variants = self.alpha_miner.generate_near_miss_refinements(
                expr,
                getattr(job, "settings", None),
                sharpe=sharpe,
                fitness=fitness,
                turnover=turnover,
                margin=margin,
                failed_checks=failed_checks,
                max_variants=3,
            )
            self._refined_expr_keys.add(expr)
            enqueued = 0
            for v in variants:
                self._refined_expr_keys.add(v["expression"])
                _, is_new = self.brain_job_queue.create_job(
                    v["expression"],
                    settings=v["settings"],
                    priority=35,
                    source="NEAR_MISS_REFINEMENT",
                )
                if is_new:
                    enqueued += 1
                    self.add_log(f"🔧 [Near-Miss 微調送測] {v['name']} ({v['reason']})")
            return enqueued
        except Exception:
            return 0

    def _on_brain_job_completed(self, job):
        self._release_sim_budget(job)
        """
        WorldQuant BRAIN 模擬完成後：
        1. 通過官方 IS-Check 與門檻者，若觸發自動/一鍵送出且 submit_alpha 成功 -> 從 Vault 清單刪除不佔版面。
        2. 若模擬成功但未送出 (例如今日已滿 2 顆或排入候選池) -> 保留在 Vault 顯示真實 alpha_id 與指標。
        3. 若模擬未達門檻/IS-Check 失敗且原本來自 Vault -> 從 Vault 移除。
        """
        try:
            m = job.metrics or {}
            sharpe = m.get("sharpe")
            fitness = m.get("fitness")
            turnover = m.get("turnover") if m.get("turnover") is not None else 0.25
            margin = m.get("margin")
            checks_passed = m.get("checks_passed", True)
            failed_checks = m.get("failed_checks") or []

            alpha_id = job.alpha_id
            vid = getattr(job, "vault_id", None)
            if sharpe is None or fitness is None or not alpha_id:
                return

            if not checks_passed:
                self.add_log(f"⚠️ [BRAIN 未過 IS-Check] Alpha {alpha_id} 失敗項目 {failed_checks}，嘗試 Near-Miss 微調")
                self._enqueue_near_miss_refinements(job, sharpe=float(sharpe), fitness=float(fitness), turnover=float(turnover), margin=margin, failed_checks=failed_checks)
                if vid is not None:
                    self.alpha_vault.delete_alpha(int(vid))
                return

            if margin is not None:
                norm_margin = float(margin) / 10000.0 if float(margin) > 0.5 else float(margin)
                if norm_margin < 0.0010:
                    self.add_log(f"⚠️ [BRAIN 未達 Margin 門檻] Alpha {alpha_id} Margin={norm_margin:.5f} < 10 bps，嘗試 Near-Miss 微調")
                    self._enqueue_near_miss_refinements(job, sharpe=float(sharpe), fitness=float(fitness), turnover=float(turnover), margin=margin, failed_checks=failed_checks)
                    if vid is not None:
                        self.alpha_vault.delete_alpha(int(vid))
                    return

            if not self.alpha_vault.passes_qualification(float(sharpe), float(fitness), float(turnover)):
                self.add_log(f"⚠️ [BRAIN 指標未達標] Alpha {alpha_id} (Sharpe={sharpe}, Fitness={fitness})，嘗試 Near-Miss 微調")
                self._enqueue_near_miss_refinements(job, sharpe=float(sharpe), fitness=float(fitness), turnover=float(turnover), margin=margin, failed_checks=failed_checks)
                if vid is not None:
                    self.alpha_vault.delete_alpha(int(vid))
                return

            try:
                self.alpha_experiments.complete_experiment(
                    job.job_id,
                    {
                        "status": "BRAIN_COMPLETE",
                        "simulation_id": str(alpha_id),
                        "sharpe": float(sharpe),
                        "fitness": float(fitness),
                        "turnover": float(turnover),
                        "margin": margin,
                        "is_check_status": "PASS" if checks_passed else "FAIL",
                    },
                )
            except Exception as _silent_exc:
                _logger.debug("web_ui/server.py:L676 suppressed exception: %s", _silent_exc)
            if getattr(self, "evidence_repo", None) is not None:
                try:
                    import hashlib as _hl
                    from worldquant_brain.evidence_repository import ExperimentContext, OfficialMetrics, canonical_json
                    _dom = str(getattr(job, "domain", "DEFAULT"))
                    _expr_h = _hl.sha256((job.expression or "").strip().encode("utf-8")).hexdigest()
                    _set = dict(job.settings or {})
                    _set_h = _hl.sha256(canonical_json(_set).encode("utf-8")).hexdigest()
                    self.evidence_repo.create_experiment(ExperimentContext(
                        experiment_id=job.job_id,
                        candidate_id=job.simulation_key,
                        blueprint_id=_dom,
                        blueprint_hash=_hl.sha256(_dom.encode("utf-8")).hexdigest(),
                        hypothesis_family=_dom,
                        data_domain=_dom,
                        expression=job.expression,
                        expression_hash=_expr_h,
                        normalized_expression_hash=_expr_h,
                        structural_expression_hash=_expr_h,
                        settings=_set,
                        settings_hash=_set_h,
                        region=str(_set.get("region", "USA")),
                        universe=str(_set.get("universe", "TOP3000")),
                        delay=int(_set.get("delay", 1) or 1),
                        experiment_type=str(getattr(job, "source", "AUTO_MINING")),
                        alpha_id=str(alpha_id),
                    ))
                    self.evidence_repo.record_metrics(job.job_id, OfficialMetrics(
                        metrics_source="WORLDQUANT_BRAIN",
                        official_simulation_id=str(alpha_id),
                        sharpe=float(sharpe) if sharpe is not None else None,
                        fitness=float(fitness) if fitness is not None else None,
                        returns=None,
                        turnover=float(turnover) if turnover is not None else None,
                        margin=float(margin) if margin is not None else None,
                        submit_ready=bool(checks_passed),
                    ))
                except Exception as _silent_exc:
                    _logger.debug("web_ui/server.py:L715 suppressed exception: %s", _silent_exc)
            self.alpha_miner.total_accepted += 1
            if getattr(self, "trial_registry", None) is not None:
                try:
                    import hashlib as _hl
                    _eh = _hl.sha256((job.expression or "").strip().encode("utf-8")).hexdigest()
                    self.trial_registry.record_trial(
                        expression_hash=_eh,
                        settings_hash=str(getattr(job, "simulation_key", _eh)),
                        blueprint_id=str(getattr(job, "domain", "DEFAULT")),
                        metrics={
                            "status": "BRAIN_COMPLETE",
                            "sharpe": float(sharpe),
                            "fitness": float(fitness),
                            "turnover": float(turnover),
                            "margin": margin,
                        },
                        accepted=True,
                    )
                except Exception as _silent_exc:
                    _logger.debug("web_ui/server.py:L735 suppressed exception: %s", _silent_exc)
            should_try_submit = bool(getattr(job, "auto_submit", False)) and not bool(getattr(job, "simulation_only", True))

            submitted_ok = False
            if should_try_submit:
                sub_res = self.brain_client.submit_alpha(str(alpha_id), enforce_checks=True)
                job.submit_result = sub_res
                if sub_res.get("success"):
                    submitted_ok = True
                    job.submitted_to_brain = True
                    self.add_log(f"🏆 [BRAIN 驗證並送出成功] Alpha {alpha_id} 已正式送出至官網並移出清單！")
                    if vid is not None:
                        self.alpha_vault.delete_alpha(int(vid))
                    return
                else:
                    _err_u = str(sub_res.get("error") or "").upper()
                    _corr_rej = bool(sub_res.get("corr_rejected")) or ("CORR" in _err_u)
                    if _corr_rej:
                        self.add_log(f"⚠️ [BRAIN 自相關過高已刪除] Alpha {alpha_id} 因 Corr 太高被官網拒絕，已從清單移除")
                        if vid is not None:
                            self.alpha_vault.delete_alpha(int(vid))
                        return
                    self.add_log(f"ℹ️ [BRAIN 模擬成功但未送出] Alpha {alpha_id}: {sub_res.get('status')} ({sub_res.get('error')})")

            if not submitted_ok:
                corr_info = self.brain_client.fetch_self_correlation(str(alpha_id))
                self_corr_val = corr_info.get("self_correlation")
                corr_passed = corr_info.get("passed") is not False
                if self_corr_val is not None:
                    try:
                        from worldquant_brain.correlation_evidence import (
                            AlphaCorrelationEvidence,
                            CorrelationEvidenceRepository,
                            CorrelationSource,
                            CorrelationType,
                        )
                        CorrelationEvidenceRepository(self.alpha_vault.db_path).save_evidence(
                            AlphaCorrelationEvidence(
                                candidate_alpha_id=str(alpha_id),
                                compared_alpha_id="OWN_POOL",
                                correlation_type=CorrelationType.SELF,
                                correlation_source=CorrelationSource.BRAIN_SELF_CORRELATION,
                                correlation_value=max(-1.0, min(1.0, float(self_corr_val))),
                                candidate_delay=int((job.settings or {}).get("delay", 1) or 1),
                                compared_delay=None,
                                pnl_period_start=None,
                                pnl_period_end=None,
                                observations=None,
                                official=True,
                                checked_at=datetime.now(timezone.utc).isoformat(),
                            ),
                            raw_response=corr_info,
                        )
                    except Exception as _silent_exc:
                        _logger.debug("web_ui/server.py:L791 suppressed exception: %s", _silent_exc)
                try:
                    self.alpha_miner.record_domain_feedback(
                        getattr(job, "domain", "FUNDAMENTAL_CF_EV"),
                        sharpe=float(sharpe),
                        passed=bool(checks_passed and corr_passed),
                        self_corr=self_corr_val,
                        branch=getattr(job, "mcts_branch", None),
                        fitness=float(fitness),
                        margin=float(margin) if margin is not None else None,
                    )
                except Exception as _silent_exc:
                    _logger.debug("web_ui/server.py:L803 suppressed exception: %s", _silent_exc)
                if not corr_passed:
                    self.add_log(f"⚠️ [BRAIN 自相關超標] Alpha {alpha_id} (Self-Corr={self_corr_val}) 未過相關性門檻，自動啟動去相關 Near-Miss 微調並從清單移除")
                    self._enqueue_near_miss_refinements(
                        job,
                        sharpe=float(sharpe),
                        fitness=float(fitness),
                        turnover=float(turnover),
                        margin=margin,
                        failed_checks=["SELF_CORRELATION_FAIL"],
                    )
                    if vid is not None:
                        self.alpha_vault.delete_alpha(int(vid))
                    return

                if not checks_passed:
                    self.add_log(f"⚠️ [BRAIN 未過官方 IS-Checks 移除] Alpha {alpha_id} 未通過 IS-Checks ({failed_checks})，已觸發 Near-Miss 微調並從清單移除")
                    self._enqueue_near_miss_refinements(
                        job,
                        sharpe=float(sharpe),
                        fitness=float(fitness),
                        turnover=float(turnover),
                        margin=margin,
                        failed_checks=list(failed_checks) or ["LOW_SHARPE"],
                    )
                    if vid is not None:
                        self.alpha_vault.delete_alpha(int(vid))
                    return

                if vid is not None:
                    self.alpha_vault.delete_alpha(int(vid))
                self.alpha_vault.save_alpha(
                    name=f"BRAIN_{alpha_id}",
                    expression=job.expression,
                    sharpe=float(sharpe),
                    fitness=float(fitness),
                    turnover=float(turnover),
                    margin=float(margin) if margin is not None else None,
                    category="BRAIN_COMPLETE",
                    notes=f"alpha_id={alpha_id} (模擬完成)",
                    status_override="BRAIN_COMPLETE",
                    brain_alpha_id=str(alpha_id),
                    is_check_status="PASS",
                    self_correlation=float(self_corr_val) if self_corr_val is not None else None,
                )
                if is_auto_submit_enabled():
                    self.brain_client.stage_candidate_for_daily_selection(
                        str(alpha_id), job.expression, float(sharpe), float(fitness), float(turnover), float(margin or 0.0),
                        self_correlation=self_corr_val,
                    )
                    _flush_hr = int(os.getenv("BRAIN_DAILY_FLUSH_HOUR", "22") or "22")
                    _max_daily = int(os.getenv("BRAIN_MAX_DAILY_SUBMISSIONS", "2") or "2")
                    _tp_now = _now_taipei()
                    self.add_log(f"📅 [BRAIN 已排入每日擇優送出池] Alpha {alpha_id} (將於每日 {_flush_hr:02d}:00 台北時間擇優送出)")
                    if _tp_now.hour >= _flush_hr and self.brain_client.get_daily_submission_count() < _max_daily:
                        _flushed = self.brain_client.flush_daily_candidates(max_daily_submissions=_max_daily)
                        self._handle_daily_flush_results(_flushed, label="BRAIN 補齊每日配額送出")
                if checks_passed and corr_passed and float(sharpe) >= 1.45 and float(fitness) >= 1.10:
                    try:
                        from worldquant_brain.alpha_research_engines import warm_start_structural_mutate
                        max_depth = int(os.getenv("BRAIN_QUEUE_MAX_DEPTH", "16"))
                        if self.brain_job_queue.queue_depth() < max_depth + 4:
                            offspring_expr = warm_start_structural_mutate(job.expression)
                            if offspring_expr and not self.alpha_miner.has_tried_expression(offspring_expr):
                                self.alpha_miner.mark_expression_tried(offspring_expr)
                                dom_tag = getattr(job, "domain", "FUNDAMENTAL_CF_EV")
                                child_settings = self.alpha_miner.generate_candidate_settings(domain=dom_tag)
                                child_job, is_child_new = self.brain_job_queue.create_job(
                                    offspring_expr,
                                    settings=child_settings,
                                    priority=32,
                                    source="ELITE_OFFSPRING",
                                )
                                if is_child_new:
                                    child_job.domain = dom_tag
                                    self.add_log(f"🧬 [Elite Offspring 繁衍] {alpha_id} (Sharpe={sharpe}) -> Job {child_job.job_id}")
                    except Exception as _silent_exc:
                        _logger.debug("web_ui/server.py:L880 suppressed exception: %s", _silent_exc)
                self.add_log(f"💾 [BRAIN 模擬成功保留] Alpha {alpha_id} (Sharpe={sharpe}, Fitness={fitness}) 已留存於清單")
        except Exception as exc:
            self.add_log(f"⚠️ [BRAIN 模擬完成處理例外] {exc}")

    def _handle_daily_flush_results(self, flushed: list[dict[str, Any]] | None, *, label: str) -> int:
        """Process daily flush responses: remove submitted or correlation-rejected alphas from AlphaVault."""
        sub_cnt = 0
        for sr in (flushed or []):
            aid = str(sr.get("alpha_id") or "")
            is_rejected = bool(sr.get("corr_rejected")) or sr.get("status") in ("SUBMISSION_CHECK_FAILED", "SUBMIT_REJECTED")
            if sr.get("success") or is_rejected:
                for a in self.alpha_vault.list_alphas():
                    if a.get("brain_alpha_id") == aid or a.get("name") == f"BRAIN_{aid}":
                        self.alpha_vault.delete_alpha(int(a["id"]))
            if sr.get("success"):
                sub_cnt += 1
                self.add_log(f"🏆 [{label}] Alpha {aid} 已正式送出並移出待送清單！")
            elif is_rejected:
                self.add_log(f"⚠️ [BRAIN 提交檢核拒絕移除] Alpha {aid} ({sr.get('status')}: {sr.get('error')}) 已移出清單")
        return sub_cnt

    def _background_alpha_miner_loop(self):
        """24/7 背景持續自動挖掘 Alpha 因子 Worker (全程遠端 BRAIN 模擬 + 每日 22:00 擇優結算送出)"""
        print("🧬 [Alpha Miner Worker] 24/7 遠端 BRAIN 因子挖掘引擎已啟動！")
        while True:
            try:
                self.heartbeats["alpha_miner"] = time.time()
                if get_bool_env("BRAIN_DISABLE_WEB_UI_MINER", default=False):
                    time.sleep(5.0)
                    continue
                if os.getenv("BRAIN_SIMULATION_ENABLED", "").lower() == "true" and not self.brain_client.offline_mode:
                    target_depth = int(os.getenv('BRAIN_QUEUE_TARGET_DEPTH', '10') or '10')
                    cooldown_sec = float(os.getenv('BRAIN_MINING_COOLDOWN_SEC', '0') or '0')
                    last_mine_ts = getattr(self, "_last_brain_mine_ts", 0.0)
                    _fill_iters = 0
                    if self.brain_job_queue.queue_depth() > 0 and not self.brain_job_queue.worker_alive():
                        self.brain_job_queue._start_worker()
                    if self.brain_job_queue.queue_depth() == 0 and getattr(self.sim_budget, "_pending_ids", None):
                        self.sim_budget._pending_ids.clear()
                        self.sim_budget._active_families.clear()
                    from worldquant_brain.alpha_research_engines import estimate_local_structural_correlation
                    existing_completed_exprs = [
                        str(a.get("expression") or "")
                        for a in self.alpha_vault.list_alphas()
                        if a.get("expression") and str(a.get("status") or "").upper() in ("BRAIN_COMPLETE", "SUBMITTED", "IS_CHECK_PASSED")
                    ]
                    while self.brain_job_queue.queue_depth() < target_depth and (time.time() - last_mine_ts) >= cooldown_sec and _fill_iters < target_depth:
                        _fill_iters += 1
                        cand = self.alpha_miner.think_and_select_best_candidate(batch_size=12)
                        dom = str(cand.get("domain") or "FUNDAMENTAL_CF_EV")
                        local_corr, shares_raw = estimate_local_structural_correlation(cand["expression"], existing_completed_exprs)
                        _cid = hashlib.sha256(str(cand["expression"]).strip().encode("utf-8")).hexdigest()[:16]
                        budget_dec = self.sim_budget.admit(
                            BudgetCandidate(
                                candidate_id=_cid,
                                expression=cand["expression"],
                                blueprint_family=dom,
                                data_domain=dom,
                                expected_quality=min(1.0, float(cand.get("local_quality_score", 70.0)) / 100.0),
                                local_corr=local_corr,
                                shares_raw_fields=shares_raw,
                            )
                        )
                        if budget_dec.admitted:
                            sim_settings = self.alpha_miner.generate_candidate_settings(domain=dom)
                            job, is_new = self.brain_job_queue.create_job(
                                cand["expression"], settings=sim_settings, priority=20, source="AUTO_MINING", simulation_only=True
                            )
                            if is_new:
                                job._budget_cid = _cid
                                job.domain = dom
                                job.mcts_branch = cand.get("mcts_branch")
                                self._last_brain_mine_ts = time.time()
                                self._record_brain_experiment_started(job)
                                self.alpha_miner.total_mined += 1
                                self.add_log(f"🧠 [BRAIN 慢工精選送測] {cand['name']} (域={dom}, 本地評分={cand.get('local_quality_score')}, 預估Corr={local_corr}) -> Job {job.job_id}")
                            else:
                                self.sim_budget.release(_cid, dom)
                        else:
                            _now_m = time.time()
                            if _now_m - getattr(self, "_last_budget_skip_log_ts", 0.0) > 60.0:
                                self._last_budget_skip_log_ts = _now_m
                                self.add_log(f"ℹ️ [BRAIN 挖礦節流] 候選未進佇列: {budget_dec.reason} (queue={self.brain_job_queue.queue_depth()})")
                            break
                    if is_auto_submit_enabled():
                        taipei_now = _now_taipei()
                        max_daily = int(os.getenv("BRAIN_MAX_DAILY_SUBMISSIONS", "2") or "2")
                        claim = self.brain_scheduler.claim_due_run(worker_id=f"web-{os.getpid()}", now=taipei_now)
                        if claim.acquired:
                            flushed = self.brain_client.flush_daily_candidates(max_daily_submissions=max_daily)
                            sub_cnt = self._handle_daily_flush_results(flushed, label="BRAIN 每日最高分擇優送出")
                            self.brain_scheduler.finish(
                                claim.run_id, status="COMPLETED", considered=len(flushed or []), submitted=sub_cnt, now=taipei_now
                            )
                        elif claim.reason == "ALREADY_COMPLETED" and self.brain_client.get_daily_submission_count() < max_daily:
                            flushed = self.brain_client.flush_daily_candidates(max_daily_submissions=max_daily)
                            self._handle_daily_flush_results(flushed, label="BRAIN 當日配額補齊送出")
            except Exception as exc:
                self.add_log(f"⚠️ [Alpha Miner 迴圈例外] {exc}")
            time.sleep(1.5)

    def _background_worker_loop(self):
        """24/7 背景獨立常駐執行緒，不依賴 HTTP 請求或前端瀏覽器"""
        print("⚡ [Background Worker] 常駐執行緒啟動！無論瀏覽器是否關閉，AI 操盤引擎均在背景運作。")
        self.add_log("常駐 Background Worker 已連線至雲端主機，24/7 自動監控盤勢。")
        last_reconcile_time = 0
        while True:
            try:
                with self._state_lock:
                    self.heartbeats["trading_bot"] = time.time()
                    self.heartbeats["taiwan_scheduler"] = time.time()
                    tw_checked = getattr(self, "_tw_full_universe_checked", False)
                    if not tw_checked:
                        self._tw_full_universe_checked = True
                if not tw_checked:
                    try:
                        reg = getattr(self, "tw_universe", None)
                        if reg is not None and hasattr(reg, "current_equities") and hasattr(reg, "sync_from_official_apis"):
                            if len(reg.current_equities(limit=2500)) < 1000:
                                threading.Thread(target=reg.sync_from_official_apis, daemon=True).start()
                    except Exception as _silent_exc:
                        _logger.debug("web_ui/server.py:L1007 suppressed exception: %s", _silent_exc)
                with self._state_lock:
                    self.heartbeats["gdrive_sync"] = time.time()
                    is_running = self.bot_running
                    exec_mode = self.execution_mode
                    bot = self.active_bot

                if self._is_external_crypto_headless_active():
                    self._sync_from_external_crypto_heartbeat()
                elif is_running:
                    if exec_mode == "BINANCE_TESTNET":
                        bot.exchange_adapter = self.testnet_client
                    elif exec_mode == "BITUNIX_LIVE":
                        bot.exchange_adapter = self.bitunix_client
                    else:
                        bot.exchange_adapter = None

                    bot.step()
                    mgr = getattr(self, "bot_manager", None)
                    if mgr is not None:
                        for _msym, _mbot in mgr.bots.items():
                            if _msym != self.active_bot.symbol:
                                _mbot.exchange_adapter = self.active_bot.exchange_adapter
                                try:
                                    _mbot.step()
                                except Exception as _silent_exc:
                                    _logger.debug("web_ui/server.py:L1021 suppressed exception: %s", _silent_exc)

                    if self.execution_mode == "BITUNIX_LIVE":
                        ticker = self.bitunix_client.fetch_ticker(self.active_bot.symbol)
                    else:
                        ticker = self.testnet_client.fetch_ticker(self.active_bot.symbol)
                    curr_price = ticker.get("last")
                    equity = (
                        self.active_bot.get_equity(curr_price)
                        if (curr_price is not None and hasattr(self.active_bot, "get_equity"))
                        else float(self.active_bot.balance_usdt)
                    )

                    now_ts = time.time()
                    if now_ts - last_reconcile_time > 20:
                        last_reconcile_time = now_ts
                        if self.execution_mode == "BINANCE_TESTNET":
                            self._run_reconciliation_sync()
                            signed_local = (
                                -abs(self.active_bot.position)
                                if getattr(self.active_bot, "position_side", "FLAT") == "SHORT"
                                else abs(self.active_bot.position)
                            )
                            rec = self.testnet_client.reconcile_with_exchange(
                                signed_local, self.active_bot.symbol
                            )
                            if not rec["in_sync"]:
                                self.add_log(f"🔄 交易所持倉同調: {rec['message']}")
                                rpos = float(rec["remote_position"] or 0.0)
                                self.active_bot.position = abs(rpos)
                                self.active_bot.position_side = "LONG" if rpos > 0 else ("SHORT" if rpos < 0 else "FLAT")
                                if self.active_bot.position_side == "FLAT":
                                    self.active_bot.entry_price = 0.0
                                    self.active_bot.active_stop_loss = None
                                    self.active_bot.active_take_profit = None
                                    self.active_bot.partial_tp_taken = False
                                    self.active_bot.pyramided = False
                                    self.active_bot.pyramid_managed_stop = False
                        elif self.execution_mode == "BITUNIX_LIVE":
                            signed_local = (
                                -abs(self.active_bot.position)
                                if getattr(self.active_bot, "position_side", "FLAT") == "SHORT"
                                else abs(self.active_bot.position)
                            )
                            rec = self.bitunix_client.reconcile_with_exchange(
                                signed_local, self.active_bot.symbol
                            )
                            if not rec["in_sync"]:
                                self.add_log(f"🔄 Bitunix 持倉同調: {rec['message']}")
                                rpos = float(rec["remote_position"] or 0.0)
                                self.active_bot.position = abs(rpos)
                                self.active_bot.position_side = "LONG" if rpos > 0 else ("SHORT" if rpos < 0 else "FLAT")
                                if self.active_bot.position_side == "FLAT":
                                    self.active_bot.entry_price = 0.0
                                    self.active_bot.active_stop_loss = None
                                    self.active_bot.active_take_profit = None
                                    self.active_bot.partial_tp_taken = False
                                    self.active_bot.pyramided = False
                                    self.active_bot.pyramid_managed_stop = False
                            self._run_reconciliation_sync()
                        else:
                            self._run_reconciliation_sync()

                    if int(time.time()) % 30 < 5:
                        px_str = f"{float(curr_price):.1f}" if curr_price is not None else "N/A"
                        self.add_log(
                            f"常駐巡航心跳: 標的 {self.active_bot.symbol} @ {px_str} | 淨值: {equity:.2f} | 模式: {self.execution_mode}"
                        )
            except Exception as e:
                self.add_log(f"背景掃描異常 (已自動重試): {e!s}")
            time.sleep(5)

    def _run_reconciliation_sync(self):
        """執行即時交易所對帳並更新 ReconciliationService 狀態（支援多幣種與幣對格式正規化）"""
        try:
            if self._is_external_crypto_headless_active():
                self._sync_from_external_crypto_heartbeat()
                return
            from crypto_trading.reconciliation_service import _normalize_recon_symbol
            mgr = getattr(self, "bot_manager", None)
            all_bots = list(mgr.bots.values()) if mgr is not None and getattr(mgr, "bots", None) else []
            if self.active_bot not in all_bots:
                all_bots.insert(0, self.active_bot)

            if self.execution_mode == "BINANCE_TESTNET" and not getattr(self.testnet_client, "mock_mode", True) and getattr(self.testnet_client, "is_connected", False):
                bal = self.testnet_client.fetch_balance()
                rem_pos = self.testnet_client.fetch_positions() or []
                oo_fn = getattr(self.testnet_client, "fetch_open_orders", None)
                rem_orders = (oo_fn(self.active_bot.symbol) or []) if callable(oo_fn) else []
                rem_eq = float(bal.get("total_equity") or 0.0) if bal.get("total_equity") is not None else float(self.active_bot.balance_usdt)

                remote_map: dict[str, float] = {}
                remote_entry_map: dict[str, float] = {}
                for rp in rem_pos:
                    nsym = _normalize_recon_symbol(str(rp.get("symbol", "")))
                    amt = float(rp.get("contracts", 0.0))
                    side = str(rp.get("side", "LONG")).upper()
                    if nsym and abs(amt) > 0:
                        remote_map[nsym] = amt if side == "LONG" else -amt
                        ep = float(rp.get("entry_price", 0.0) or 0.0)
                        if ep > 0:
                            remote_entry_map[nsym] = ep

                loc_pos: dict[str, float] = {}
                for b in all_bots:
                    b.balance_usdt = rem_eq
                    rm = getattr(b, "risk_manager", None)
                    if rm is not None and rem_eq > 0 and not getattr(b, "_risk_capital_anchored", False):
                        rm.initial_capital = rem_eq
                        rm.peak_capital = rem_eq
                        rm.current_capital = rem_eq
                        if not bool(getattr(rm, "kill_switch_triggered", False)):
                            rm.is_halted = False
                        b._risk_capital_anchored = True
                    bsym = _normalize_recon_symbol(getattr(b, "symbol", "BTC/USDT"))
                    target_pos = remote_map.get(bsym, 0.0)
                    b.position = abs(target_pos)
                    b.position_side = "LONG" if target_pos > 0 else ("SHORT" if target_pos < 0 else "FLAT")
                    if b.position_side == "FLAT":
                        b.entry_price = 0.0
                        b.active_stop_loss = None
                        b.active_take_profit = None
                        b.partial_tp_taken = False
                        b.pyramided = False
                        b.pyramid_managed_stop = False
                    elif bsym in remote_entry_map:
                        b.entry_price = remote_entry_map[bsym]
                    if abs(target_pos) > 0:
                        loc_pos[bsym] = target_pos

                for rsym, ramt in remote_map.items():
                    if rsym not in loc_pos and abs(ramt) > 1e-4:
                        loc_pos[rsym] = ramt

                self.reconciliation_service.reconcile(
                    local_positions=loc_pos,
                    remote_positions=rem_pos,
                    local_orders=[],
                    remote_orders=rem_orders,
                    local_balance=rem_eq,
                    remote_balance=rem_eq,
                )
            elif self.execution_mode == "BITUNIX_LIVE" and getattr(self.bitunix_client, "is_live", False):
                bal = self.bitunix_client.fetch_balance() or {}
                rem_pos = self.bitunix_client.fetch_positions() or []
                oo_fn = getattr(self.bitunix_client, "fetch_open_orders", None)
                rem_orders = (oo_fn(self.active_bot.symbol) or []) if callable(oo_fn) else []
                rem_eq = float(bal.get("total_equity") or 0.0) if bal.get("total_equity") is not None else float(self.active_bot.balance_usdt)
                remote_map: dict[str, float] = {}
                remote_entry_map: dict[str, float] = {}
                for rp in rem_pos:
                    nsym = _normalize_recon_symbol(str(rp.get("symbol", "")))
                    amt = abs(float(rp.get("qty") or rp.get("contracts") or rp.get("positionAmt") or 0.0))
                    side = str(rp.get("side", "LONG")).upper()
                    if nsym and amt > 0:
                        remote_map[nsym] = amt if side == "LONG" else -amt
                        ep = float(rp.get("entry_price") or rp.get("entryPrice") or 0.0)
                        if ep > 0:
                            remote_entry_map[nsym] = ep
                loc_pos: dict[str, float] = {}
                for b in all_bots:
                    b.balance_usdt = rem_eq
                    rm = getattr(b, "risk_manager", None)
                    if rm is not None and rem_eq > 0 and not getattr(b, "_risk_capital_anchored", False):
                        rm.initial_capital = rem_eq
                        rm.peak_capital = rem_eq
                        rm.current_capital = rem_eq
                        if not bool(getattr(rm, "kill_switch_triggered", False)):
                            rm.is_halted = False
                        b._risk_capital_anchored = True
                    bsym = _normalize_recon_symbol(getattr(b, "symbol", "BTC/USDT"))
                    target_pos = remote_map.get(bsym, 0.0)
                    b.position = abs(target_pos)
                    b.position_side = "LONG" if target_pos > 0 else ("SHORT" if target_pos < 0 else "FLAT")
                    if b.position_side == "FLAT":
                        b.entry_price = 0.0
                        b.active_stop_loss = None
                        b.active_take_profit = None
                        b.partial_tp_taken = False
                        b.pyramided = False
                        b.pyramid_managed_stop = False
                    elif bsym in remote_entry_map:
                        b.entry_price = remote_entry_map[bsym]
                    if abs(target_pos) > 0:
                        loc_pos[bsym] = target_pos
                self.reconciliation_service.reconcile(
                    local_positions=loc_pos,
                    remote_positions=rem_pos,
                    local_orders=[],
                    remote_orders=rem_orders,
                    local_balance=rem_eq,
                    remote_balance=rem_eq,
                )
            else:
                eq = float(getattr(self.active_bot, "balance_usdt", 0.0) or 0.0)
                loc_pos = {}
                rem_pos = []
                for b in all_bots:
                    raw_pos = abs(float(getattr(b, "position", 0.0) or 0.0))
                    pside = str(getattr(b, "position_side", "FLAT") or "FLAT").upper()
                    signed_pos = -raw_pos if pside == "SHORT" else (raw_pos if pside == "LONG" else 0.0)
                    sym = _normalize_recon_symbol(getattr(b, "symbol", "BTC/USDT"))
                    if abs(signed_pos) > 0:
                        loc_pos[sym] = signed_pos
                        rem_pos.append({"symbol": sym, "contracts": abs(signed_pos), "side": "LONG" if signed_pos > 0 else "SHORT"})
                self.reconciliation_service.reconcile(
                    local_positions=loc_pos,
                    remote_positions=rem_pos,
                    local_orders=[],
                    remote_orders=[],
                    local_balance=eq,
                    remote_balance=eq,
                )
        except Exception as exc:
            self.add_log(f"⚠️ [對帳同步例外] {exc}")

    def _start_background_worker(self):
        if self.bot_thread is None or not self.bot_thread.is_alive():
            self.bot_thread = threading.Thread(target=self._background_worker_loop, daemon=True)
            self.bot_thread.start()
        if self.miner_thread is None or not self.miner_thread.is_alive():
            self.miner_thread = threading.Thread(target=self._background_alpha_miner_loop, daemon=True)
            self.miner_thread.start()

    def start_bot(self):
        with self._state_lock:
            self.bot_running = True
            strat = self.bot_strategy_name
        self.add_log(f"自動操盤機器人已設定為【積極運轉】(策略: {strat.upper()})")

    def add_log(self, msg: str):
        super().add_log(msg)
        try:
            hub = getattr(self, "sse_hub", None)
            if hub is not None:
                with self._state_lock:
                    latest = self.bot_logs[-1] if self.bot_logs else None
                if latest:
                    hub.publish("log", {"message": latest})
        except Exception as _silent_exc:
            _logger.debug("web_ui/server.py:add_log SSE publish failed: %s", _silent_exc)

    def stop_bot(self):
        with self._state_lock:
            self.bot_running = False
        self.add_log("自動操盤機器人已切換為【待命暫停】。")

APP_STATE = QuantAppContext()


def _build_handbook_html(base_dir: str) -> bytes:
    """Render a CSP-compliant HTML summary from canonical quant docs without failing on missing files."""
    doc_specs = [
        ("AI Quant Hot Index", os.path.join(base_dir, "docs", "AI_QUANT_HOT_INDEX.md")),
        ("BRAIN Alpha Submission Rules", os.path.join(base_dir, "docs", "BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md")),
    ]
    sections: list[str] = []
    for title, doc_path in doc_specs:
        try:
            if os.path.isfile(doc_path):
                with open(doc_path, "r", encoding="utf-8") as fh:
                    content = fh.read()
            else:
                content = f"Canonical document not found at {os.path.relpath(doc_path, base_dir)}."
        except Exception as exc:
            _logger.debug("Handbook doc read failed for %s: %s", doc_path, exc)
            content = f"Unable to load {title}."
        sections.append(
            f'<section class="glass-card">'
            f'<h2>{html.escape(title)}</h2>'
            f'<pre class="scroll-box mono pre-report">{html.escape(content)}</pre>'
            f'</section>'
        )
    page = (
        '<!DOCTYPE html>\n'
        '<html lang="zh-TW" class="dark">\n'
        '<head>\n'
        '  <meta charset="UTF-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        '  <title>Antigravity Quant Handbook</title>\n'
        '  <link rel="stylesheet" href="/css/app.css">\n'
        '</head>\n'
        '<body>\n'
        '  <div class="app-shell">\n'
        '    <header class="topbar"><div class="container topbar-inner">'
        '<div class="brand-wrap"><div class="brand-icon">AQ</div>'
        '<div><h1 class="brand-title">Antigravity Quant Handbook</h1>'
        '<p class="brand-sub">Canonical Strategy, BRAIN Consultant &amp; Risk Rules</p></div></div>'
        '<div class="status-row"><a href="/" class="btn btn-primary btn-sm">返回操盤台</a></div>'
        '</div></header>\n'
        f'    <main class="container main-wrap">{"".join(sections)}</main>\n'
        '  </div>\n'
        '</body>\n'
        '</html>\n'
    )
    return page.encode("utf-8")


class AppAPIHandler(ControlRoutesMixin, SimpleHTTPRequestHandler):
    timeout = 15.0
    CSP_POLICY = "default-src 'self'; script-src 'self'; style-src 'self'; frame-ancestors 'none'"
    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".json": "application/json; charset=utf-8",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=STATIC_DIR, **kwargs)

    def address_string(self):
        return str(self.client_address[0]) if self.client_address else "127.0.0.1"

    def end_headers(self):
        self.send_header("Content-Security-Policy", self.CSP_POLICY)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def setup(self):
        if getattr(self, "request", None) is not None and hasattr(self.request, "settimeout"):
            try:
                self.request.settimeout(15.0)
            except Exception as exc:
                _logger.debug("Request socket settimeout skipped: %s", exc)
        super().setup()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            self.path = "/index.html"
            return super().do_GET()

        if path == "/api/auth/me":
            sid = self._extract_session_id()
            sess = auth_manager.get_session(sid) if sid else None
            if not sess:
                return self._send_json_response(
                    {
                        "ok": False,
                        "authenticated": False,
                        "error": {"code": "UNAUTHENTICATED", "message": "No active session", "retryable": False},
                    },
                    status=401,
                )
            return self._send_json_response(
                {
                    "ok": True,
                    "authenticated": True,
                    "username": sess.get("username"),
                    "role": sess.get("role"),
                    "csrf_token": sess.get("csrf_token"),
                }
            )

        if path == "/api/events/stream":
            sid = self._extract_session_id()
            _sse_sess = auth_manager.get_session(sid) if sid else None
            if not _sse_sess:
                return self._send_error_json("UNAUTHORIZED", "Session required for SSE stream", status=401)
            conn = getattr(self, "connection", None) or getattr(self, "request", None)
            if conn is not None and hasattr(conn, "settimeout"):
                try:
                    conn.settimeout(None)
                except Exception as exc:
                    _logger.debug("SSE settimeout(None) skipped: %s", exc)

            qs = parse_qs(parsed.query)
            raw_lei = (
                (self.headers.get("Last-Event-ID") if getattr(self, "headers", None) else None)
                or qs.get("last_event_id", ["0"])[0]
                or "0"
            ).strip()
            try:
                last_event_id = max(0, int(raw_lei))
            except ValueError:
                last_event_id = 0

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.close_connection = True

            q = APP_STATE.sse_hub.subscribe(last_event_id=last_event_id)
            keepalive_sec = float(getattr(self, "_sse_keepalive_interval", 15.0))
            try:
                while not getattr(APP_STATE, "_shutting_down", False) and not getattr(self, "_sse_stop", False):
                    try:
                        msg = q.get(timeout=keepalive_sec)
                    except queue.Empty:
                        frame = APP_STATE.sse_hub.keepalive_frame().encode("utf-8")
                        self.wfile.write(frame)
                        self.wfile.flush()
                        continue
                    if msg is None:
                        break
                    self.wfile.write(msg.encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as _sse_exc:
                _logger.debug("SSE client disconnected: %s", _sse_exc)
            finally:
                APP_STATE.sse_hub.unsubscribe(q)
            return

        if path == "/handbook":
            body = _build_handbook_html(BASE_DIR)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/api/brain/iqc/candidates":
            from worldquant_brain.iqc_scoring import (
                IQC_POLICY_VERSION,
                build_iqc_input_from_trusted_record,
                evaluate_iqc_candidate,
            )
            vault_rows = APP_STATE.alpha_vault.list_alphas()
            reports = []
            for row in vault_rows:
                inp = build_iqc_input_from_trusted_record(dict(row))
                rep = evaluate_iqc_candidate(inp)
                reports.append(rep.to_dict())
            reports.sort(key=lambda x: (x.get("hard_gates_passed", False), x.get("candidate_score", 0.0)), reverse=True)
            return self._send_json_response({
                "ok": True,
                "policy_version": IQC_POLICY_VERSION,
                "count": len(reports),
                "candidates": reports,
            })

        if path == "/api/brain/iqc/daily-plan":
            from worldquant_brain.iqc_scoring import (
                IQC_POLICY_VERSION,
                build_iqc_input_from_trusted_record,
                evaluate_iqc_candidate,
                plan_daily_submissions,
            )
            vault_rows = APP_STATE.alpha_vault.list_alphas()
            reports = [evaluate_iqc_candidate(build_iqc_input_from_trusted_record(dict(row))) for row in vault_rows]
            selected = plan_daily_submissions(reports, max_daily=3, max_per_family=1)
            return self._send_json_response({
                "ok": True,
                "policy_version": IQC_POLICY_VERSION,
                "max_daily": 3,
                "max_per_family": 1,
                "selected": [r.to_dict() for r in selected],
            })

        if path.startswith("/api/brain/iqc/candidates/"):
            aid = path[len("/api/brain/iqc/candidates/"):].strip("/")
            if not aid:
                return self._send_error_json("MISSING_ALPHA_ID", "Alpha ID 未指定", status=400)
            target = None
            for row in APP_STATE.alpha_vault.list_alphas():
                if str(row.get("id")) == aid or str(row.get("brain_alpha_id")) == aid or str(row.get("name")) == f"BRAIN_{aid}":
                    target = dict(row)
                    break
            if target is None:
                return self._send_error_json("ALPHA_NOT_FOUND", f"找不到 Alpha: {aid}", status=404)
            from worldquant_brain.iqc_scoring import (
                build_iqc_input_from_trusted_record,
                evaluate_iqc_candidate,
            )
            rep = evaluate_iqc_candidate(build_iqc_input_from_trusted_record(target))
            return self._send_json_response({"ok": True, **rep.to_dict()})

        if path.startswith("/api/brain/alphas/") and (path.endswith("/correlations") or path.endswith("/top-correlated")):
            is_top = path.endswith("/top-correlated")
            suffix = "/top-correlated" if is_top else "/correlations"
            aid = path[len("/api/brain/alphas/"):-len(suffix)].strip("/")
            if not aid:
                return self._send_error_json("MISSING_ALPHA_ID", "Alpha ID 未指定", status=400)
            from worldquant_brain.correlation_evidence import CorrelationEvidenceRepository, CorrelationType
            repo = CorrelationEvidenceRepository(APP_STATE.alpha_vault.db_path)
            rows = repo.list_for_candidate(
                aid,
                correlation_type=CorrelationType.SELF if is_top else None,
                limit=5 if is_top else 20,
            )
            return self._send_json_response({
                "ok": True,
                "alpha_id": aid,
                "count": len(rows),
                "items": rows,
            })

        if path.startswith("/api/brain/alphas/") and path.endswith("/delay-pair"):
            aid = path[len("/api/brain/alphas/"):-len("/delay-pair")].strip("/")
            if not aid:
                return self._send_error_json("MISSING_ALPHA_ID", "Alpha ID 未指定", status=400)
            from worldquant_brain.correlation_evidence import CorrelationEvidenceRepository, CorrelationType
            repo = CorrelationEvidenceRepository(APP_STATE.alpha_vault.db_path)
            rows = repo.list_for_candidate(aid, correlation_type=CorrelationType.D0_D1, limit=5)
            return self._send_json_response({
                "ok": True,
                "alpha_id": aid,
                "items": rows,
            })

        if path.startswith("/api/brain/alphas/") and path.endswith("/neutralization-ablation"):
            aid = path[len("/api/brain/alphas/"):-len("/neutralization-ablation")].strip("/")
            if not aid:
                return self._send_error_json("MISSING_ALPHA_ID", "Alpha ID 未指定", status=400)
            target = None
            for row in APP_STATE.alpha_vault.list_alphas():
                if str(row.get("id")) == aid or str(row.get("brain_alpha_id")) == aid or str(row.get("name")) == f"BRAIN_{aid}":
                    target = dict(row)
                    break
            if target is None:
                return self._send_error_json("ALPHA_NOT_FOUND", f"找不到 Alpha: {aid}", status=404)
            from worldquant_brain.neutralization import (
                NeutralizationConfiguration,
                NeutralizationLayer,
                NeutralizationMode,
                has_effective_final_neutralization,
            )
            expr = str(target.get("expression") or "")
            sim_mode_str = str(target.get("neutralization") or "SUBINDUSTRY").upper()
            try:
                sim_mode = NeutralizationMode(sim_mode_str)
            except ValueError:
                sim_mode = NeutralizationMode.SUBINDUSTRY
            gn_count = expr.lower().count("group_neutralize(")
            outermost = expr.strip().lower().startswith("group_neutralize(")
            layer = (
                NeutralizationLayer.BOTH if gn_count > 0 and sim_mode != NeutralizationMode.NONE
                else NeutralizationLayer.EXPRESSION if gn_count > 0
                else NeutralizationLayer.SIMULATION_SETTING
            )
            cfg = NeutralizationConfiguration(
                simulation_mode=sim_mode,
                expression_group_neutralize_count=gn_count,
                outermost_group_neutralize=outermost,
                decay=int(target.get("decay") or 0),
                truncation=float(target.get("truncation") or 0.0),
                layer=layer,
            )
            return self._send_json_response({
                "ok": True,
                "alpha_id": aid,
                "simulation_mode": sim_mode.value,
                "layer": layer.value,
                "effective_final_neutralization": has_effective_final_neutralization(cfg),
                "double_neutralization": gn_count > 0 and sim_mode != NeutralizationMode.NONE,
            })

        if path.startswith("/api/brain/alphas/") and path.endswith("/pnl-diagnosis"):
            aid = path[len("/api/brain/alphas/"):-len("/pnl-diagnosis")].strip("/")
            if not aid:
                return self._send_error_json("MISSING_ALPHA_ID", "Alpha ID 未指定", status=400)
            target = None
            for row in APP_STATE.alpha_vault.list_alphas():
                if str(row.get("id")) == aid or str(row.get("brain_alpha_id")) == aid or str(row.get("name")) == f"BRAIN_{aid}":
                    target = dict(row)
                    break
            if target is None:
                return self._send_error_json("ALPHA_NOT_FOUND", f"找不到 Alpha: {aid}", status=404)
            from worldquant_brain.pnl_jump_scoring import (
                build_pnl_jump_input_from_trusted_record,
                evaluate_pnl_jump,
            )
            rep = evaluate_pnl_jump(build_pnl_jump_input_from_trusted_record(target))
            return self._send_json_response({"ok": True, **rep.to_dict()})

        if path.startswith("/api/brain/alphas/") and path.endswith("/improvement-checklist"):
            aid = path[len("/api/brain/alphas/"):-len("/improvement-checklist")].strip("/")
            if not aid:
                return self._send_error_json("MISSING_ALPHA_ID", "Alpha ID 未指定", status=400)
            target = None
            for row in APP_STATE.alpha_vault.list_alphas():
                if str(row.get("id")) == aid or str(row.get("brain_alpha_id")) == aid or str(row.get("name")) == f"BRAIN_{aid}":
                    target = dict(row)
                    break
            if target is None:
                return self._send_error_json("ALPHA_NOT_FOUND", f"找不到 Alpha: {aid}", status=404)
            from worldquant_brain.pnl_jump_scoring import (
                build_pnl_jump_input_from_trusted_record,
                evaluate_pnl_jump,
            )
            rep = evaluate_pnl_jump(build_pnl_jump_input_from_trusted_record(target))
            return self._send_json_response({
                "ok": True,
                "alpha_id": aid,
                "checklist_doc": "docs/ALPHA_IMPROVEMENT_CHECKLIST.md",
                "hard_blockers": list(rep.hard_blockers),
                "turnover_band": rep.turnover_band.value,
                "diagnoses": [d.value for d in rep.diagnoses],
                "actions": [a.to_dict() if hasattr(a, "to_dict") else {"action": a.action, "priority": a.priority.value, "required_validation": list(a.required_validation)} for a in rep.actions],
                "warnings": list(rep.warnings),
            })

        if path.startswith("/api/brain/alphas/") and path.endswith("/improvement-plan"):
            aid = path[len("/api/brain/alphas/"):-len("/improvement-plan")].strip("/")
            if not aid:
                return self._send_error_json("MISSING_ALPHA_ID", "Alpha ID 未指定", status=400)
            target = None
            for row in APP_STATE.alpha_vault.list_alphas():
                if str(row.get("id")) == aid or str(row.get("brain_alpha_id")) == aid or str(row.get("name")) == f"BRAIN_{aid}":
                    target = dict(row)
                    break
            if target is None:
                return self._send_error_json("ALPHA_NOT_FOUND", f"找不到 Alpha: {aid}", status=404)
            from worldquant_brain.improvement_priority import evaluate_improvement_priority
            target.setdefault("metrics_source", "WORLDQUANT_BRAIN" if target.get("brain_alpha_id") else "UNKNOWN")
            target.setdefault("official_simulation_id", target.get("brain_simulation_id") or target.get("brain_alpha_id"))
            plan = evaluate_improvement_priority(target)
            return self._send_json_response({"ok": True, **plan.to_dict()})

        if path.startswith("/api/brain/jobs/"):
            job_id = path[len("/api/brain/jobs/") :]
            if not job_id:
                return self._send_error_json("MISSING_JOB_ID", "Job ID 未指定", status=400)
            job = APP_STATE.brain_job_queue.get_job(job_id)
            if not job:
                return self._send_error_json("JOB_NOT_FOUND", f"找不到指定的工作: {job_id}", status=404)
            job_dict = job.to_dict()
            status_val = job_dict.get("status")
            http_status = 200
            if status_val == "AUTH_FAILED":
                http_status = 401
            elif status_val == "TIMEOUT":
                http_status = 504
            elif status_val == "FAILED":
                http_status = 502
            return self._send_json_response(
                {
                    "ok": True,
                    "job": job_dict,
                    **job_dict,
                },
                status=http_status,
            )

        if path == "/api/trading/instrument":
            sym = getattr(APP_STATE.active_bot, "symbol", "BTC/USDT")
            try:
                from crypto_trading.instruments import get_instrument_spec
                spec = get_instrument_spec(sym)
            except ImportError:
                from crypto_trading.instruments import BTC_USDT_BINANCE_TESTNET
                spec = BTC_USDT_BINANCE_TESTNET
            return self._send_json_response({
                "canonical_identity": spec.canonical_id,
                "ui_symbol": sym,
                "strategy_symbol": sym,
                "market_data_symbol": spec.venue_symbol,
                "execution_symbol": spec.venue_symbol,
                "position_symbol": spec.venue_symbol,
                "quote": spec.quote_asset,
                "settlement": spec.settlement_asset,
                "contract_size": str(spec.contract_size),
                "price_tick": str(spec.price_tick),
                "quantity_step": str(spec.quantity_step),
                "metadata_timestamp": datetime.now(timezone.utc).isoformat(),
            })

        if path == "/api/trading/snapshot":
            status_code, headers, body = get_trading_snapshot_response(APP_STATE.build_trading_snapshot)
            self.send_response(status_code)
            for hk, hv in headers.items():
                self.send_header(hk, hv)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/health/alpha-miner" or path == "/api/brain/status" or path == "/api/brain/connectivity":
            if not hasattr(APP_STATE, "brain_connectivity_service"):
                APP_STATE.brain_connectivity_service = BrainConnectivityService(APP_STATE.brain_client, APP_STATE.brain_job_queue, get_settings)
            local_alive = bool(APP_STATE.miner_thread and APP_STATE.miner_thread.is_alive())
            payload = APP_STATE.brain_connectivity_service.get_status(local_alpha_worker_alive=local_alive)
            payload["time_taipei"] = _now_taipei().strftime("%Y-%m-%d %H:%M:%S")
            payload["pending_telemetry"] = APP_STATE.read_brain_pending_telemetry(DATA_DIR)
            return self._send_json_response(payload)

        if path == "/api/status" or path == "/health" or path == "/api/health":
            now_ts = time.time()
            with APP_STATE._state_lock:
                bot_running = APP_STATE.bot_running
                bot_strategy = APP_STATE.bot_strategy_name
                exec_mode = APP_STATE.execution_mode
                hbs = dict(APP_STATE.heartbeats)
            total_mined = int(getattr(APP_STATE.alpha_miner, "total_mined", 0) or 0)
            total_accepted = int(getattr(APP_STATE.alpha_miner, "total_accepted", 0) or 0)
            if os.getenv("CRYPTO_DISABLE_WEB_UI_BOT", "true").strip().lower() in ("1", "true", "yes"):
                try:
                    hb_snap = APP_STATE.read_freshest_crypto_heartbeat() if hasattr(APP_STATE, "read_freshest_crypto_heartbeat") else {}
                    if not hb_snap:
                        _hb_cands = []
                        _lsd = os.getenv("QUANT_LOCAL_STATE_DIR", "").strip()
                        if _lsd:
                            _hb_cands.append(Path(_lsd) / "crypto_bot_heartbeat.json")
                        elif os.name == "nt":
                            _hb_cands.append(Path(r"C:\quant_envs\state\crypto_bot_heartbeat.json"))
                        _hb_cands.append(Path(DATA_DIR) / "crypto_bot_heartbeat.json")
                        _best_mt = -1.0
                        for _hp in _hb_cands:
                            if _hp.is_file():
                                _mt = _hp.stat().st_mtime
                                if _mt > _best_mt:
                                    _best_mt = _mt
                                    hb_snap = json.loads(_hp.read_text(encoding="utf-8", errors="ignore"))
                    _syms = hb_snap.get("symbols") if isinstance(hb_snap, dict) else None
                    if isinstance(_syms, list) and _syms:
                        _uniq_strats = sorted({str(s.get("strategy") or "").strip() for s in _syms if isinstance(s, dict) and s.get("strategy")})
                        if _uniq_strats:
                            bot_strategy = "+".join(_uniq_strats)
                except Exception as _hb_exc:
                    logging.getLogger(__name__).debug("health bot_strategy fallback failed: %s", _hb_exc)
            if os.getenv("BRAIN_DISABLE_WEB_UI_MINER", "false").strip().lower() in ("1", "true", "yes") or (total_mined == 0 and total_accepted == 0):
                try:
                    _ptel = APP_STATE.read_brain_pending_telemetry(DATA_DIR) if hasattr(APP_STATE, "read_brain_pending_telemetry") else {}
                    _ms = (_ptel.get("miner_stats") or {}) if isinstance(_ptel, dict) else {}
                    if _ms:
                        total_mined = max(total_mined, int(_ms.get("mined") or 0))
                        total_accepted = max(total_accepted, int(_ms.get("accepted") or 0))
                except Exception as _ms_exc:
                    logging.getLogger(__name__).debug("health miner_stats fallback failed: %s", _ms_exc)
            return self._send_json_response(
                {
                    "status": "online",
                    "time": _now_taipei().strftime("%Y-%m-%d %H:%M:%S"),
                    "bot_running": bot_running,
                    "bot_strategy": bot_strategy,
                    "execution_mode": exec_mode,
                    "srm_system": APP_STATE.get_srm_system_health() if hasattr(APP_STATE, "get_srm_system_health") else {},
                    "watchdog": {
                        "trading_bot": "OK" if (now_ts - hbs["trading_bot"] < 30) else "LAGGING",
                        "alpha_miner": "OK" if (now_ts - hbs["alpha_miner"] < 90) else "LAGGING",
                        "taiwan_scheduler": "OK"
                        if (now_ts - hbs["taiwan_scheduler"] < 60)
                        else "LAGGING",
                        "gdrive_sync": "OK" if (now_ts - hbs["gdrive_sync"] < 60) else "LAGGING",
                        "total_alphas_mined": total_mined,
                        "total_alphas_accepted": total_accepted,
                    },
                }
            )

        if path == "/api/observability":
            try:
                _now_m = time.monotonic()
                with APP_STATE._state_lock:
                    _obs_cache = getattr(APP_STATE, "_obs_ttl_cache", None)
                if isinstance(_obs_cache, tuple) and len(_obs_cache) == 2 and (_now_m - _obs_cache[0]) < 15.0:
                    obs = dict(_obs_cache[1])
                else:
                    obs = build_seven_domain_observability(
                        APP_STATE,
                        data_dir=DATA_DIR,
                        default_symbol=DEFAULT_SYMBOL,
                    )
                    if isinstance(obs, dict):
                        with APP_STATE._state_lock:
                            APP_STATE._obs_ttl_cache = (time.monotonic(), dict(obs))
                if isinstance(obs, dict) and hasattr(APP_STATE, "get_srm_system_health"):
                    obs["srm_system"] = APP_STATE.get_srm_system_health()
                return self._send_json_response({"success": True, "data": obs})
            except Exception:
                _logger.exception("GET /api/observability failed")
                return self._send_json_response({"success": False, "error": "INTERNAL_SERVER_ERROR"}, status=500)

        if path == "/api/taiwan/heatmap":
            try:
                qs = parse_qs(parsed.query)
                size_by = qs.get("size_by", ["turnover"])[0]
                color_by = qs.get("color_by", ["change_1d"])[0]
                all_items = APP_STATE.tw_universe.search(limit=500)
                official_cnt = len(APP_STATE.tw_universe.current_equities(limit=2500))
                priced_cnt = sum(1 for x in all_items if x.get("last_close") is not None)
                rendered_items = all_items[:160]
                snap_id = hashlib.sha256(f"{len(all_items)}:{priced_cnt}:{size_by}:{color_by}".encode("utf-8")).hexdigest()[:16]

                sectors: dict[str, list[dict[str, Any]]] = {}
                for it in rendered_items:
                    ind = str(it.get("industry") or "其他")
                    close_v = float(it.get("last_close") or 100.0)
                    vol_v = float(it.get("volume") or max(1000, (300 - int(it.get("popularity_rank", 200))) * 150))
                    chg_v = float(it.get("change_pct") if it.get("change_pct") is not None else 0.0)
                    turnover_v = round(close_v * vol_v, 2)
                    sectors.setdefault(ind, []).append({
                        "symbol": it["symbol"],
                        "code": it["code"],
                        "name": it["name"],
                        "last_close": it.get("last_close"),
                        "change_pct": chg_v,
                        "volume": int(vol_v),
                        "turnover": turnover_v,
                        "popularity_rank": it.get("popularity_rank", 999),
                        "snapshot_id": snap_id,
                    })

                sector_summaries = []
                for ind_name, s_items in sorted(sectors.items(), key=lambda kv: len(kv[1]), reverse=True)[:10]:
                    rets = np.array([float(x["change_pct"]) for x in s_items], dtype=float)
                    turns = np.array([max(1.0, float(x["turnover"])) for x in s_items], dtype=float)
                    vols = np.array([max(1.0, float(x["volume"])) for x in s_items], dtype=float)
                    adv = int(np.sum(rets > 0))
                    dec = int(np.sum(rets < 0))
                    sector_summaries.append({
                        "industry": ind_name,
                        "equal_weight_return": round(float(np.mean(rets)), 2),
                        "turnover_weighted_return": round(float(np.sum(rets * turns) / np.sum(turns)), 2),
                        "market_cap_weighted_return": round(float(np.sum(rets * vols) / np.sum(vols)), 2),
                        "median_return": round(float(np.median(rets)), 2),
                        "advance_count": adv,
                        "decline_count": dec,
                        "advance_decline_ratio": round(adv / max(dec, 1), 2),
                        "items": s_items[:8],
                    })

                u_mode = "OFFICIAL_FULL_UNIVERSE" if official_cnt >= 1700 else "POPULAR_WATCHLIST"
                return self._send_json_response({
                    "success": True,
                    "title": "Antigravity Taiwan Market Map",
                    "as_of": datetime.now(timezone.utc).date().isoformat(),
                    "snapshot_id": snap_id,
                    "universe_mode": u_mode,
                    "size_by": size_by,
                    "color_by": color_by,
                    "official_count": official_cnt,
                    "priced_count": priced_cnt,
                    "rendered_count": sum(len(s["items"]) for s in sector_summaries),
                    "missing_count": max(0, len(all_items) - priced_cnt),
                    "stale_count": 0,
                    "excluded_count": max(0, len(all_items) - len(rendered_items)),
                    "sectors": sector_summaries,
                })
            except Exception:
                _logger.exception("GET /api/taiwan/heatmap failed")
                return self._send_json_response({"success": False, "error": "INTERNAL_SERVER_ERROR"}, status=500)

        if path == "/api/taiwan/universe":
            qs = parse_qs(parsed.query)
            q = qs.get("q", [""])[0]
            ind = qs.get("industry", [""])[0]
            mkt = qs.get("market", [""])[0]
            try:
                lim = max(1, min(2500, int(qs.get("limit", ["300"])[0])))
            except Exception:
                lim = 300
            sync_info = None
            mode = qs.get("mode", [""])[0].strip().upper()
            if mode:
                lineage = APP_STATE.tw_universe.get_universe_with_lineage(mode=mode, limit=lim)
                items = lineage["items"]
                u_mode = lineage["universe_mode"]
                u_sha = lineage["universe_sha256"]
                is_full = lineage["is_full_universe"]
            else:
                items = APP_STATE.tw_universe.search(query=q, industry=ind, market=mkt, limit=lim)
                u_mode = "OFFICIAL_FULL_UNIVERSE" if len(APP_STATE.tw_universe.current_equities(limit=2500)) >= 1700 else "POPULAR_WATCHLIST"
                u_sha = APP_STATE.tw_universe.get_universe_with_lineage(mode=u_mode, limit=lim)["universe_sha256"]
                is_full = (u_mode == "OFFICIAL_FULL_UNIVERSE")
            industries = APP_STATE.tw_universe.list_industries()
            official_cnt = len(APP_STATE.tw_universe.current_equities(limit=2500))
            return self._send_json_response(
                {
                    "success": True,
                    "count": len(items),
                    "universe_mode": u_mode,
                    "is_full_universe": is_full,
                    "popular_watchlist_count": len(DEFAULT_POPULAR_WATCHLIST),
                    "popular_watchlist_is_full_universe": POPULAR_WATCHLIST_IS_FULL_UNIVERSE,
                    "official_equity_count": official_cnt,
                    "universe_sha256": u_sha,
                    "sync_info": sync_info,
                    "indices": MARKET_INDICES,
                    "industries": industries,
                    "items": items,
                }
            )

        if path == "/api/taiwan/quote":
            try:
                raw_sym = parse_qs(parsed.query).get("symbol", ["2330.TW"])[0].strip()
                if raw_sym.startswith("^"):
                    sym = raw_sym
                    idx_match = next((ix for ix in MARKET_INDICES if ix["symbol"] == sym), None)
                    meta = {"name": idx_match["name"], "industry": idx_match["tag"], "market": "INDEX"} if idx_match else {"name": sym, "industry": "大盤指數", "market": "INDEX"}
                else:
                    sym = APP_STATE.tw_universe.resolve_symbol(raw_sym)
                    matches = APP_STATE.tw_universe.search(query=sym.split(".")[0], limit=1)
                    meta = matches[0] if matches else {"name": sym, "industry": "台股標的"}
                import yfinance as yf
                ticker = yf.Ticker(sym)
                df = ticker.history(period="6mo", interval="1d")
                info = {}
                try:
                    info = ticker.info or {}
                except Exception:
                    info = {}
                panel = build_yuanta_style_quote_panel(df, sym, meta=meta, fundamentals=info)
                return self._send_json_response({"success": True, "data": panel})
            except Exception:
                _logger.exception("GET /api/taiwan/quote failed")
                return self._send_json_response({"success": False, "error": "INTERNAL_SERVER_ERROR"}, status=500)

        if path == "/api/taiwan/market":
            try:
                res = APP_STATE.get_taiwan_market_analysis()
                return self._send_json_response({"success": True, "data": res})
            except Exception:
                _logger.exception("GET /api/taiwan/market failed")
                return self._send_json_response({"success": False, "error": "INTERNAL_SERVER_ERROR"}, status=500)

        if path == "/api/taiwan/screener":
            try:
                detailed = APP_STATE.get_taiwan_screener_detailed()
                return self._send_json_response(
                    {
                        "success": True,
                        "scanned_count": detailed["scanned_count"],
                        "qualified_count": detailed["qualified_count"],
                        "picks": detailed["picks"],
                        "near_picks": detailed["near_picks"],
                        "defense_hedges": detailed["defense_hedges"],
                    }
                )
            except Exception:
                _logger.exception("GET /api/taiwan/screener failed")
                return self._send_json_response({"success": False, "error": "INTERNAL_SERVER_ERROR"}, status=500)

        if path == "/api/taiwan/report":
            with APP_STATE._state_lock:
                cur_rep = APP_STATE.last_taiwan_report
                cur_html = APP_STATE.last_taiwan_html

            return self._send_json_response(
                {
                    "success": True,
                    "generated": bool(cur_rep or cur_html),
                    "content": cur_rep or "尚無已生成報告，請點擊「生成晨報」按鈕。",
                    "html_content": cur_html or "",
                }
            )

        if path == "/api/crypto/account":
            try:
                guardrails = APP_STATE.get_crypto_guardrails_telemetry()
                pnl_tel = APP_STATE.read_crypto_pnl_telemetry(DATA_DIR)
                with APP_STATE._state_lock:
                    mode = APP_STATE.execution_mode
                    bot = APP_STATE.active_bot
                    bot_running = APP_STATE.bot_running
                    bot_strategy = APP_STATE.bot_strategy_name
                    logs_snap = list(APP_STATE.bot_logs[-50:])
                if mode == "BITUNIX_LIVE":
                    ticker = APP_STATE.bitunix_client.fetch_ticker(bot.symbol)
                    bal = APP_STATE.bitunix_client.fetch_balance()
                    positions = APP_STATE.bitunix_client.fetch_positions()
                    curr_price = ticker.get("last")
                    unrealized_pnl = sum([float(p.get("unrealized_pnl", 0.0)) for p in positions]) if positions else 0.0
                    return self._send_json_response(
                        {
                            "success": True,
                            "mode": "BITUNIX_LIVE",
                            "exchange": "bitunix",
                            "symbol": bot.symbol,
                            "current_price": curr_price,
                            "total_equity": bal.get("total_equity"),
                            "free_balance": bal.get("free_balance"),
                            "unrealized_pnl": unrealized_pnl,
                            "settlement_currency": "USDT",
                            "positions": positions,
                            "bot_running": bot_running,
                            "strategy": bot_strategy,
                            "active_strategies": guardrails["active_strategies"],
                            "guardrails": guardrails,
                            "pnl_telemetry": pnl_tel,
                            "logs": logs_snap,
                        }
                    )
                elif mode == "BINANCE_TESTNET":
                    ticker = APP_STATE.testnet_client.fetch_ticker(bot.symbol)
                    curr_price = ticker.get("last")
                    bal = APP_STATE.testnet_client.fetch_balance()
                    positions = APP_STATE.testnet_client.fetch_positions()
                    unrealized_pnl = sum([float(p.get("unrealized_pnl", 0.0)) for p in positions]) if positions else 0.0
                    return self._send_json_response(
                        {
                            "success": True,
                            "mode": "BINANCE_TESTNET",
                            "exchange": "binance_futures",
                            "symbol": bot.symbol,
                            "current_price": curr_price,
                            "total_equity": bal.get("total_equity"),
                            "free_balance": bal.get("free_balance"),
                            "unrealized_pnl": unrealized_pnl,
                            "settlement_currency": "USDT",
                            "zero_fee_usdc": False,
                            "positions": positions,
                            "bot_running": bot_running,
                            "strategy": bot_strategy,
                            "active_strategies": guardrails["active_strategies"],
                            "guardrails": guardrails,
                            "pnl_telemetry": pnl_tel,
                            "logs": logs_snap,
                        }
                    )
                else:
                    ticker = APP_STATE.testnet_client.fetch_ticker(bot.symbol)
                    curr_price = ticker.get("last")
                    equity = bot.get_equity(curr_price if curr_price is not None else (bot.entry_price or 0.0))
                    if curr_price is None:
                        unrealized_pnl = None
                    elif bot.position_side == "LONG" and bot.entry_price > 0:
                        unrealized_pnl = (curr_price - bot.entry_price) * bot.position
                    elif bot.position_side == "SHORT" and bot.entry_price > 0:
                        unrealized_pnl = (bot.entry_price - curr_price) * abs(bot.position)
                    else:
                        unrealized_pnl = 0.0

                    return self._send_json_response(
                        {
                            "success": True,
                            "mode": "PAPER_SANDBOX",
                            "symbol": bot.symbol,
                            "current_price": curr_price,
                            "total_equity": round(equity, 2),
                            "balance_usdt": round(bot.balance_usdt, 2),
                            "free_balance": round(bot.balance_usdt, 2),
                            "unrealized_pnl": round(unrealized_pnl, 2) if unrealized_pnl is not None else None,
                            "settlement_currency": "USDT",
                            "position_side": bot.position_side,
                            "position_amount": round(bot.position, 4),
                            "entry_price": bot.entry_price,
                            "bot_running": bot_running,
                            "strategy": bot_strategy,
                            "active_strategies": guardrails["active_strategies"],
                            "guardrails": guardrails,
                            "pnl_telemetry": pnl_tel,
                            "logs": logs_snap,
                        }
                    )
            except Exception:
                _logger.exception("GET /api/crypto/account failed")
                return self._send_json_response({"success": False, "error": "INTERNAL_SERVER_ERROR"}, status=500)

        if path == "/api/crypto/klines":
            try:
                symbol = parse_qs(parsed.query).get("symbol", [APP_STATE.active_bot.symbol])[0]
                interval = parse_qs(parsed.query).get("interval", ["1m"])[0]

                if not symbol.startswith("^") and (symbol.isdigit() or (len(symbol) <= 6 and "/" not in symbol and not symbol.endswith("USDT") and not symbol.endswith("USDC"))):
                    symbol = APP_STATE.tw_universe.resolve_symbol(symbol)
                is_taiwan = symbol.startswith("^") or symbol.endswith(".TW") or symbol.endswith(".TWO")
                if is_taiwan:
                    import yfinance as yf

                    period_map = {
                        "1m": "1d",
                        "5m": "5d",
                        "15m": "5d",
                        "1h": "1mo",
                        "1d": "6mo",
                    }
                    req_period = period_map.get(interval, "1mo")
                    ticker = yf.Ticker(symbol)
                    df = ticker.history(
                        period=req_period,
                        interval=interval if interval in ["1m", "5m", "15m", "1h", "1d"] else "1d",
                    )
                    if df.empty:
                        df = ticker.history(period="3mo", interval="1d")
                else:
                    loader = CryptoDataLoader()
                    df = loader.fetch_ohlcv(symbol=symbol, timeframe=interval, limit=120)

                candles = []
                for idx, row in df.iterrows():
                    ts = int(idx.timestamp()) if hasattr(idx, "timestamp") else int(time.time())
                    candles.append(
                        {
                            "time": ts,
                            "open": float(row["Open"]),
                            "high": float(row["High"]),
                            "low": float(row["Low"]),
                            "close": float(row["Close"]),
                            "volume": float(row.get("Volume", 0)),
                        }
                    )

                if len(candles) > 0:
                    close_series = df["Close"]
                    ma5_series = close_series.rolling(5).mean().fillna(close_series)
                    ma20_series = close_series.rolling(20).mean().fillna(close_series)
                    ma60_series = close_series.rolling(60).mean().fillna(close_series)
                    std20 = close_series.rolling(20).std().fillna(0)
                    upper_bb = (ma20_series + 2.0 * std20).fillna(close_series)
                    lower_bb = (ma20_series - 2.0 * std20).fillna(close_series)

                    overlay = {
                        "ma5": [{"time": int(t.timestamp()), "value": float(v)} for t, v in ma5_series.items()],
                        "ma20": [{"time": int(t.timestamp()), "value": float(v)} for t, v in ma20_series.items()],
                        "ma60": [{"time": int(t.timestamp()), "value": float(v)} for t, v in ma60_series.items()],
                        "bb_upper": [{"time": int(t.timestamp()), "value": float(v)} for t, v in upper_bb.items()],
                        "bb_lower": [{"time": int(t.timestamp()), "value": float(v)} for t, v in lower_bb.items()],
                    }
                else:
                    overlay = {
                        "ma5": [],
                        "ma20": [],
                        "ma60": [],
                        "bb_upper": [],
                        "bb_lower": [],
                    }

                markers = []
                with APP_STATE._state_lock:
                    bot = APP_STATE.active_bot
                if not is_taiwan and len(candles) > 0:
                    earliest_chart_ts = candles[0]["time"]
                    latest_chart_ts = candles[-1]["time"]
                    sync_obj = getattr(bot, "sync", None)
                    recent_orders = (
                        sync_obj.get_recent_orders(limit=20)
                        if sync_obj is not None and hasattr(sync_obj, "get_recent_orders")
                        else []
                    )
                    for ord_item in recent_orders:
                        try:
                            ord_ts = int(
                                time.mktime(datetime.strptime(ord_item["timestamp"], "%Y-%m-%d %H:%M:%S").timetuple())
                            )
                            if earliest_chart_ts <= ord_ts <= latest_chart_ts + 300:
                                side_upper = ord_item["side"].upper()
                                is_buy = side_upper == "BUY"
                                markers.append(
                                    {
                                        "time": ord_ts,
                                        "position": "belowBar" if is_buy else "aboveBar",
                                        "color": "#10b981" if is_buy else "#ef4444",
                                        "shape": "arrowUp" if is_buy else "arrowDown",
                                        "text": f"{side_upper} @ {ord_item['price']:.1f}",
                                    }
                                )
                        except Exception as _silent_exc:
                            _logger.debug("web_ui/server.py:L1947 suppressed exception: %s", _silent_exc)

                trade_lines = {}
                if bot.position > 0 and (bot.symbol == symbol or not is_taiwan):
                    entry = bot.entry_price or (candles[-1]["close"] if candles else 0)
                    trade_lines = {
                        "entry": entry,
                        "stop_loss": round(entry * 0.98, 2),
                        "take_profit": round(entry * 1.04, 2),
                    }

                return self._send_json_response(
                    {
                        "success": True,
                        "symbol": symbol,
                        "candles": candles,
                        "overlay": overlay,
                        "markers": markers,
                        "trade_lines": trade_lines,
                    }
                )
            except Exception:
                _logger.exception("GET /api/crypto/klines failed")
                return self._send_json_response({"success": False, "error": "INTERNAL_SERVER_ERROR"}, status=500)

        if path == "/api/brain/blueprints":
            bps = APP_STATE.research_factory.list_blueprints()
            return self._send_json_response({"success": True, "count": len(bps), "blueprints": bps})

        if path.startswith("/api/brain/blueprints/"):
            bp_id = path[len("/api/brain/blueprints/") :].strip("/")
            bp = APP_STATE.research_factory.get_blueprint(bp_id)
            if not bp:
                return self._send_json_response({"success": False, "error": "BLUEPRINT_NOT_FOUND"}, status=404)
            return self._send_json_response({"success": True, "blueprint": bp})

        if path.startswith("/api/brain/alphas/") and path.endswith("/robustness"):
            aid = path[len("/api/brain/alphas/") : -len("/robustness")].strip("/")
            rep = APP_STATE.research_factory.get_robustness_report(aid)
            if not rep:
                return self._send_json_response({"success": False, "alpha_id": aid, "status": "NOT_EVALUATED"}, status=404)
            return self._send_json_response({"success": True, "alpha_id": aid, "robustness": rep})

        if path == "/api/brain/research/lessons":
            lessons = APP_STATE.research_factory.list_research_lessons()
            return self._send_json_response({"success": True, "count": len(lessons), "lessons": lessons})

        if path == "/api/brain/war_room":
            return self._send_json_response(APP_STATE.get_gold_consultant_war_room())

        if path == "/api/brain/forensics":
            return self._send_json_response(APP_STATE.get_brain_forensics())

        if path == "/api/crypto/guardrails":
            return self._send_json_response({"success": True, **APP_STATE.get_crypto_guardrails_telemetry()})

        if path == "/api/crypto/portfolio_overview":
            return self._send_json_response(APP_STATE.get_crypto_portfolio_overview())

        if path == "/api/kb/search":
            qs = parse_qs(parsed.query)
            q_val = qs.get("q", [""])[0]
            kb_val = qs.get("kb", ["all"])[0]
            top_raw = qs.get("top", ["8"])[0]
            try:
                top_val = int(top_raw)
            except (TypeError, ValueError):
                top_val = 8
            return self._send_json_response(APP_STATE.search_local_kb(q_val, kb=kb_val, top=top_val))

        if path == "/api/brain/schedule":
            return self._send_json_response(APP_STATE.brain_scheduler.status())

        if path == "/api/brain/challenge_score":
            latest = APP_STATE.brain_score_tracker.latest()
            hist = APP_STATE.brain_score_tracker.history(limit=30)
            eta = estimate_days_to_10k(hist, target_score=10000.0, min_observations=7)
            total_pts = float(latest.total_score) if (latest and latest.total_score is not None) else None
            dist_10k = round(max(0.0, 10000.0 - total_pts), 2) if total_pts is not None else 10000.0
            pct_10k = round(min(100.0, (total_pts / 10000.0) * 100.0), 2) if total_pts is not None else 0.0
            today_str = datetime.now(timezone.utc).date().isoformat()
            next_ny_refresh = score_refresh_at_for_taipei_date(today_str, 3).isoformat()
            return self._send_json_response({
                "success": True,
                "challenge_url": "https://platform.worldquantbrain.com/competition/challenge",
                "latest": APP_STATE.brain_score_tracker.summary()["latest"],
                "cap_status": APP_STATE.brain_score_tracker.cap_status(),
                "distance_to_10000": dist_10k,
                "progress_pct_to_10000": pct_10k,
                "eta_to_10000": eta,
                "next_official_refresh_taipei": next_ny_refresh,
                "history_count": len(hist),
                "refresh_result": None,
            })

        if path == "/api/brain/alphas/discovered":
            discovered = APP_STATE.alpha_vault.list_discovered_alphas()
            stats = APP_STATE.alpha_vault.get_stats()
            return self._send_json_response(
                {
                    "success": True,
                    "count": len(discovered),
                    "stats": stats.get("summary", {}).get("discovered", {}),
                    "alphas": discovered,
                }
            )

        if path == "/api/brain/alphas":
            qs = parse_qs(parsed.query)
            qual_filter = qs.get("quality", [""])[0].strip().upper()
            if qual_filter == "ROBUST_GOOD":
                robust_rows = APP_STATE.research_factory.list_robust_good_alphas()
                return self._send_json_response({"success": True, "quality_filter": "ROBUST_GOOD", "count": len(robust_rows), "alphas": robust_rows})
            alphas = APP_STATE.alpha_vault.list_alphas()
            stats = APP_STATE.alpha_vault.get_stats()
            roadmap = APP_STATE.alpha_vault.get_brain_roadmap_guide()
            payout_sample = APP_STATE.alpha_vault.calculate_payout_projection(
                quarterly_pnl_usd=50000.0,
                sharpe=1.85,
                turnover_pct=32.0,
                is_consultant=True,
            )
            return self._send_json_response(
                {
                    "success": True,
                    "stats": stats,
                    "alphas": alphas,
                    "roadmap": roadmap,
                    "payout_sample": payout_sample,
                }
            )

        return super().do_GET()

QuantRequestHandler = AppAPIHandler

class ExclusiveWebUIThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self) -> None:
        import socket as _webui_socket
        _bind_guard = "P658_WEBUI_EXCLUSIVE_BIND"
        _ = _bind_guard
        if os.name == "nt" and hasattr(_webui_socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(_webui_socket.SOL_SOCKET, _webui_socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def run_server(port: int | None = None, host: str | None = None):
    if port is None:
        port = get_int_env("PORT", 8000)
    try:
        port_int = int(port)
    except (TypeError, ValueError):
        port_int = 8000
    if not (1 <= port_int <= 65535):
        port_int = 8000
    bind_host = (host or get_env("HOST", "127.0.0.1") or "127.0.0.1").strip() or "127.0.0.1"
    os.makedirs(STATIC_DIR, exist_ok=True)
    server_address = (bind_host, port_int)
    httpd = ExclusiveWebUIThreadingHTTPServer(server_address, AppAPIHandler)
    httpd.timeout = 15.0
    print(f"🚀 [Web UI Server] 服務已在 http://{bind_host}:{port_int} 啟動！")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑 伺服器正在優雅關閉...")
    finally:
        APP_STATE._shutting_down = True
        APP_STATE.stop_bot()
        httpd.server_close()

if __name__ == "__main__":
    run_server()
