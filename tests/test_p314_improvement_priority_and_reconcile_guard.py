from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(rel_path: str, mod_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_opt_policy_stub() -> None:
    if "worldquant_brain" not in sys.modules:
        pkg = types.ModuleType("worldquant_brain")
        pkg.__path__ = [str(REPO_ROOT / "worldquant_brain")]
        sys.modules["worldquant_brain"] = pkg
    if "worldquant_brain.optimization_policy" not in sys.modules:
        op_path = REPO_ROOT / "worldquant_brain" / "optimization_policy.py"
        if op_path.exists():
            _load_module("worldquant_brain/optimization_policy.py", "worldquant_brain.optimization_policy")
        else:
            from dataclasses import dataclass
            from enum import StrEnum

            op = types.ModuleType("worldquant_brain.optimization_policy")

            class AlphaDiagnosis(StrEnum):
                HIGH_TURNOVER_PRODUCTIVE = "HIGH_TURNOVER_PRODUCTIVE"
                HIGH_TURNOVER_LOW_RETURN = "HIGH_TURNOVER_LOW_RETURN"

            class OptimizationObjective(StrEnum):
                BALANCED = "BALANCED"

            @dataclass(frozen=True)
            class AlphaPerformance:
                returns: float
                net_returns: float
                sharpe: float
                fitness: float
                turnover: float
                margin: float
                drawdown: float
                volatility: float | None = None
                coverage: float | None = None
                previous_net_returns: float | None = None
                previous_turnover: float | None = None

            @dataclass(frozen=True)
            class ObjectivePolicy:
                objective: OptimizationObjective

            op.AlphaDiagnosis = AlphaDiagnosis
            op.AlphaPerformance = AlphaPerformance
            op.ObjectivePolicy = ObjectivePolicy
            op.OptimizationObjective = OptimizationObjective
            op.diagnose_alpha = lambda perf, pol: []
            op.recommend_actions = lambda perf, pol: []
            op.turnover_efficiency = lambda perf: 0.0
            sys.modules["worldquant_brain.optimization_policy"] = op


def _ensure_crypto_stubs() -> None:
    if "crypto_trading" not in sys.modules:
        pkg = types.ModuleType("crypto_trading")
        pkg.__path__ = [str(REPO_ROOT / "crypto_trading")]
        sys.modules["crypto_trading"] = pkg
    if "crypto_trading.order_execution_service" not in sys.modules:
        oes = types.ModuleType("crypto_trading.order_execution_service")
        oes.is_exchange_risk_event_order = lambda cid: False
        sys.modules["crypto_trading.order_execution_service"] = oes
    if "crypto_trading.order_manager" not in sys.modules:
        from enum import StrEnum

        om = types.ModuleType("crypto_trading.order_manager")

        class OrderState(StrEnum):
            CREATED = "CREATED"
            SUBMITTING = "SUBMITTING"
            ACKNOWLEDGED = "ACKNOWLEDGED"
            PARTIALLY_FILLED = "PARTIALLY_FILLED"
            FILLED = "FILLED"
            CANCEL_PENDING = "CANCEL_PENDING"
            CANCELLED = "CANCELLED"
            REJECTED = "REJECTED"
            UNKNOWN = "UNKNOWN"

        class OrderManager:
            def __init__(self) -> None:
                self.updates: list[tuple[str, OrderState, str | None]] = []

            def update_order_state(self, cid: str, state: OrderState, exchange_order_id: str | None = None) -> None:
                self.updates.append((cid, state, exchange_order_id))

        om.OrderState = OrderState
        om.OrderManager = OrderManager
        sys.modules["crypto_trading.order_manager"] = om


class P314HardeningTests(unittest.TestCase):
    def test_improvement_priority_blocks_nan_and_malformed_metrics(self) -> None:
        _ensure_opt_policy_stub()
        mod = _load_module("worldquant_brain/improvement_priority.py", "p314_improvement_priority")

        nan_record = {
            "brain_alpha_id": "NAN_ALPHA_1",
            "metrics_source": "WORLDQUANT_BRAIN",
            "official_simulation_id": "sim_123",
            "sharpe": float("nan"),
            "fitness": float("nan"),
            "self_correlation": float("nan"),
            "volatility": "bad_vol",
        }
        plan_nan = mod.evaluate_improvement_priority(nan_record)
        self.assertEqual(plan_nan.priority, mod.PriorityTier.P0)
        self.assertEqual(plan_nan.disposition, mod.AlphaDisposition.CORRELATION_REPAIR)
        self.assertEqual(plan_nan.primary_failure_gate, "SELF_CORRELATION_MISSING")
        self.assertFalse(plan_nan.allow_robustness_promotion)

        bad_num_record = {
            "brain_alpha_id": "BAD_NUM_2",
            "metrics_source": "WORLDQUANT_BRAIN",
            "official_simulation_id": "sim_456",
            "sharpe": "N/A",
            "fitness": True,
            "self_correlation": 0.2,
            "volatility": "invalid",
        }
        plan_bad = mod.evaluate_improvement_priority(bad_num_record)
        self.assertEqual(plan_bad.priority, mod.PriorityTier.P6)
        self.assertEqual(plan_bad.disposition, mod.AlphaDisposition.ARCHIVE)
        self.assertFalse(plan_bad.allow_robustness_promotion)

    def test_reconciliation_service_flags_unmapped_inflight_remote_status(self) -> None:
        _ensure_crypto_stubs()
        mod = _load_module("crypto_trading/reconciliation_service.py", "p314_recon")

        svc = mod.ReconciliationService()
        report = svc.reconcile(
            local_positions={"BTC/USDT": 0.1},
            remote_positions=[{"symbol": "BTC/USDT:USDT", "side": "LONG", "contracts": 0.1}],
            local_orders=[{"client_order_id": "cid_1", "exchange_order_id": "ex_1", "state": "SUBMITTING"}],
            remote_orders=[{"id": "ex_1", "clientOrderId": "cid_1", "symbol": "BTC/USDT", "status": "WEIRD_UNKNOWN"}],
            local_balance=1000.0,
            remote_balance=1000.0,
        )
        self.assertFalse(report["is_reconciled"])
        self.assertEqual(report["allowed_actions"], "REDUCE_ONLY")
        self.assertEqual(report["unknown_order_count"], 1)
        self.assertFalse(svc.is_ready_for_trading())


if __name__ == "__main__":
    unittest.main()
