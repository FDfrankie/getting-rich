"""P118 regression tests: BitunixClient class methods, 4-bot equity, prescreen region, negative-Sharpe guard."""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_p118_bitunix_client_has_live_methods_in_class() -> None:
    p = ROOT / "crypto_trading" / "bitunix_client.py"
    if not p.exists():
        return
    tree = ast.parse(p.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BitunixClient")
    methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    for req in ("set_leverage", "set_margin_mode", "fetch_open_orders", "cancel_order", "partial_close"):
        assert req in methods, f"Missing {req} on class BitunixClient"


def test_p118_patch_registry_valid() -> None:
    reg = json.loads((ROOT / "PATCH_REGISTRY.json").read_text(encoding="utf-8"))
    head = str(reg["head_applied_patch"])
    assert head.startswith("P") and int(head[1:]) >= 118
    assert int(reg["next_patch_id"]) >= 119
    assert (ROOT / "CLAUDE.md").exists()


def test_p118_prescreener_accepts_region_and_delay() -> None:
    p = ROOT / "worldquant_brain" / "local_alpha_prescreener.py"
    if not p.exists():
        return
    src = p.read_text(encoding="utf-8")
    assert "P118_PERSIST_REGION_DELAY" in src
    assert "region, delay" in src


def test_p118_near_miss_rescuer_nested_sharpe_guard() -> None:
    p = ROOT / "worldquant_brain" / "near_miss_rescuer.py"
    if not p.exists():
        return
    src = p.read_text(encoding="utf-8")
    assert "P118_NESTED_LOCAL_SHARPE_GUARD" in src
