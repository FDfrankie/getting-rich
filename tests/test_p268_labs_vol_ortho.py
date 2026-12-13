"""P268 tests: Verify Labs transpiler orthogonalizes against 60d volatility, not 1d returns."""
from __future__ import annotations

from worldquant_brain.labs_recipe_transpiler import transpile_recipe_to_fastexpr


def test_p268_vol_orthogonalization() -> None:
    for recipe in (
        "F|wy=0.80,wc=0.20,wd=0.50,a=0.15",
        "P|ba=0.04,sa=0.18,wv=0.70",
        "S|win=63,a=0.15,dir=1",
        "D|win=126,a=0.10,dir=0",
        "V|win=40,a=0.25,dir=0",
    ):
        expr = transpile_recipe_to_fastexpr(recipe)["expression"]
        assert "rank(ts_std_dev(returns, 60))" in expr
        assert "rank(returns))" not in expr
