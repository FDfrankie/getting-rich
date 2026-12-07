"""P122 regression tests: mathematical canonical equivalence & metric-signature dedup."""
from __future__ import annotations

from worldquant_brain.canonical_ast import canonical_equivalence_key, dedup_candidates_by_equivalence
from worldquant_brain.submit_api import BrainSubmitAPIMixin


def test_p122_monotone_rank_wrappers_collapse_to_same_key() -> None:
    e1 = "group_neutralize(regression_proj(rank(quantile(winsorize(divide(ts_backfill(vec_avg(fnd14_company_is_active_filer), 20), close), std=4))), rank(cap)), subindustry)"
    e2 = "group_neutralize(regression_proj(rank(rank(winsorize(divide(ts_backfill(vec_sum(fnd14_company_is_active_filer), 20), close), std=4))), rank(cap)), subindustry)"
    e3 = "group_neutralize(regression_proj(rank(zscore(winsorize(divide(ts_backfill(vec_sum(fnd14_company_is_active_filer), 20), close), std=4))), rank(cap)), subindustry)"
    assert canonical_equivalence_key(e1) == canonical_equivalence_key(e2) == canonical_equivalence_key(e3)
    kept = dedup_candidates_by_equivalence([{"expression": e1}, {"expression": e2}, {"expression": e3}])
    assert len(kept) == 1


def test_p122_mean_prefix_equals_vec_avg() -> None:
    a = "ts_decay_linear(group_rank(ts_zscore(ts_delta(ts_backfill(mean_merger_acquisition_sentiment, 5) / cap, 2), 20), subindustry), 5)"
    b = "ts_decay_linear(group_rank(ts_zscore(ts_delta(ts_backfill(vec_avg(merger_acquisition_sentiment), 5) / cap, 2), 20), subindustry), 5)"
    assert canonical_equivalence_key(a) == canonical_equivalence_key(b)


def test_p122_metric_signature_dedup() -> None:
    rows = [
        {"alpha_id": "VkM02YW5", "region": "USA", "sharpe": 2.25, "fitness": 1.25, "turnover": 0.4134},
        {"alpha_id": "zqA2OkLo", "region": "USA", "sharpe": 2.25, "fitness": 1.25, "turnover": 0.4134},
        {"alpha_id": "xAl7r1Pn", "region": "USA", "sharpe": 2.77, "fitness": 2.24, "turnover": 0.1618},
    ]
    out = BrainSubmitAPIMixin.dedup_candidates_by_metric_signature(rows)
    assert [r["alpha_id"] for r in out] == ["VkM02YW5", "xAl7r1Pn"]
