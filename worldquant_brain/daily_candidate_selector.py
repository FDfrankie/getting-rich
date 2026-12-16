"""Daily Top-K Utility selector with rolling 80/20 exploit/explore policy."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

_logger = logging.getLogger(__name__)

from worldquant_brain.candidate_utility import UtilityResult, evaluate_candidate


@dataclass(frozen=True)
class SelectedCandidate:
    alpha_id: str
    selection_type: str
    utility: float
    utility_result: UtilityResult
    candidate: Mapping[str, Any]


@dataclass(frozen=True)
class SelectionBatch:
    selected: tuple[SelectedCandidate, ...]
    retained_pending_ids: tuple[str, ...]
    rejected_ids: tuple[str, ...]


def should_use_exploration_slot(formal_submission_count: int) -> bool:
    """Every 5th formal submission (2 out of 10 = 20%) is allocated to exploration."""
    next_submission_number = formal_submission_count + 1
    return (next_submission_number % 5) == 0


def _is_pool_safe_for_reserve(candidate: Mapping[str, Any], result: UtilityResult) -> bool:
    """Ensure reserve_high_value=True never picks pool-degrading alphas."""
    if not math.isfinite(float(result.submission_utility)) or result.submission_utility <= 0.0:
        return False
    corr = candidate.get("self_correlation")
    if corr is not None:
        if isinstance(corr, bool):
            return False
        try:
            corr_f = float(corr)
            if not math.isfinite(corr_f) or corr_f >= 0.50:
                return False
        except (TypeError, ValueError) as _corr_exc:
            _logger.debug("Non-numeric self_correlation ignored: %s", _corr_exc)
            return False
    return True


def select_daily_candidates(
    candidates: Iterable[Mapping[str, Any]],
    *,
    top_k: int = 2,
    formal_submission_count: int = 0,
    reserve_high_value: bool = False,
) -> SelectionBatch:
    if top_k < 0:
        raise ValueError("top_k must be >= 0")

    evaluated: list[tuple[Mapping[str, Any], UtilityResult]] = []
    rejected_ids: list[str] = []

    for candidate in candidates:
        alpha_id = str(
            candidate.get("alpha_id")
            or candidate.get("brain_alpha_id")
            or candidate.get("id")
            or ""
        )
        result = evaluate_candidate(candidate)
        if not result.eligible:
            rejected_ids.append(alpha_id)
            continue
        evaluated.append((candidate, result))

    if reserve_high_value:
        pool_safe = [item for item in evaluated if _is_pool_safe_for_reserve(item[0], item[1])]
        pool_unsafe = [item for item in evaluated if not _is_pool_safe_for_reserve(item[0], item[1])]
        pool_safe_sorted = sorted(
            pool_safe,
            key=lambda item: (
                item[1].submission_utility,
                -item[1].novelty_score,
                -item[1].stability_score,
                str(item[0].get("created_at") or ""),
            ),
            reverse=False,
        )
        pool_unsafe_sorted = sorted(
            pool_unsafe,
            key=lambda item: (
                item[1].submission_utility,
                item[1].novelty_score,
                item[1].stability_score,
                str(item[0].get("created_at") or ""),
            ),
            reverse=True,
        )
        exploitation = pool_safe_sorted + pool_unsafe_sorted
    else:
        exploitation = sorted(
            evaluated,
            key=lambda item: (
                item[1].submission_utility,
                item[1].novelty_score,
                item[1].stability_score,
                str(item[0].get("created_at") or ""),
            ),
            reverse=True,
        )

    exploration = sorted(
        evaluated,
        key=lambda item: (
            item[1].exploration_score,
            item[1].novelty_score,
            item[1].submission_utility,
        ),
        reverse=True,
    )

    def _is_too_similar_to_selected(cand: Mapping[str, Any], chosen: list[SelectedCandidate]) -> bool:
        expr_a = str(cand.get("expression") or "").strip()
        ds_a = str(cand.get("dataset_id") or "").strip()
        toks_a = {t for t in expr_a.replace("(", " ").replace(")", " ").replace(",", " ").split() if t}
        pnl_a = cand.get("daily_pnl_diff")
        for prev in chosen:
            p_cand = prev.candidate
            pnl_b = p_cand.get("daily_pnl_diff")
            if pnl_a is not None and pnl_b is not None and len(pnl_a) >= 20 and len(pnl_a) == len(pnl_b):
                import numpy as _np
                arr_a = _np.asarray(pnl_a, dtype=float)
                arr_b = _np.asarray(pnl_b, dtype=float)
                if _np.all(_np.isfinite(arr_a)) and _np.all(_np.isfinite(arr_b)) and float(_np.std(arr_a)) > 1e-12 and float(_np.std(arr_b)) > 1e-12:
                    c = float(_np.corrcoef(arr_a, arr_b)[0, 1])
                    if _np.isfinite(c) and abs(c) >= 0.65:
                        return True
            expr_b = str(p_cand.get("expression") or "").strip()
            toks_b = {t for t in expr_b.replace("(", " ").replace(")", " ").replace(",", " ").split() if t}
            if toks_a and toks_b:
                jac = len(toks_a & toks_b) / max(1, len(toks_a | toks_b))
                ds_b = str(p_cand.get("dataset_id") or "").strip()
                if (ds_a and ds_a == ds_b and jac >= 0.65) or jac >= 0.80:
                    return True
        return False

    chosen_ids: set[str] = set()
    selected: list[SelectedCandidate] = []

    for slot in range(top_k):
        use_exploration = should_use_exploration_slot(formal_submission_count + slot)
        source = exploration if use_exploration else exploitation
        selection_type = "EXPLORE" if use_exploration else ("CHALLENGE_LOWEST_QUALIFYING" if reserve_high_value else "EXPLOIT")
        selected_item = None

        for candidate, utility_result in source:
            alpha_id = str(
                candidate.get("alpha_id")
                or candidate.get("brain_alpha_id")
                or candidate.get("id")
                or ""
            )
            if alpha_id in chosen_ids or _is_too_similar_to_selected(candidate, selected):
                continue
            if use_exploration:
                has_official_sim = bool(
                    candidate.get("brain_simulation_id")
                    or candidate.get("simulation_id")
                    or candidate.get("status") in {"BRAIN_COMPLETE", "SUBMISSION_CANDIDATE", "IS_CHECK_PASSED", "CORRELATION_PASSED"}
                )
                if utility_result.exploration_score < 0.50 or not has_official_sim:
                    continue
            selected_item = (candidate, utility_result, alpha_id)
            break

        if selected_item is None and use_exploration:
            for candidate, utility_result in exploitation:
                alpha_id = str(
                    candidate.get("alpha_id")
                    or candidate.get("brain_alpha_id")
                    or candidate.get("id")
                    or ""
                )
                if alpha_id in chosen_ids or _is_too_similar_to_selected(candidate, selected):
                    continue
                selected_item = (candidate, utility_result, alpha_id)
                selection_type = "EXPLOIT_FALLBACK"
                break

        if selected_item is None:
            break

        candidate, utility_result, alpha_id = selected_item
        chosen_ids.add(alpha_id)
        selected.append(
            SelectedCandidate(
                alpha_id=alpha_id,
                selection_type=selection_type,
                utility=utility_result.submission_utility,
                utility_result=utility_result,
                candidate=candidate,
            )
        )

    retained_pending = [
        str(c.get("alpha_id") or c.get("brain_alpha_id") or c.get("id") or "")
        for c, _ in evaluated
        if str(c.get("alpha_id") or c.get("brain_alpha_id") or c.get("id") or "") not in chosen_ids
    ]

    return SelectionBatch(
        selected=tuple(selected),
        retained_pending_ids=tuple(retained_pending),
        rejected_ids=tuple(rejected_ids),
    )
