from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from worldquant_brain.batch_packer import pack_full_batches

_AI_PREFIXES: tuple[str, ...] = ("AI_TUNED", "AI_POOL", "TRIAGE_TURBO")


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return int(default)
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError):
        return int(default)
    if not math.isfinite(fv):
        return int(default)
    return max(0, int(fv))


def count_ai_tuned_completions(results: Sequence[Any] | None) -> int:
    if not results:
        return 0
    cnt = 0
    for item in results:
        if not isinstance(item, Mapping):
            continue
        stage_u = str(item.get("stage") or "").strip().upper()
        src_u = str(item.get("source") or "").strip().upper()
        if any(stage_u.startswith(p) or src_u.startswith(p) for p in _AI_PREFIXES):
            cnt += 1
    return cnt


@dataclass(frozen=True)
class AIPoolDecision:
    allocate_ai: bool
    bypass_global_cold: bool
    target_share: float
    current_share: float
    priority_scopes: tuple[tuple[str, int], ...]
    reason: str


class AIPoolSlotScheduler:
    def __init__(
        self,
        *,
        min_share: float = 0.30,
        target_share: float = 0.40,
        reserved_mod10_slots: tuple[int, ...] = (0, 3, 6, 9),
        default_priority_scopes: tuple[tuple[str, int], ...] = (("EUR", 1), ("USA", 0)),
    ) -> None:
        self.min_share = max(0.05, min(0.80, float(min_share)))
        self.target_share = max(self.min_share, min(0.90, float(target_share)))
        self.reserved_mod10_slots = tuple(int(s) % 10 for s in reserved_mod10_slots)
        self.default_priority_scopes = tuple(default_priority_scopes)

    def resolve_ai_pool_turn(
        self,
        dispatched_turn: int,
        *,
        ai_sims_today: int = 0,
        total_sims_today: int = 0,
        tier_a_available: bool = True,
        has_gap_themes: bool = True,
        conserve_mode: bool = False,
        datasets_override: bool = False,
    ) -> AIPoolDecision:
        if datasets_override:
            return AIPoolDecision(False, False, self.target_share, 0.0, self.default_priority_scopes, "DATASETS_OVERRIDE")
        ai_n = _safe_int(ai_sims_today, 0)
        tot_n = max(ai_n, _safe_int(total_sims_today, 0))
        cur_share = (ai_n / float(tot_n)) if tot_n > 0 else 0.0
        turn_mod = _safe_int(dispatched_turn, 0) % 10
        if conserve_mode and (tier_a_available or has_gap_themes):
            return AIPoolDecision(True, True, self.target_share, round(cur_share, 4), self.default_priority_scopes, "CONSERVE_MODE_AI_PRIORITY")
        if (tier_a_available or has_gap_themes) and tot_n >= 10 and cur_share < self.min_share:
            return AIPoolDecision(True, True, self.target_share, round(cur_share, 4), self.default_priority_scopes, "DEFICIT_CATCHUP_RESERVE")
        if (tier_a_available or has_gap_themes) and turn_mod in self.reserved_mod10_slots:
            return AIPoolDecision(True, True, self.target_share, round(cur_share, 4), self.default_priority_scopes, "GUARANTEED_40PCT_SLOT")
        return AIPoolDecision(False, False, self.target_share, round(cur_share, 4), self.default_priority_scopes, "NON_AI_TURN")

    def pack_ai_batches(
        self,
        primary_items: Sequence[Mapping[str, Any]] | None,
        filler_items: Sequence[Mapping[str, Any]] | None = (),
        *,
        target_batch_size: int = 10,
        max_batches: int = 8,
    ) -> list[list[dict[str, Any]]]:
        return pack_full_batches(
            primary_items,
            filler_items,
            target_batch_size=target_batch_size,
            max_batches=max_batches,
            priority_scopes=self.default_priority_scopes,
        )
