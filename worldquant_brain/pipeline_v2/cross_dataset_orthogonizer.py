from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

DEFAULT_CROSS_FAMILY_MAP: dict[str, tuple[tuple[str, str], ...]] = {
    "pv": (
        ("fundamental", "cashflow_op"),
        ("analyst", "anl4_eps_mean"),
        ("model", "mdl175_score"),
        ("news", "nws12_sentiment"),
    ),
    "fundamental": (
        ("analyst", "anl4_eps_mean"),
        ("model", "mdl175_score"),
        ("option", "opt_iv_call_30d"),
        ("news", "nws12_sentiment"),
        ("pv", "vwap"),
    ),
    "analyst": (
        ("fundamental", "ebitda"),
        ("model", "mdl175_score"),
        ("news", "nws12_sentiment"),
        ("option", "opt_iv_call_30d"),
        ("pv", "vwap"),
    ),
    "model": (
        ("fundamental", "cashflow_op"),
        ("analyst", "anl4_eps_mean"),
        ("news", "nws12_sentiment"),
        ("pv", "vwap"),
    ),
    "option": (
        ("pv", "ts_std_dev(returns, 20)"),
        ("fundamental", "cashflow_op"),
        ("analyst", "anl4_eps_mean"),
        ("news", "nws12_sentiment"),
    ),
    "news": (
        ("analyst", "anl4_eps_mean"),
        ("fundamental", "cashflow_op"),
        ("model", "mdl175_score"),
        ("pv", "vwap"),
    ),
}

_USA_D0_BLOCKED_PREFIXES: tuple[str, ...] = ("fnd110_", "fundamental110")
_CORE_FIELD_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]*)\b")
_OP_KEYWORDS: frozenset[str] = frozenset(
    {
        "rank",
        "zscore",
        "winsorize",
        "ts_mean",
        "ts_std_dev",
        "ts_sum",
        "ts_rank",
        "ts_zscore",
        "ts_delta",
        "ts_delay",
        "ts_decay_linear",
        "ts_corr",
        "ts_regression",
        "group_neutralize",
        "group_rank",
        "group_zscore",
        "group_scale",
        "vector_neut",
        "regression_neut",
        "trade_when",
        "hump",
        "signed_power",
        "quantile",
        "scale",
        "abs",
        "log",
        "sign",
        "max",
        "min",
        "if_else",
        "true",
        "false",
        "std",
        "driver",
        "gaussian",
        "cauchy",
        "sigma",
        "subindustry",
        "industry",
        "sector",
        "market",
        "country",
        "exchange",
        "nan",
    }
)


def normalize_dataset_family(dataset_id: str | None) -> str:
    ds = str(dataset_id or "").strip().lower()
    if not ds:
        return "pv"
    if any(k in ds for k in ("fnd", "fund", "balance", "cash", "income", "acct")):
        return "fundamental"
    if any(k in ds for k in ("anl", "analyst", "est", "eps", "rec")):
        return "analyst"
    if any(k in ds for k in ("mdl", "model", "alpha", "ml", "score")):
        return "model"
    if any(k in ds for k in ("opt", "option", "iv", "skew", "gamma")):
        return "option"
    if any(k in ds for k in ("nws", "news", "sent", "social", "forum", "event")):
        return "news"
    if any(k in ds for k in ("pv", "price", "vol", "bar", "micro", "tick")):
        return "pv"
    return "fundamental"


def _is_field_blocked(field_name: str, region: str, delay: int) -> bool:
    fl = str(field_name or "").strip().lower()
    reg_u = str(region or "USA").strip().upper()
    if not fl:
        return True
    if reg_u == "USA" and int(delay) == 0 and any(fl.startswith(p) for p in _USA_D0_BLOCKED_PREFIXES):
        return True
    if int(delay) == 0 and fl in ("bookvalue_ps", "fnd6_oancf"):
        return True
    if fl == "bonus_share_rate" and not (reg_u == "CHN" and int(delay) == 1):
        return True
    return False


def _extract_primary_field(expr: str) -> str:
    candidates = [
        tok
        for tok in _CORE_FIELD_RE.findall(str(expr or ""))
        if tok.lower() not in _OP_KEYWORDS and not tok.isdigit()
    ]
    non_pv_base = [t for t in candidates if t.lower() not in ("close", "open", "high", "low", "volume", "vwap", "returns", "adv20", "cap")]
    if non_pv_base:
        return non_pv_base[0]
    return candidates[0] if candidates else ""


class CrossDatasetOrthogonizer:
    def __init__(
        self,
        family_map: Mapping[str, Sequence[tuple[str, str]]] | None = None,
    ) -> None:
        self.family_map: dict[str, tuple[tuple[str, str], ...]] = {
            k: tuple(v) for k, v in (family_map or DEFAULT_CROSS_FAMILY_MAP).items()
        }

    def _resolve_replacement(
        self,
        target_family: str,
        default_field: str,
        region: str,
        delay: int,
        catalog_fields: Mapping[str, Sequence[str]] | None,
    ) -> tuple[str, str] | None:
        if isinstance(catalog_fields, Mapping):
            for ds_name, fields in catalog_fields.items():
                if normalize_dataset_family(ds_name) != target_family:
                    continue
                for fld in (fields or ()):
                    fs = str(fld or "").strip()
                    if fs and not _is_field_blocked(fs, region, delay):
                        return str(ds_name), fs
        if _is_field_blocked(default_field, region, delay):
            return None
        if "(" in default_field:
            return f"{target_family}_ortho", default_field
        if catalog_fields is not None:
            return None
        return f"{target_family}_ortho", default_field

    def generate_orthogonal_variants(
        self,
        expr: str,
        settings: Mapping[str, Any] | None,
        *,
        catalog_fields: Mapping[str, Sequence[str]] | None = None,
        unlocked_ops: Sequence[str] | frozenset[str] = (),
        max_variants: int = 6,
    ) -> list[tuple[str, str, dict[str, Any]]]:
        raw_expr = str(expr or "").strip()
        if not raw_expr or ";" in raw_expr:
            return []
        base_s = dict(settings or {})
        reg = str(base_s.get("region") or "USA").strip().upper() or "USA"
        try:
            dly = int(base_s.get("delay") if base_s.get("delay") is not None else 1)
        except (TypeError, ValueError, OverflowError):
            dly = 1
        src_ds = str(base_s.get("dataset_id") or "")
        src_family = normalize_dataset_family(src_ds)
        primary_field = _extract_primary_field(raw_expr)
        if not primary_field:
            return []
        unlocked = {str(op).strip().lower() for op in (unlocked_ops or ()) if str(op).strip()}
        use_reg_neut = "regression_neut" in unlocked
        cap = max(1, min(12, int(max_variants)))
        targets = self.family_map.get(src_family, DEFAULT_CROSS_FAMILY_MAP["pv"])
        out: list[tuple[str, str, dict[str, Any]]] = []
        seen_exprs: set[str] = {raw_expr}
        field_re = re.compile(rf"\b{re.escape(primary_field)}\b")
        groups = ("sector", "industry", "subindustry")
        transforms = ("rank", "zscore", "winsorize")
        for idx, (fam, def_fld) in enumerate(targets):
            if len(out) >= cap:
                break
            resolved = self._resolve_replacement(fam, def_fld, reg, dly, catalog_fields)
            if resolved is None:
                continue
            new_ds, new_fld = resolved
            if new_ds.strip().lower() == src_ds.strip().lower():
                continue
            swapped = field_re.sub(new_fld, raw_expr, count=2)
            if swapped == raw_expr:
                continue
            tr = transforms[idx % len(transforms)]
            grp = groups[idx % len(groups)]
            if tr == "winsorize":
                inner = f"winsorize(zscore({swapped}), std=2.5)"
            else:
                inner = f"{tr}({swapped})"
            if use_reg_neut and idx % 2 == 1:
                m_expr = f"group_neutralize(regression_neut({inner}, rank(returns)), {grp})"
            else:
                m_expr = f"group_neutralize(vector_neut({inner}, rank(returns)), {grp})"
            if m_expr in seen_exprs:
                continue
            seen_exprs.add(m_expr)
            m_sett = dict(base_s)
            m_sett["dataset_id"] = new_ds
            m_sett["neutralization"] = "STATISTICAL" if idx % 2 == 0 else "CROWDING"
            m_sett["truncation"] = 0.03
            m_sett["decay"] = max(4, min(12, 6 + idx * 2))
            tag = f"FIX_CORR_XDS_{fam.upper()}_{tr.upper()}"
            out.append((tag, m_expr, m_sett))
        return out
