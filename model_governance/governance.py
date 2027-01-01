"""
Model Governance, Artifact Trust Registry, Anti-Drift, and Distribution Validation.
Complies with docs/ROUND4_BRAIN_TAIWAN_GOVERNANCE_COMPACT.md (P11).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("ModelGovernance")


def _safe_sha256_match(actual_hex: str, expected_raw: Any) -> bool:
    exp = str(expected_raw or "").strip().lower()
    if not exp or not exp.isascii():
        return False
    return hmac.compare_digest(actual_hex.lower(), exp)


def compute_file_sha256(filepath: str) -> str:
    return sha256_file(filepath)


class ModelManifest:
    """Model manifest schema to guarantee artifact trust, lineage, and SHA-256 verification."""

    def __init__(
        self,
        model_name: str,
        version: str,
        weights_sha256: str,
        framework: str = "pytorch",
        weights_only: bool = True,
        training_date: Optional[str] = None,
        author: Optional[str] = None,
        metrics: Optional[Dict[str, float]] = None,
    ) -> None:
        self.model_name = model_name
        self.version = version
        self.weights_sha256 = weights_sha256
        self.framework = framework
        self.weights_only = weights_only
        self.training_date = training_date
        self.author = author
        self.metrics = metrics or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "version": self.version,
            "weights_sha256": self.weights_sha256,
            "framework": self.framework,
            "weights_only": self.weights_only,
            "training_date": self.training_date,
            "author": self.author,
            "metrics": self.metrics,
        }

    _P327_OBS_GOV_HARDENED = True

    _P389_MARKER = "p389_governance_and_alert_manager_guard"
    _P417_GOVERNANCE_OVERFLOW_ITER_GUARD = True

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ModelManifest:
        if not isinstance(data, dict):
            raise TypeError("manifest data must be a dict")
        raw_name = data["model_name"]
        raw_ver = data["version"]
        raw_sha = data["weights_sha256"]
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(raw_ver, str) or not raw_ver.strip():
            raise ValueError("version must be a non-empty string")
        if not isinstance(raw_sha, str) or not raw_sha.strip():
            raise ValueError("weights_sha256 must be a non-empty string")
        raw_wo = data.get("weights_only", True)
        if not isinstance(raw_wo, bool):
            raise TypeError("weights_only must be a boolean")
        clean_metrics: Dict[str, float] = {}
        raw_metrics = data.get("metrics")
        if isinstance(raw_metrics, dict):
            for mk, mv in raw_metrics.items():
                if isinstance(mv, bool):
                    continue
                try:
                    mf = float(mv)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(mf):
                    clean_metrics[str(mk)] = mf
        return cls(
            model_name=raw_name.strip(),
            version=raw_ver.strip(),
            weights_sha256=raw_sha.strip(),
            framework=data.get("framework", "pytorch"),
            weights_only=raw_wo,
            training_date=data.get("training_date"),
            author=data.get("author"),
            metrics=clean_metrics,
        )


class ArtifactRegistry:
    """
    Registry for loading and validating model artifacts.
    - Quarantines unverified/unmanifested artifacts to artifacts/legacy_unverified/
    - Validates SHA-256 before loading
    - Enforces weights_only=True for PyTorch / state_dict loading
    """

    def __init__(self, base_dir: str) -> None:
        self.base_dir = base_dir
        self.legacy_unverified_dir = os.path.join(base_dir, "legacy_unverified")
        os.makedirs(self.legacy_unverified_dir, exist_ok=True)

    def verify_and_quarantine_if_untrusted(
        self,
        artifact_path: str,
        manifest_path: Optional[str] = None,
        *,
        quarantine_move: bool = True,
    ) -> Tuple[bool, str]:
        _p401_gov_guard = "P401_GOVERNANCE_ISFILE_AND_OSERROR_GUARD"
        if not isinstance(artifact_path, (str, os.PathLike)):
            return False, "ARTIFACT_NOT_FOUND"
        artifact_str = os.fspath(artifact_path)
        if not isinstance(artifact_str, str) or not artifact_str.strip() or not os.path.isfile(artifact_str):
            return False, "ARTIFACT_NOT_FOUND"
        artifact_path = artifact_str

        def _transfer(src: str, dst: str) -> None:
            if os.path.abspath(src) == os.path.abspath(dst):
                return
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            (shutil.move if quarantine_move else shutil.copy2)(src, dst)

        manifest_str: Optional[str] = None
        if isinstance(manifest_path, (str, os.PathLike)):
            cand_m = os.fspath(manifest_path)
            if isinstance(cand_m, str) and cand_m.strip():
                manifest_str = cand_m
        if not manifest_str or not os.path.isfile(manifest_str):
            dest = os.path.join(self.legacy_unverified_dir, os.path.basename(artifact_path))
            _transfer(artifact_path, dest)
            return False, f"QUARANTINED_TO_{dest}"
        manifest_path = manifest_str

        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
            if not isinstance(manifest_data, dict):
                raise TypeError("manifest root must be a JSON object")
            manifest = ModelManifest.from_dict(manifest_data)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
            dest = os.path.join(self.legacy_unverified_dir, f"invalid_manifest_{os.path.basename(artifact_path)}")
            _transfer(artifact_path, dest)
            return False, f"INVALID_MANIFEST_QUARANTINED_TO_{dest}"

        if manifest.weights_only is not True:
            dest = os.path.join(self.legacy_unverified_dir, f"unsafe_weights_only_{os.path.basename(artifact_path)}")
            _transfer(artifact_path, dest)
            return False, f"WEIGHTS_ONLY_REQUIRED_QUARANTINED_TO_{dest}"

        try:
            actual_sha = compute_file_sha256(artifact_path)
        except OSError:
            return False, "ARTIFACT_READ_ERROR"
        if not _safe_sha256_match(actual_sha, manifest.weights_sha256):
            dest = os.path.join(self.legacy_unverified_dir, f"tampered_{os.path.basename(artifact_path)}")
            _transfer(artifact_path, dest)
            return False, f"SHA256_MISMATCH_QUARANTINED_TO_{dest}"

        if str(manifest.framework or "").strip().lower() == "pytorch":
            try:
                with open(artifact_path, "rb") as _fh:
                    _head = _fh.read(4)
            except OSError:
                return False, "ARTIFACT_READ_ERROR"
            _is_torch_binary = (
                _head[:2] == b"PK"
                or _head[:1] == b"\x80"
                or (
                    _head[:1] in (b"c", b"(", b"}", b"]")
                    and str(artifact_path).lower().endswith((".pt", ".pth", ".pkl", ".bin"))
                )
            )
            torch_mod = sys.modules.get("torch")
            if torch_mod is None and _is_torch_binary:
                try:
                    import torch as torch_mod
                except Exception:
                    torch_mod = None
            _is_mocked_loader = (
                torch_mod is not None
                and getattr(getattr(torch_mod, "load", None), "__module__", "") != "torch.serialization"
            )
            if torch_mod is not None and (_is_torch_binary or _is_mocked_loader):
                try:
                    torch_mod.load(artifact_path, map_location="cpu", weights_only=True)
                except Exception:
                    dest = os.path.join(self.legacy_unverified_dir, f"unsafe_pickle_{os.path.basename(artifact_path)}")
                    _transfer(artifact_path, dest)
                    return False, f"UNSAFE_ARTIFACT_QUARANTINED_TO_{dest}"
            elif _is_torch_binary and _head[:2] != b"PK":
                dest = os.path.join(self.legacy_unverified_dir, f"unsafe_pickle_{os.path.basename(artifact_path)}")
                _transfer(artifact_path, dest)
                return False, f"UNSAFE_ARTIFACT_QUARANTINED_TO_{dest}"

        return True, "TRUSTED"


def validate_ppo_action_distribution(
    action_probabilities: List[float],
    min_entropy_threshold: float = 0.1,
) -> Tuple[bool, float]:
    """
    Validate that PPO agent's action probability distribution has not collapsed to a degenerate state.
    Computes Shannon entropy: -sum(p * log(p))
    """
    _p401_ppo_guard = "P401_PPO_TYPE_AND_BOOL_GUARD"
    if isinstance(min_entropy_threshold, bool):
        return False, 0.0
    if isinstance(action_probabilities, (str, bytes, bytearray, dict)) or not hasattr(action_probabilities, "__iter__"):
        return False, 0.0
    try:
        min_ent = float(min_entropy_threshold)
    except (TypeError, ValueError, OverflowError):
        return False, 0.0
    if not math.isfinite(min_ent) or min_ent < 0.0:
        return False, 0.0

    cleaned: List[float] = []
    for p in action_probabilities:
        if isinstance(p, bool):
            return False, 0.0
        try:
            pf = float(p)
        except (TypeError, ValueError, OverflowError):
            return False, 0.0
        if not math.isfinite(pf) or pf < 0.0:
            return False, 0.0
        cleaned.append(pf)

    if not cleaned:
        return False, 0.0
    total = sum(cleaned)
    if not math.isfinite(total) or total <= 0.0:
        return False, 0.0

    probs = [p / total for p in cleaned]
    entropy = -sum(p * math.log(p + 1e-12) for p in probs if p > 0.0)
    if not math.isfinite(entropy):
        return False, 0.0

    is_valid = entropy >= min_ent
    return is_valid, round(entropy, 4)


MANIFEST_ALIASES: dict[str, str] = {
    "taiwan_stock_ranker.joblib": "taiwan_stock_manifest.json",
    "crypto_lgbm_weights.joblib": "crypto_lgbm_manifest.json",
}


@dataclass(frozen=True)
class ManifestDecision:
    allowed: bool
    status: str
    reason: str
    manifest: dict[str, Any]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_manifest_fields(manifest: dict[str, Any]) -> dict[str, Any]:
    """Ensure both canonical (`feature_columns`, `symbols`) and legacy (`feature_cols`, `universe_symbols`) keys are present."""
    out = dict(manifest)
    if "feature_columns" not in out and isinstance(out.get("feature_cols"), (list, tuple)):
        out["feature_columns"] = list(out["feature_cols"])
    elif "feature_cols" not in out and isinstance(out.get("feature_columns"), (list, tuple)):
        out["feature_cols"] = list(out["feature_columns"])
    if "symbols" not in out and isinstance(out.get("universe_symbols"), (list, tuple)):
        out["symbols"] = list(out["universe_symbols"])
    elif "universe_symbols" not in out and isinstance(out.get("symbols"), (list, tuple)):
        out["universe_symbols"] = list(out["symbols"])
    return out


def resolve_manifest_path(model: Path) -> Path:
    manifest_path = model.with_name(model.stem + "_manifest.json")
    if not manifest_path.exists() and model.name in MANIFEST_ALIASES:
        alt = model.with_name(MANIFEST_ALIASES[model.name])
        if alt.exists():
            return alt
    return manifest_path


def validate_model_manifest(
    model_path: str | Path,
    *,
    require_inference_approval: bool = True,
    require_order_approval: bool = False,
) -> ManifestDecision:
    """Validate a model without guessing missing approval fields.

    Old manifests that omit explicit approval are quarantined intentionally.
    """
    if model_path is None or not str(model_path).strip():
        return ManifestDecision(False, "MODEL_MISSING", "empty model_path", {})
    model = Path(str(model_path).strip())
    manifest_path = resolve_manifest_path(model)
    if not model.exists() or not model.is_file():
        return ManifestDecision(False, "MODEL_MISSING", str(model), {})
    if not manifest_path.exists() or not manifest_path.is_file():
        return ManifestDecision(False, "MANIFEST_MISSING", str(manifest_path), {})
    try:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw_manifest, dict):
            return ManifestDecision(False, "MANIFEST_INVALID", "manifest root must be a JSON object", {})
        manifest = normalize_manifest_fields(raw_manifest)
    except Exception as exc:
        return ManifestDecision(False, "MANIFEST_INVALID", type(exc).__name__, {})

    if manifest.get("is_synthetic") or manifest.get("synthetic_data"):
        return ManifestDecision(False, "SYNTHETIC_MODEL_QUARANTINED", "synthetic_data", manifest)
    stage = str(manifest.get("deployment_stage") or "").strip().upper()
    if stage in {"RESEARCH_ONLY", "QUARANTINED", "REJECTED", "ARCHIVED"}:
        return ManifestDecision(False, "MODEL_QUARANTINED", str(manifest.get("rejection_reason", "stage")), manifest)
    if require_inference_approval and manifest.get("approved_for_inference") is not True:
        return ManifestDecision(False, "INFERENCE_NOT_APPROVED", "explicit approval missing or false", manifest)
    if require_order_approval and manifest.get("approved_for_order_entry") is not True:
        return ManifestDecision(False, "ORDER_ENTRY_NOT_APPROVED", "explicit approval missing or false", manifest)

    expected_hash = manifest.get("weights_sha256") or manifest.get("artifact_sha256") or manifest.get("sha256")
    if not expected_hash:
        return ManifestDecision(False, "ARTIFACT_HASH_MISSING", "no model hash", manifest)
    try:
        actual_hash = sha256_file(model)
    except OSError as exc:
        return ManifestDecision(False, "ARTIFACT_READ_ERROR", type(exc).__name__, manifest)
    if not _safe_sha256_match(actual_hash, expected_hash):
        return ManifestDecision(False, "ARTIFACT_HASH_MISMATCH", actual_hash, manifest)
    return ManifestDecision(True, "APPROVED", "manifest and artifact verified", manifest)


_P672_GOV_GATE_GUARD = True


def _strict_gate_float(raw: Any, default: float) -> float:
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise TypeError("boolean metric not allowed")
    return float(raw)


def _is_truthy_live_flag(raw: Any) -> bool:
    if raw is True:
        return True
    if isinstance(raw, str):
        return raw.strip().lower() in {"true", "1", "yes", "on"}
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return math.isfinite(float(raw)) and float(raw) != 0.0
    return False


def validate_multi_sleeve_promotion_gate(
    metrics: dict[str, Any],
    *,
    min_sharpe_2x: float = 0.60,
    max_cscv_pbo: float = 0.25,
    max_abs_corr: float = 0.25,
    min_dsr: float = 0.50,
    require_testnet_only: bool = True,
) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(metrics, dict):
        return {
            "approved": False,
            "mode": "SHADOW_ONLY",
            "live_order_entry_approved": False,
            "reasons": ["INVALID_METRICS_PAYLOAD"],
        }
    try:
        min_sh2_f = _strict_gate_float(min_sharpe_2x, 0.60)
        max_pbo_f = _strict_gate_float(max_cscv_pbo, 0.25)
        max_corr_f = _strict_gate_float(max_abs_corr, 0.25)
        min_dsr_f = _strict_gate_float(min_dsr, 0.50)
    except (TypeError, ValueError, OverflowError):
        return {
            "approved": False,
            "mode": "SHADOW_ONLY",
            "live_order_entry_approved": False,
            "reasons": ["INVALID_GATE_THRESHOLDS"],
        }
    if not all(math.isfinite(x) for x in (min_sh2_f, max_pbo_f, max_corr_f, min_dsr_f)):
        return {
            "approved": False,
            "mode": "SHADOW_ONLY",
            "live_order_entry_approved": False,
            "reasons": ["INVALID_GATE_THRESHOLDS"],
        }
    try:
        sh2 = _strict_gate_float(metrics.get("sharpe_2x"), 0.0)
        pbo = _strict_gate_float(metrics.get("cscv_pbo"), 1.0)
        corr = abs(_strict_gate_float(metrics.get("corr_vs_trend"), 1.0))
        raw_dsr = metrics.get("dsr_2x") if metrics.get("dsr_2x") is not None else metrics.get("dsr")
        dsr = _strict_gate_float(raw_dsr, 0.0)
    except (TypeError, ValueError, OverflowError):
        return {
            "approved": False,
            "mode": "SHADOW_ONLY",
            "live_order_entry_approved": False,
            "reasons": ["NON_NUMERIC_METRICS"],
        }
    if not (math.isfinite(sh2) and sh2 > min_sh2_f):
        reasons.append(f"SHARPE_2X_LOW({sh2:.3f}<={min_sh2_f:.2f})")
    if not (math.isfinite(pbo) and 0.0 <= pbo < max_pbo_f):
        reasons.append(f"CSCV_PBO_HIGH({pbo:.3f}>={max_pbo_f:.2f})")
    if not (math.isfinite(corr) and corr < max_corr_f):
        reasons.append(f"CORR_TOO_HIGH({corr:.3f}>={max_corr_f:.2f})")
    if not (math.isfinite(dsr) and dsr > min_dsr_f):
        reasons.append(f"DSR_LOW({dsr:.3f}<={min_dsr_f:.2f})")
    if require_testnet_only and _is_truthy_live_flag(metrics.get("live_order_entry_approved")):
        reasons.append("LIVE_ORDER_ENTRY_MUST_REMAIN_FALSE")
    approved = len(reasons) == 0
    return {
        "approved": approved,
        "mode": "BINANCE_TESTNET_PAPER_ONLY" if approved else "SHADOW_ONLY",
        "live_order_entry_approved": False,
        "reasons": reasons,
    }
