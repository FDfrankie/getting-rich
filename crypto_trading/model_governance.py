"""Backward-compatible re-export shim for unified `model_governance`."""
from __future__ import annotations

from model_governance.governance import (
    MANIFEST_ALIASES,
    ManifestDecision,
    normalize_manifest_fields,
    resolve_manifest_path,
    sha256_file,
    validate_model_manifest,
)

__all__ = [
    "MANIFEST_ALIASES",
    "ManifestDecision",
    "normalize_manifest_fields",
    "resolve_manifest_path",
    "sha256_file",
    "validate_model_manifest",
]
