#!/usr/bin/env python3
"""P107 Post-Bundle Delta Patch (Zero-BOM, Pure LF, Idempotent).

Run AFTER `python -B scripts/apply_p107_final_patch.py` to close the 3 remaining gaps
not covered by p107_final_zero_bug_convergence_bundle.zip:
  1. crypto_trading/meta_labeling.py: verify manifest weights_sha256 before joblib.load()
  2. worldquant_brain/auth_session.py: utf-8-sig BOM-tolerant read for cookies & auth state
  3. worldquant_brain/reserve_retest_engine.py: residualize regression_proj (rank(ea) - regression_proj(...))
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path


def _patch(path: Path, name: str, old: str, new: str, marker: str) -> tuple[str, str]:
    if not path.exists():
        return ("SKIP_MISSING", f"{path} :: {name}")
    text = path.read_bytes().decode("utf-8-sig").replace("\r\n", "\n")
    if marker in text:
        return ("ALREADY_PATCHED", f"{path} :: {name}")
    if old not in text:
        return ("MISMATCH", f"{path} :: {name}")
    updated = text.replace(old, new, 1)
    ast.parse(updated, filename=str(path))
    path.write_bytes(updated.encode("utf-8"))
    return ("APPLIED", f"{path} :: {name}")


def main(root_dir: str | None = None) -> int:
    root = Path(root_dir).resolve() if root_dir else Path(__file__).resolve().parent.parent
    patches = [
        (
            root / "crypto_trading/meta_labeling.py",
            "verify_sha256_before_joblib_load",
            """                import joblib
                model = joblib.load(w_path)
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(features_df[req_cols].fillna(0.0))[:, 1]
                    return pd.Series(np.clip(probs, 0.0, 1.0), index=features_df.index, dtype=float)
        except Exception:
            pass""",
            """                expected_sha = str(m_info.get("weights_sha256") or m_info.get("sha256") or "").strip().lower()
                actual_sha = hashlib.sha256(w_path.read_bytes()).hexdigest().lower()
                if not expected_sha or expected_sha != actual_sha:
                    raise ValueError(f"Model weight SHA-256 mismatch for {w_path.name}")
                import joblib
                model = joblib.load(w_path)
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(features_df[req_cols].fillna(0.0))[:, 1]
                    return pd.Series(np.clip(probs, 0.0, 1.0), index=features_df.index, dtype=float)
        except Exception as _ml_exc:
            import logging as _ml_log
            _ml_log.getLogger(__name__).warning("meta_labeling joblib load rejected/fallback: %s", _ml_exc)""",
            'expected_sha = str(m_info.get("weights_sha256")',
        ),
        (
            root / "worldquant_brain/auth_session.py",
            "bom_tolerant_cookie_read",
            'data = json.loads(cpath.read_text(encoding="utf-8"))',
            'data = json.loads(cpath.read_text(encoding="utf-8-sig"))',
            'cpath.read_text(encoding="utf-8-sig")',
        ),
        (
            root / "worldquant_brain/auth_session.py",
            "bom_tolerant_auth_state_read",
            'obj = json.loads(state_path.read_text(encoding="utf-8"))',
            'obj = json.loads(state_path.read_text(encoding="utf-8-sig"))',
            'state_path.read_text(encoding="utf-8-sig")',
        ),
        (
            root / "worldquant_brain/reserve_retest_engine.py",
            "residual_regression_proj",
            'f"group_neutralize(regression_proj(rank({ea}), rank({eb})), industry)"',
            'f"group_neutralize(rank({ea}) - regression_proj(rank({ea}), rank({eb})), industry)"',
            'rank({ea}) - regression_proj(rank({ea}), rank({eb}))',
        ),
    ]
    counts = {"APPLIED": 0, "ALREADY_PATCHED": 0, "SKIP_MISSING": 0, "MISMATCH": 0}
    for p, name, old, new, marker in patches:
        st, msg = _patch(p, name, old, new, marker)
        counts[st] += 1
        print(f"[{st}] {msg}")
    print("SUMMARY:", counts)
    return 1 if counts["MISMATCH"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else None))
