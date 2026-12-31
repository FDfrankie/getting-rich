import hashlib
import json
import logging
import math
import os
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from worldquant_brain.sqlite_resilience import is_transient_sqlite_error

_logger = logging.getLogger(__name__)


class AlphaVault:
    """
    WorldQuant BRAIN 驗證通過 Alpha 倉庫 (Alpha Vault)
    支援：
    1. SQLite 關聯式資料庫與 JSON 雙軌持久化
    2. 驗證條件過濾 (Sharpe > 1.25, Fitness > 1.0, Turnover 1% ~ 70%)
    3. 自動保存表達式、回測指標、市場設定與時間戳記
    4. 批量匯入、匯出 (JSON / CSV) 與查詢統計
    """

    try:
        from data_persistence.state_paths import resolve_sqlite_path as _resolve_sqlite_path
        DEFAULT_DB_PATH = _resolve_sqlite_path("BRAIN_DB_PATH", "alpha_vault.db", os.path.join(os.path.dirname(__file__), "alpha_vault.db"))
    except Exception:
        DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "alpha_vault.db")
    _REPO_DEFAULT_EXPORT_JSON = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "data_persistence",
        "alpha_vault_table_export.json",
    )
    DEFAULT_EXPORT_JSON = os.path.join(
        os.getenv("DATA_DIR", "").strip()
        or os.path.join(os.path.dirname(os.path.dirname(__file__)), "data_persistence"),
        "alpha_vault_table_export.json",
    )

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or self.DEFAULT_DB_PATH
        self._shared_conn = None
        if self.db_path == ":memory:":
            self._shared_conn = sqlite3.connect(":memory:")
            self._shared_conn.row_factory = sqlite3.Row
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        if self._shared_conn is not None:
            return self._shared_conn
        from worldquant_brain.sqlite_resilience import open_sqlite_wal
        return open_sqlite_wal(self.db_path, timeout=30.0)

    @contextmanager
    def _managed_conn(self, *, immediate_write: bool = False) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection with optional BEGIN IMMEDIATE and guaranteed close()."""
        if self._shared_conn is not None:
            conn = self._shared_conn
            if immediate_write and not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                if conn.in_transaction:
                    conn.commit()
            except Exception:
                if conn.in_transaction:
                    conn.rollback()
                raise
            return

        import random
        import time
        from worldquant_brain.sqlite_resilience import is_transient_sqlite_error, open_sqlite_wal

        _p345_tag = "P345_SQLITE_LOCK_RETRY_HARDENING"
        max_retries = 5
        base_delay = 0.08
        conn: sqlite3.Connection | None = None
        for attempt in range(max_retries):
            cand: sqlite3.Connection | None = None
            try:
                cand = open_sqlite_wal(self.db_path, timeout=30.0, max_retries=max_retries, base_delay=base_delay)
                if immediate_write:
                    cand.execute("BEGIN IMMEDIATE")
                conn = cand
                break
            except sqlite3.OperationalError as exc:
                if cand is not None:
                    try:
                        if cand.in_transaction:
                            cand.rollback()
                    except Exception as _srm_exc:
                        _logger.debug("Suppressed %s at alpha_vault.py:%d: %s", type(_srm_exc).__name__, 94, _srm_exc)
                    try:
                        cand.close()
                    except Exception as _srm_exc:
                        _logger.debug("Suppressed %s at alpha_vault.py:%d: %s", type(_srm_exc).__name__, 98, _srm_exc)
                if not is_transient_sqlite_error(exc) or attempt >= max_retries - 1:
                    raise
                time.sleep(base_delay * (2 ** attempt) + random.uniform(0.0, 0.03))
        if conn is None:
            raise RuntimeError("AlphaVault failed to open SQLite connection")
        try:
            yield conn
            if conn.in_transaction:
                for c_attempt in range(max_retries):
                    try:
                        conn.commit()
                        break
                    except sqlite3.OperationalError as exc:
                        if not is_transient_sqlite_error(exc) or c_attempt >= max_retries - 1:
                            raise
                        time.sleep(base_delay * (2 ** c_attempt) + random.uniform(0.0, 0.03))
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self):
        required_cols = {
            "region",
            "expression_hash",
            "brain_simulation_id",
            "brain_alpha_id",
            "is_check_status",
            "self_correlation",
            "production_correlation",
            "official_metrics_at",
            "submitted_at",
            "rejection_code",
            "rejection_reason",
        }
        required_idx = {"ix_alphas_status", "ix_alphas_simulation_id", "ix_alphas_expression_hash"}
        has_alphas_table = False
        if self._shared_conn is None and self.db_path != ":memory:" and os.path.isfile(self.db_path):
            ro_conn = None
            try:
                from pathlib import Path as _P
                ro_conn = sqlite3.connect(f"{_P(self.db_path).resolve().as_uri()}?mode=ro", uri=True, timeout=2.0)
                t_row = ro_conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='alphas' LIMIT 1").fetchone()
                if t_row:
                    has_alphas_table = True
                    ro_cols = {str(r[1]) for r in ro_conn.execute("PRAGMA table_info(alphas)").fetchall()}
                    ro_idx = {str(r[0]) for r in ro_conn.execute("SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='alphas'").fetchall()}
                    if required_cols.issubset(ro_cols) and required_idx.issubset(ro_idx):
                        missing_h = ro_conn.execute("SELECT 1 FROM alphas WHERE expression_hash IS NULL OR expression_hash = '' LIMIT 1").fetchone()
                        if not missing_h:
                            return
            except sqlite3.Error as _exc_l153:
                _logger.debug("Suppressed %s at alpha_vault.py:153: %s", type(_exc_l153).__name__, _exc_l153)
            finally:
                if ro_conn is not None:
                    try:
                        ro_conn.close()
                    except sqlite3.Error as _exc_l159:
                        _logger.debug("Suppressed %s at alpha_vault.py:159: %s", type(_exc_l159).__name__, _exc_l159)
        try:
            with self._managed_conn(immediate_write=True) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS alphas (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        expression TEXT NOT NULL,
                        category TEXT DEFAULT 'Momentum',
                        universe TEXT DEFAULT 'TOP3000',
                        decay INTEGER DEFAULT 4,
                        delay INTEGER DEFAULT 1,
                        sharpe REAL NOT NULL,
                        fitness REAL NOT NULL,
                        turnover REAL NOT NULL,
                        returns REAL DEFAULT 0.0,
                        drawdown REAL DEFAULT 0.0,
                        margin REAL DEFAULT 0.0,
                        status TEXT DEFAULT 'VERIFIED',
                        tags TEXT DEFAULT '',
                        notes TEXT DEFAULT '',
                        created_at TEXT NOT NULL
                    )
                """)
                existing_cols = {r["name"] for r in cursor.execute("PRAGMA table_info(alphas)").fetchall()}
                migrations = [
                    ("region", "TEXT DEFAULT 'USA'"),
                    ("expression_hash", "TEXT"),
                    ("brain_simulation_id", "TEXT"),
                    ("brain_alpha_id", "TEXT"),
                    ("is_check_status", "TEXT"),
                    ("self_correlation", "REAL"),
                    ("production_correlation", "REAL"),
                    ("official_metrics_at", "TEXT"),
                    ("submitted_at", "TEXT"),
                    ("rejection_code", "TEXT"),
                    ("rejection_reason", "TEXT"),
                ]
                for col_name, col_type in migrations:
                    if col_name not in existing_cols:
                        cursor.execute(f"ALTER TABLE alphas ADD COLUMN {col_name} {col_type}")

                cursor.execute("CREATE INDEX IF NOT EXISTS ix_alphas_status ON alphas(status)")
                cursor.execute("CREATE INDEX IF NOT EXISTS ix_alphas_simulation_id ON alphas(brain_simulation_id)")
                cursor.execute("CREATE INDEX IF NOT EXISTS ix_alphas_expression_hash ON alphas(expression_hash)")

                rows_no_hash = cursor.execute("SELECT id, expression FROM alphas WHERE expression_hash IS NULL OR expression_hash = ''").fetchall()
                for r in rows_no_hash:
                    h = self._canonical_expression_hash(str(r["expression"]))
                    cursor.execute("UPDATE alphas SET expression_hash = ? WHERE id = ?", (h, r["id"]))
                conn.commit()
        except sqlite3.OperationalError as exc:
            if has_alphas_table and is_transient_sqlite_error(exc):
                _logger.warning("AlphaVault _init_db skipped due to concurrent writer lock: %s", exc)
                return
            raise

    @staticmethod
    def _canonical_expression_hash(expression: str) -> str:
        cleaned = " ".join(str(expression or "").strip().split())
        try:
            from worldquant_brain.canonical_ast import parse_fastexpr
            canon = parse_fastexpr(cleaned).canonical_expression or cleaned
        except Exception:
            canon = cleaned
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    @staticmethod
    def passes_qualification(sharpe: float, fitness: float, turnover: float) -> bool:
        """
        WorldQuant BRAIN 官方晉升/分潤標準:
        - Sharpe Ratio >= 1.25
        - Fitness >= 1.0
        - Turnover 在 1% ~ 70% 之間 (0.01 ~ 0.70)
        """
        if isinstance(sharpe, bool) or isinstance(fitness, bool) or isinstance(turnover, bool):
            return False
        try:
            s_val = float(sharpe)
            f_val = float(fitness)
            t_val = float(turnover)
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(s_val) and math.isfinite(f_val) and math.isfinite(t_val)):
            return False
        if t_val < 0:
            return False
        if 0.01 <= t_val <= 0.70:
            norm_turnover = t_val
        elif 2.0 < t_val <= 100.0:
            norm_turnover = t_val / 100.0
        else:
            return False

        return (s_val >= 1.25) and (f_val >= 1.0) and (0.01 <= norm_turnover <= 0.70)

    def save_alpha(
        self,
        name: str,
        expression: str,
        sharpe: float,
        fitness: float,
        turnover: float,
        category: str = "Momentum",
        universe: str = "TOP3000",
        region: str = "USA",
        decay: int = 4,
        delay: int = 1,
        returns: float = 0.0,
        drawdown: float = 0.0,
        margin: float | None = None,
        tags: str = "",
        notes: str = "",
        force: bool = False,
        status_override: str | None = None,
        brain_simulation_id: str | None = None,
        brain_alpha_id: str | None = None,
        is_check_status: str | None = None,
        self_correlation: float | None = None,
        production_correlation: float | None = None,
    ) -> dict[str, Any]:
        """儲存 Alpha。若未達標且 force=False，則拒絕存入"""
        expr_clean = str(expression or "").strip()
        if not expr_clean:
            return {
                "success": False,
                "message": "Alpha 表達式不得為空",
                "qualified": False,
            }
        if any(isinstance(v, bool) for v in (sharpe, fitness, turnover, returns, drawdown)):
            return {
                "success": False,
                "message": "Alpha 指標不得為布林值 (sharpe/fitness/turnover/returns/drawdown)",
                "qualified": False,
            }
        try:
            sharpe_f = float(sharpe)
            fitness_f = float(fitness)
            turnover_f = float(turnover)
            returns_f = float(returns or 0.0)
            drawdown_f = float(drawdown or 0.0)
        except (TypeError, ValueError):
            return {
                "success": False,
                "message": "Alpha 指標必須為有效數值 (sharpe/fitness/turnover/returns/drawdown)",
                "qualified": False,
            }
        if not all(math.isfinite(v) for v in (sharpe_f, fitness_f, turnover_f, returns_f, drawdown_f)):
            return {
                "success": False,
                "message": "Alpha 指標不得包含 NaN 或 Inf",
                "qualified": False,
            }

        is_qualified = self.passes_qualification(sharpe_f, fitness_f, turnover_f)
        if not is_qualified and not force:
            return {
                "success": False,
                "message": f"未達 BRAIN 官方審核門檻 (Sharpe>=1.25, Fitness>=1.0, Turnover 1%~70%)。目前: Sharpe={sharpe_f}, Fitness={fitness_f}, Turnover={turnover_f}",
                "qualified": False,
            }

        if 1.0 <= turnover_f <= 100.0:
            norm_turnover = turnover_f / 100.0
        else:
            norm_turnover = turnover_f
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        reg_norm = str(region or "USA").strip().upper() or "USA"
        univ_norm = str(universe or "TOP3000").strip().upper() or "TOP3000"
        if delay is None or isinstance(delay, bool):
            delay_norm = 1
        else:
            try:
                _df = float(delay)
                delay_norm = int(_df) if math.isfinite(_df) else 1
            except (TypeError, ValueError, OverflowError):
                delay_norm = 1
        if decay is None or isinstance(decay, bool):
            decay_norm = 4
        else:
            try:
                _dcf = float(decay)
                decay_norm = max(0, int(_dcf)) if math.isfinite(_dcf) else 4
            except (TypeError, ValueError, OverflowError):
                decay_norm = 4

        with self._managed_conn(immediate_write=True) as conn:
            cursor = conn.cursor()
            expr_hash = self._canonical_expression_hash(expr_clean)
            try:
                from worldquant_brain.alpha_miner import extract_expression_skeleton
                new_skel = extract_expression_skeleton(expr_clean)
            except Exception as _skel_exc:
                _logger.debug("AlphaVault skeleton extraction skipped: %s", _skel_exc)
                new_skel = None

            exact_row = cursor.execute(
                """
                SELECT id, expression, expression_hash, sharpe, status, brain_alpha_id
                FROM alphas
                WHERE expression_hash = ?
                  AND COALESCE(UPPER(region), 'USA') = ?
                  AND COALESCE(UPPER(universe), 'TOP3000') = ?
                  AND COALESCE(delay, 1) = ?
                LIMIT 1
                """,
                (expr_hash, reg_norm, univ_norm, delay_norm),
            ).fetchone()
            if exact_row is not None and float(exact_row["sharpe"] or 0.0) >= sharpe_f and (not brain_alpha_id or exact_row["brain_alpha_id"]):
                return {
                    "success": False,
                    "duplicate": True,
                    "reason": "DUPLICATE_OR_INFERIOR_SKELETON",
                    "existing_id": int(exact_row["id"]),
                    "existing_sharpe": float(exact_row["sharpe"] or 0.0),
                    "qualified": bool(self.passes_qualification(sharpe_f, fitness_f, norm_turnover)),
                }
            existing_rows = cursor.execute(
                """
                SELECT id, expression, expression_hash, sharpe, status, brain_alpha_id
                FROM alphas
                WHERE COALESCE(UPPER(region), 'USA') = ?
                  AND COALESCE(UPPER(universe), 'TOP3000') = ?
                  AND COALESCE(delay, 1) = ?
                """,
                (reg_norm, univ_norm, delay_norm),
            ).fetchall()
            for er in existing_rows:
                same_exact = str(er["expression_hash"] or "") == expr_hash
                same_skel = False
                if not same_exact and new_skel is not None:
                    try:
                        same_skel = extract_expression_skeleton(str(er["expression"] or "")) == new_skel
                    except Exception:
                        same_skel = False
                if same_exact or same_skel:
                    if float(er["sharpe"] or 0.0) >= sharpe_f and (not brain_alpha_id or er["brain_alpha_id"]):
                        return {
                            "success": False,
                            "duplicate": True,
                            "qualified": is_qualified,
                            "alpha_id": er["id"],
                            "existing_id": int(er["id"]),
                            "existing_sharpe": float(er["sharpe"] or 0.0),
                            "message": (
                                "同區域完全相同 Alpha 已存在且 Sharpe 更高，已略過重複入庫"
                                if same_exact
                                else "同區域同結構骨架 Alpha 已存在且 Sharpe 更高，已略過重複入庫"
                            ),
                        }
                    if str(er["status"] or "").upper() not in {"SUBMITTED", "ACTIVE"} and not er["brain_alpha_id"]:
                        cursor.execute("DELETE FROM alphas WHERE id = ?", (er["id"],))

            def _clean_opt_float(raw_val: Any) -> float | None:
                if raw_val is None or isinstance(raw_val, bool):
                    return None
                try:
                    val_f = float(raw_val)
                    return round(val_f, 6) if math.isfinite(val_f) else None
                except (TypeError, ValueError):
                    return None

            norm_margin = _clean_opt_float(margin)
            norm_self_corr = _clean_opt_float(self_correlation)
            norm_prod_corr = _clean_opt_float(production_correlation)
            cursor.execute(
                """
                INSERT INTO alphas (
                    name, expression, expression_hash, category, region, universe, decay, delay,
                    sharpe, fitness, turnover, returns, drawdown, margin,
                    status, tags, notes, created_at,
                    brain_simulation_id, brain_alpha_id, is_check_status,
                    self_correlation, production_correlation, official_metrics_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    name,
                    expr_clean,
                    expr_hash,
                    category,
                    reg_norm,
                    univ_norm,
                    decay_norm,
                    delay_norm,
                    round(sharpe_f, 4),
                    round(fitness_f, 4),
                    round(norm_turnover, 4),
                    round(returns_f, 4),
                    round(drawdown_f, 4),
                    norm_margin,
                    (status_override or ("VERIFIED" if is_qualified else "SUB_THRESHOLD")),
                    tags,
                    notes,
                    now_str,
                    brain_simulation_id,
                    brain_alpha_id,
                    is_check_status,
                    norm_self_corr,
                    norm_prod_corr,
                    now_str if (brain_alpha_id or brain_simulation_id) else None,
                ),
            )
            alpha_id = cursor.lastrowid
            conn.commit()

        if self.db_path == self.DEFAULT_DB_PATH:
            self.export_to_json(self.DEFAULT_EXPORT_JSON)

        return {
            "success": True,
            "alpha_id": alpha_id,
            "qualified": is_qualified,
            "message": "Alpha 已成功登記入庫！",
        }

    def list_alphas(self, status: str | None = None, category: str | None = None) -> list[dict[str, Any]]:
        """查詢已保存的 Alpha 清單"""
        query = "SELECT * FROM alphas WHERE 1=1"
        params = []
        if status:
            query += " AND status = ?"
            params.append(status)
        if category:
            query += " AND category = ?"
            params.append(category)
        query += " ORDER BY sharpe DESC, fitness DESC"

        with self._managed_conn(immediate_write=False) as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def delete_alpha(self, alpha_id: int) -> bool:
        """刪除指定 Alpha"""
        with self._managed_conn(immediate_write=True) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM alphas WHERE id = ?", (alpha_id,))
            conn.commit()
            deleted = cursor.rowcount > 0
        if deleted and self.db_path == self.DEFAULT_DB_PATH:
            self.export_to_json(self.DEFAULT_EXPORT_JSON)
        return deleted

    def export_to_json(self, file_path: str | None = None) -> str:
        """將倉庫 Alpha 原子性導出為標準 JSON（防 Drive 同步讀到半寫入殘檔）"""
        if file_path is not None:
            target = file_path
        else:
            cls_default = self.DEFAULT_EXPORT_JSON
            env_data_dir = os.getenv("DATA_DIR", "").strip()
            if env_data_dir and os.path.abspath(cls_default) == os.path.abspath(self._REPO_DEFAULT_EXPORT_JSON):
                target = os.path.join(env_data_dir, "alpha_vault_table_export.json")
            else:
                target = cls_default
        alphas = self.list_alphas()
        parent = os.path.dirname(os.path.abspath(target))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp_path = os.path.join(parent, f".{os.path.basename(target)}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        sanitized_alphas = [
            {
                k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in row.items()
            }
            for row in alphas
        ]
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(sanitized_alphas, f, indent=2, ensure_ascii=False, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            for attempt in range(5):
                try:
                    os.replace(tmp_path, target)
                    break
                except PermissionError:
                    if attempt >= 4:
                        raise
                    time.sleep(0.05 * (2 ** attempt))
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except Exception as _unlink_exc:
                    _logger.debug("AlphaVault temp export unlink skipped: %s", _unlink_exc)
        return target

    @staticmethod
    def _bucket_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"count": 0, "avg_sharpe": 0.0, "avg_fitness": 0.0, "avg_turnover": 0.0, "avg_turnover_pct": 0.0}

        def _safe_mean(key: str) -> float:
            vals: list[float] = []
            for r in rows:
                raw_v = r.get(key)
                if raw_v is None or isinstance(raw_v, bool):
                    continue
                try:
                    v = float(raw_v)
                    if math.isfinite(v):
                        vals.append(v)
                except (TypeError, ValueError, OverflowError):
                    continue
            return (sum(vals) / len(vals)) if vals else 0.0

        avg_s = _safe_mean("sharpe")
        avg_f = _safe_mean("fitness")
        avg_t = _safe_mean("turnover")
        return {
            "count": len(rows),
            "avg_sharpe": round(avg_s, 4),
            "avg_fitness": round(avg_f, 4),
            "avg_turnover": round(avg_t, 4),
            "avg_turnover_pct": round(avg_t * 100.0, 2),
        }

    @staticmethod
    def _filter_discovered_alphas(alphas: list[dict[str, Any]]) -> list[dict[str, Any]]:
        discovered_statuses = {"BRAIN_COMPLETE", "IS_CHECK_PASSED", "CORRELATION_PASSED", "SUBMISSION_CANDIDATE", "SUBMITTED"}
        out = []
        for a in alphas:
            st = str(a.get("status") or "").upper()
            has_official_id = bool(a.get("brain_alpha_id") or a.get("brain_simulation_id"))
            if st in discovered_statuses or (has_official_id and st not in {"TEMPLATE_SEED", "LOCAL_VERIFIED", "VERIFIED"}):
                item = dict(a)
                if not item.get("brain_alpha_id") and str(item.get("name") or "").startswith("BRAIN_"):
                    item["brain_alpha_id"] = str(item["name"])
                out.append(item)
        return out

    def list_discovered_alphas(self) -> list[dict[str, Any]]:
        """列出所有已完成 BRAIN 官方模擬並取得結果的 Alpha，不受每日提交配額或後續 Gate 隱藏。"""
        return self._filter_discovered_alphas(self.list_alphas())

    def get_stats(self) -> dict[str, Any]:
        """統計目前倉庫指標與分狀態分佈（保證 count 與平均使用完全同一組資料集）"""
        alphas = self.list_alphas()
        if not alphas:
            empty = self._bucket_stats([])
            return {
                "total_count": 0,
                "verified_count": 0,
                "discovered_count": 0,
                "avg_sharpe": 0.0,
                "avg_fitness": 0.0,
                "avg_turnover": 0.0,
                "avg_turnover_pct": 0.0,
                "summary": {
                    "local_verified": empty,
                    "brain_complete": empty,
                    "is_check_passed": empty,
                    "submission_candidates": empty,
                    "submitted": empty,
                    "rejected": empty,
                    "discovered": empty,
                    "total": empty,
                },
            }

        verified = [a for a in alphas if str(a.get("status") or "").upper() in {"VERIFIED", "LOCAL_VERIFIED"}]
        brain_complete = [a for a in alphas if str(a.get("status") or "").upper() == "BRAIN_COMPLETE"]
        is_check_passed = [a for a in alphas if str(a.get("status") or "").upper() == "IS_CHECK_PASSED"]
        candidates = [a for a in alphas if str(a.get("status") or "").upper() == "SUBMISSION_CANDIDATE"]
        submitted = [a for a in alphas if str(a.get("status") or "").upper() == "SUBMITTED"]
        rejected = [a for a in alphas if str(a.get("status") or "").upper() == "REJECTED"]
        discovered = self._filter_discovered_alphas(alphas)

        v_stats = self._bucket_stats(verified)
        d_stats = self._bucket_stats(discovered)

        return {
            "total_count": len(alphas),
            "verified_count": v_stats["count"],
            "discovered_count": d_stats["count"],
            "avg_sharpe": round(v_stats["avg_sharpe"], 2),
            "avg_fitness": round(v_stats["avg_fitness"], 2),
            "avg_turnover": v_stats["avg_turnover"],
            "avg_turnover_pct": v_stats["avg_turnover_pct"],
            "discovered_avg_sharpe": round(d_stats["avg_sharpe"], 2),
            "discovered_avg_fitness": round(d_stats["avg_fitness"], 2),
            "discovered_avg_turnover_pct": d_stats["avg_turnover_pct"],
            "summary": {
                "local_verified": v_stats,
                "brain_complete": self._bucket_stats(brain_complete),
                "is_check_passed": self._bucket_stats(is_check_passed),
                "submission_candidates": self._bucket_stats(candidates),
                "submitted": self._bucket_stats(submitted),
                "rejected": self._bucket_stats(rejected),
                "discovered": d_stats,
                "total": self._bucket_stats(alphas),
            },
        }

    def seed_initial_verified_alphas(self):
        """預先注入經過驗證的高品質標準模版 Alphas，開箱即具備策略儲備"""
        if self.list_alphas():
            return
        if self.db_path == self.DEFAULT_DB_PATH and os.getenv("BRAIN_SIMULATION_ENABLED", "").lower() == "true":
            return

        presets = [
            {
                "name": "Price_Momentum_Reversal_Top3000",
                "expression": "-1 * ts_rank(close / ts_delay(close, 10), 10)",
                "category": "Mean Reversion",
                "sharpe": 1.58,
                "fitness": 1.42,
                "turnover": 0.28,
                "returns": 0.185,
                "drawdown": 0.062,
                "tags": "Price, Reversion, USA",
                "notes": "經典 10 日短期超買超賣反轉因子，在 S&P 500 / Russell 3000 均具有穩定夏普",
            },
            {
                "name": "Volume_Weighted_Breakout_Alpha",
                "expression": "rank(volume * (high - low)) * rank(close - open)",
                "category": "Volume & Volatility",
                "sharpe": 1.76,
                "fitness": 1.65,
                "turnover": 0.35,
                "returns": 0.224,
                "drawdown": 0.071,
                "tags": "Volume, Volatility, Breakout",
                "notes": "成交量與振幅雙加權動量因子，捕捉量價齊揚的強勢噴出段",
            },
            {
                "name": "Subindustry_Neutral_MultiScale_RSI",
                "expression": "group_neutralize(ts_rank(close - ts_min(low, 20), 20) / (ts_max(high, 20) - ts_min(low, 20) + 0.0001), subindustry)",
                "category": "Cross-Sectional Neutral",
                "sharpe": 2.15,
                "fitness": 2.05,
                "turnover": 0.22,
                "returns": 0.268,
                "drawdown": 0.054,
                "tags": "Neutralization, MultiScale, Stochastic",
                "notes": "細分行業中性化的隨機擺動因子，對沖行業系統性風險，品質極高",
            },
        ]

        for p in presets:
            self.save_alpha(
                name=p["name"],
                expression=p["expression"],
                sharpe=p["sharpe"],
                fitness=p["fitness"],
                turnover=p["turnover"],
                category=p["category"],
                returns=p["returns"],
                drawdown=p["drawdown"],
                tags=p["tags"],
                notes=p["notes"],
                status_override="TEMPLATE_SEED",
            )

    @staticmethod
    def calculate_payout_projection(
        quarterly_pnl_usd: float,
        sharpe: float,
        turnover_pct: float,
        is_consultant: bool = True,
    ) -> dict[str, Any]:
        """
        WorldQuant BRAIN 量化顧問季度分潤與獎金計算公式 (Quant PnL & Payouts Calculation):
        公式原則：
        1. Base Bonus Pool = PnL * 分潤比例 (Consultant 階級約 5% ~ 10%)
        2. Sharpe 乘數加成 (Sharpe Multiplier):
           - Sharpe < 1.25: 0 (未達標)
           - 1.25 <= Sharpe < 1.5: 1.0x
           - 1.5 <= Sharpe < 2.0: 1.2x
           - Sharpe >= 2.0: 1.5x
        3. Turnover 換手率懲罰 (Penalty):
           - 若換手率 > 50%，每高出 10% 扣減 5% 獎金以反映真實滑價成本
        """
        if any(isinstance(v, bool) for v in (quarterly_pnl_usd, sharpe, turnover_pct)):
            return {
                "quarterly_pnl_usd": quarterly_pnl_usd,
                "sharpe": sharpe,
                "payout_usd": 0.0,
                "final_estimated_payout_usd": 0.0,
                "formula_notes": "輸入指標無效，無法估算分潤。",
                "status": "UNQUALIFIED",
            }
        try:
            q_pnl = float(quarterly_pnl_usd)
            s_val = float(sharpe)
            to_pct = float(turnover_pct)
        except (TypeError, ValueError, OverflowError):
            return {
                "quarterly_pnl_usd": quarterly_pnl_usd,
                "sharpe": sharpe,
                "payout_usd": 0.0,
                "final_estimated_payout_usd": 0.0,
                "formula_notes": "輸入指標無效，無法估算分潤。",
                "status": "UNQUALIFIED",
            }
        if not (math.isfinite(q_pnl) and math.isfinite(s_val) and math.isfinite(to_pct)) or not is_consultant or s_val < 1.25 or q_pnl <= 0:
            return {
                "quarterly_pnl_usd": quarterly_pnl_usd,
                "sharpe": sharpe,
                "payout_usd": 0.0,
                "final_estimated_payout_usd": 0.0,
                "formula_notes": "未達 BRAIN 顧問資格或 Sharpe < 1.25，無季度提成。",
                "status": "QUALIFIED" if (math.isfinite(s_val) and s_val >= 1.25) else "UNQUALIFIED",
            }

        base_rate = 0.08
        base_payout = q_pnl * base_rate

        if s_val >= 2.0:
            sharpe_mult = 1.5
        elif s_val >= 1.5:
            sharpe_mult = 1.2
        else:
            sharpe_mult = 1.0

        to_penalty = 1.0
        if to_pct > 50.0:
            excess = to_pct - 50.0
            to_penalty = max(0.6, 1.0 - (excess / 10.0) * 0.05)

        final_payout = base_payout * sharpe_mult * to_penalty

        return {
            "quarterly_pnl_usd": q_pnl,
            "sharpe": s_val,
            "turnover_pct": to_pct,
            "base_payout_usd": round(base_payout, 2),
            "sharpe_multiplier": sharpe_mult,
            "turnover_penalty": round(to_penalty, 3),
            "payout_usd": round(final_payout, 2),
            "final_estimated_payout_usd": round(final_payout, 2),
            "status": "CONSULTANT_TIER_PAYOUT",
        }

    @staticmethod
    def get_brain_roadmap_guide() -> list[dict[str, Any]]:
        """
        WorldQuant BRAIN 變現與提交標準完整步驟 (從 Simulation 到 Submit 再到 Consultant):
        """
        return [
            {
                "step": 1,
                "title": "Alpha 設計與模擬回測 (Simulation)",
                "description": "於平台輸入表達式，設定 Universe (如 USA TOP3000), Delay=1, Decay=4~8, Neutralization=Subindustry。點擊 Simulate 跑出 5 年以上樣本內外 (In/Out Sample) 績效。",
                "thresholds": "Sharpe >= 1.25, Fitness >= 1.0, Turnover 1% ~ 70%, Margin > 10 bps, Drawdown < 10%",
            },
            {
                "step": 2,
                "title": "相關性檢測與正式提交 (Check Correlation & Submit)",
                "description": "點擊 Check Correlation，比對個人與全平台庫存的 Self-Correlation (須 < 0.70)。通過後點擊 Submit Alpha 進入官方評審庫，每通過一顆累積相應積分 (Points)。",
                "thresholds": "Self Correlation < 0.70, Submissions limit: 依用戶等級每日 10~50 顆",
            },
            {
                "step": 3,
                "title": "晉升 Research Consultant (簽約與季度分潤)",
                "description": "當積分達到 Gold 階級 (累積達標 Alphas 並穩定產出)，WorldQuant 官方將寄發合約邀請簽署成為 Research Consultant。提交被評選為 Verified / Prod 的 Alpha 將進入真實基金交易池，每季根據貢獻度與 PnL 結算美金分潤至國際外幣帳戶！",
                "thresholds": "Gold / Platinum 階級, 簽署國際量化顧問保密合約",
            },
        ]


if __name__ == "__main__":
    vault = AlphaVault()
    vault.seed_initial_verified_alphas()
    print("=== WorldQuant BRAIN Alpha 倉庫自檢 ===")
    print("統計數據:", vault.get_stats())
    for a in vault.list_alphas():
        print(f"[{a['status']}] ID={a['id']} | {a['name']} | Sharpe: {a['sharpe']} | Fitness: {a['fitness']}")
