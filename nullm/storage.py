"""SQLite persistence layer shared by the Tkinter desktop GUI and Rich CLI."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from evaluation.schema import Observation

from .config import AUDIT_MODE_TARGET_ORACLE, DEFAULT_DB_PATH, LEGACY_DB_PATH, get_default_db_path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AuditStorage:
    """Stores experiment metadata, engine states, raw Observations, stats, and logs in SQLite."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        resolved = Path(db_path) if db_path is not None else get_default_db_path()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(resolved)
        self._init_db()
        if db_path is None:
            self._migrate_legacy_db_if_needed()

    def _migrate_legacy_db_if_needed(self) -> None:
        """One-time migration from legacy repo-local nullm_desktop.db into OS local storage."""
        if not LEGACY_DB_PATH.exists() or str(LEGACY_DB_PATH) == self.db_path:
            return
        try:
            with self._connect() as dst:
                existing = dst.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
                if existing > 0:
                    return
                with sqlite3.connect(str(LEGACY_DB_PATH)) as src:
                    src.row_factory = sqlite3.Row
                    for table in ("settings", "experiments", "engine_results", "observations", "audit_logs"):
                        try:
                            rows = src.execute(f"SELECT * FROM {table}").fetchall()
                        except sqlite3.Error:
                            continue
                        if not rows:
                            continue
                        cols = [r for r in rows[0].keys() if not (table in ("observations", "audit_logs") and r == "id")]
                        placeholders = ",".join("?" for _ in cols)
                        col_sql = ",".join(cols)
                        dst.executemany(
                            f"INSERT OR IGNORE INTO {table} ({col_sql}) VALUES ({placeholders})",
                            [tuple(row[c] for c in cols) for row in rows],
                        )
        except Exception:
            pass

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_column(self, conn: sqlite3.Connection, table: str, column: str, col_def: str) -> None:
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    audit_mode TEXT NOT NULL DEFAULT 'target_oracle',
                    status TEXT NOT NULL,
                    models_json TEXT NOT NULL,
                    model_metadata_json TEXT NOT NULL DEFAULT '{}',
                    checkpoint_hashes_json TEXT NOT NULL DEFAULT '{}',
                    dataset_path TEXT NOT NULL,
                    dataset_info_json TEXT NOT NULL DEFAULT '{}',
                    engines_json TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    stats_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    error TEXT
                );

                CREATE TABLE IF NOT EXISTS engine_results (
                    experiment_id TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    model TEXT NOT NULL,
                    precision TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress REAL NOT NULL DEFAULT 0.0,
                    metrics_json TEXT NOT NULL,
                    sample_count INTEGER NOT NULL DEFAULT 0,
                    elapsed_seconds REAL,
                    error TEXT,
                    PRIMARY KEY (experiment_id, engine, model, precision)
                );

                CREATE TABLE IF NOT EXISTS observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT NOT NULL,
                    engine TEXT NOT NULL,
                    model TEXT NOT NULL,
                    precision TEXT NOT NULL,
                    patient_id TEXT NOT NULL,
                    grp TEXT NOT NULL,
                    field TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    value REAL NOT NULL,
                    budget REAL,
                    variant TEXT NOT NULL,
                    extra_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    level TEXT NOT NULL,
                    engine TEXT NOT NULL DEFAULT 'system',
                    message TEXT NOT NULL
                );
                """
            )
            # Safe forward migration if upgrading an earlier local DB
            self._ensure_column(conn, "experiments", "audit_mode", "TEXT NOT NULL DEFAULT 'target_oracle'")
            self._ensure_column(conn, "experiments", "model_metadata_json", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "experiments", "checkpoint_hashes_json", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "experiments", "dataset_info_json", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "experiments", "stats_json", "TEXT NOT NULL DEFAULT '{}'")
            self._ensure_column(conn, "audit_logs", "engine", "TEXT NOT NULL DEFAULT 'system'")

    def save_setting(self, key: str, value: Any) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at
                """,
                (key, json.dumps(value), utc_now()),
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._connect() as conn:
            row = conn.execute("SELECT value_json FROM settings WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value_json"]) if row else default

    def create_experiment(
        self,
        exp_id: str,
        name: str,
        audit_mode: str,
        models: List[Dict[str, Any]],
        dataset_path: str,
        engines: List[str],
        config: Dict[str, Any],
        model_metadata: Optional[Dict[str, Any]] = None,
        checkpoint_hashes: Optional[Dict[str, Any]] = None,
        dataset_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    id, name, audit_mode, status, models_json, model_metadata_json,
                    checkpoint_hashes_json, dataset_path, dataset_info_json,
                    engines_json, config_json, stats_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    name,
                    audit_mode or AUDIT_MODE_TARGET_ORACLE,
                    "created",
                    json.dumps(models),
                    json.dumps(model_metadata or {}),
                    json.dumps(checkpoint_hashes or {}),
                    dataset_path,
                    json.dumps(dataset_info or {}),
                    json.dumps(engines),
                    json.dumps(config),
                    "{}",
                    now,
                ),
            )
        return self.get_experiment(exp_id)  # type: ignore

    def update_experiment(self, exp_id: str, **fields: Any) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        vals = list(fields.values()) + [exp_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE experiments SET {cols} WHERE id = ?", vals)

    def save_experiment_stats(self, exp_id: str, stats: Dict[str, Any]) -> None:
        self.update_experiment(exp_id, stats_json=json.dumps(stats, default=str))

    def _hydrate_experiment(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["models"] = json.loads(d.pop("models_json"))
        d["model_metadata"] = json.loads(d.pop("model_metadata_json") or "{}")
        d["checkpoint_hashes"] = json.loads(d.pop("checkpoint_hashes_json") or "{}")
        d["dataset_info"] = json.loads(d.pop("dataset_info_json") or "{}")
        d["engines"] = json.loads(d.pop("engines_json"))
        d["config"] = json.loads(d.pop("config_json"))
        d["stats"] = json.loads(d.pop("stats_json") or "{}")
        return d

    def get_experiment(self, exp_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,)).fetchone()
        return self._hydrate_experiment(row) if row else None

    def list_experiments(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM experiments ORDER BY created_at DESC").fetchall()
        return [self._hydrate_experiment(r) for r in rows]

    def upsert_engine_result(
        self,
        experiment_id: str,
        engine: str,
        model: str,
        precision: str,
        status: str,
        progress: float,
        metrics: Dict[str, Any],
        sample_count: int = 0,
        elapsed_seconds: Optional[float] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO engine_results (
                    experiment_id, engine, model, precision, status, progress,
                    metrics_json, sample_count, elapsed_seconds, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id, engine, model, precision) DO UPDATE SET
                    status=excluded.status,
                    progress=excluded.progress,
                    metrics_json=excluded.metrics_json,
                    sample_count=excluded.sample_count,
                    elapsed_seconds=excluded.elapsed_seconds,
                    error=excluded.error
                """,
                (
                    experiment_id, engine, model, precision, status, progress,
                    json.dumps(metrics), sample_count, elapsed_seconds, error,
                ),
            )

    def get_engine_results(self, experiment_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM engine_results WHERE experiment_id = ? ORDER BY model, engine",
                (experiment_id,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metrics"] = json.loads(d.pop("metrics_json"))
            out.append(d)
        return out

    def append_observations(self, rows: List[Observation]) -> None:
        if not rows:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO observations (
                    experiment_id, engine, model, precision, patient_id, grp,
                    field, metric, value, budget, variant, extra_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        o.experiment_id, o.engine, o.model, o.precision, o.patient_id, o.group,
                        o.field, o.metric, float(o.value), o.budget, o.variant, json.dumps(o.extra),
                    )
                    for o in rows
                ],
            )

    def clear_engine_observations(self, experiment_id: str, engine: str, model: str, precision: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM observations WHERE experiment_id = ? AND engine = ? AND model = ? AND precision = ?",
                (experiment_id, engine, model, precision),
            )

    def get_observations(self, experiment_id: str) -> List[Observation]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM observations WHERE experiment_id = ? ORDER BY id ASC",
                (experiment_id,),
            ).fetchall()
        return [
            Observation(
                experiment_id=r["experiment_id"],
                engine=r["engine"],
                model=r["model"],
                precision=r["precision"],
                patient_id=r["patient_id"],
                group=r["grp"],
                field=r["field"],
                metric=r["metric"],
                value=float(r["value"]),
                budget=r["budget"],
                variant=r["variant"],
                extra=json.loads(r["extra_json"]),
            )
            for r in rows
        ]

    def append_log(self, experiment_id: str, message: str, level: str = "INFO", engine: str = "system") -> Dict[str, str]:
        ts = utc_now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO audit_logs (experiment_id, timestamp, level, engine, message) VALUES (?, ?, ?, ?, ?)",
                (experiment_id, ts, level, engine, message),
            )
        return {"timestamp": ts, "level": level, "engine": engine, "message": message}

    def get_logs(self, experiment_id: str) -> List[Dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT timestamp, level, engine, message FROM audit_logs WHERE experiment_id = ? ORDER BY id ASC",
                (experiment_id,),
            ).fetchall()
        return [dict(r) for r in rows]
