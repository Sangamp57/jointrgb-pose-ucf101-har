"""SQLite persistence for experiment metadata and prediction history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from .helpers import ensure_dir, utc_now_iso


@contextmanager
def _connect(path: str | Path) -> Iterator[sqlite3.Connection]:
    path = Path(path)
    ensure_dir(path.parent)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA journal_mode=WAL;")
        connection.execute("PRAGMA foreign_keys=ON;")
        yield connection
        connection.commit()
    finally:
        connection.close()


def init_database(path: str | Path) -> None:
    with _connect(path) as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source TEXT NOT NULL,
                model_path TEXT,
                model_name TEXT,
                mode TEXT,
                top1_class TEXT,
                confidence REAL,
                top5_json TEXT,
                duration_s REAL,
                frames INTEGER,
                device TEXT,
                notes TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_predictions_created
                ON predictions(created_at DESC);

            CREATE TABLE IF NOT EXISTS experiments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                experiment TEXT NOT NULL,
                split INTEGER NOT NULL,
                run_dir TEXT NOT NULL UNIQUE,
                best_checkpoint TEXT,
                best_epoch INTEGER,
                best_metric REAL,
                metric_name TEXT,
                status TEXT NOT NULL DEFAULT 'running',
                config_json TEXT,
                notes TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_experiments_lookup
                ON experiments(experiment, split);
            """
        )


def record_prediction(
    path: str | Path,
    *,
    source: str,
    model_path: str | None,
    model_name: str | None,
    mode: str | None,
    top1_class: str | None,
    confidence: float | None,
    top5: Sequence[Mapping[str, Any]] | None,
    duration_s: float | None,
    frames: int | None,
    device: str | None,
    notes: str | None = None,
) -> int:
    payload = json.dumps(list(top5 or []), ensure_ascii=False)
    with _connect(path) as db:
        cursor = db.execute(
            """
            INSERT INTO predictions (
                created_at, source, model_path, model_name, mode, top1_class,
                confidence, top5_json, duration_s, frames, device, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                utc_now_iso(),
                source,
                model_path,
                model_name,
                mode,
                top1_class,
                float(confidence) if confidence is not None else None,
                payload,
                float(duration_s) if duration_s is not None else None,
                int(frames) if frames is not None else None,
                device,
                notes,
            ),
        )
        return int(cursor.lastrowid)


def recent_predictions(path: str | Path, limit: int = 20) -> list[dict[str, Any]]:
    if limit < 1:
        return []
    try:
        with _connect(path) as db:
            rows = db.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
    except sqlite3.OperationalError:
        return []
    results = []
    for row in rows:
        item = dict(row)
        try:
            item["top5"] = json.loads(item.pop("top5_json") or "[]")
        except json.JSONDecodeError:
            item["top5"] = []
        results.append(item)
    return results


def clear_predictions(path: str | Path) -> None:
    with _connect(path) as db:
        db.execute("DELETE FROM predictions")


def prediction_count(path: str | Path) -> int:
    try:
        with _connect(path) as db:
            row = db.execute("SELECT COUNT(*) AS n FROM predictions").fetchone()
            return int(row["n"]) if row else 0
    except sqlite3.OperationalError:
        return 0


def upsert_experiment(
    path: str | Path,
    *,
    experiment: str,
    split: int,
    run_dir: str,
    best_checkpoint: str | None = None,
    best_epoch: int | None = None,
    best_metric: float | None = None,
    metric_name: str | None = None,
    status: str = "running",
    config: Mapping[str, Any] | None = None,
    notes: str | None = None,
) -> None:
    now = utc_now_iso()
    config_json = json.dumps(config or {}, ensure_ascii=False)
    with _connect(path) as db:
        db.execute(
            """
            INSERT INTO experiments (
                created_at, updated_at, experiment, split, run_dir, best_checkpoint,
                best_epoch, best_metric, metric_name, status, config_json, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_dir) DO UPDATE SET
                updated_at=excluded.updated_at,
                best_checkpoint=COALESCE(excluded.best_checkpoint, experiments.best_checkpoint),
                best_epoch=COALESCE(excluded.best_epoch, experiments.best_epoch),
                best_metric=COALESCE(excluded.best_metric, experiments.best_metric),
                metric_name=COALESCE(excluded.metric_name, experiments.metric_name),
                status=excluded.status,
                config_json=excluded.config_json,
                notes=excluded.notes
            """,
            (
                now,
                now,
                experiment,
                int(split),
                str(run_dir),
                best_checkpoint,
                int(best_epoch) if best_epoch is not None else None,
                float(best_metric) if best_metric is not None else None,
                metric_name,
                status,
                config_json,
                notes,
            ),
        )


def list_experiments(path: str | Path, limit: int = 100) -> list[dict[str, Any]]:
    try:
        with _connect(path) as db:
            rows = db.execute(
                "SELECT * FROM experiments ORDER BY updated_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
    except sqlite3.OperationalError:
        return []
    return [dict(row) for row in rows]
