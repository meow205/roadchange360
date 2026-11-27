"""SQLite storage layer for RoadChange 360 runs and detected change events."""

from __future__ import annotations

import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from pipeline.config import DB_PATH, STATIC_EVENTS_DIR


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables if they do not exist."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                run_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                baseline_route_json TEXT NOT NULL,
                current_route_json TEXT NOT NULL,
                event_count INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                dist_m REAL NOT NULL,
                view_name TEXT NOT NULL,
                view_label_vi TEXT NOT NULL,
                category TEXT NOT NULL,
                change_status TEXT NOT NULL,
                severity TEXT NOT NULL,
                title_vi TEXT NOT NULL,
                description_vi TEXT NOT NULL,
                confidence REAL NOT NULL,
                bbox_json TEXT NOT NULL,
                image_size_json TEXT NOT NULL,
                verified_by TEXT NOT NULL,
                review_status TEXT NOT NULL DEFAULT 'pending',
                before_url TEXT NOT NULL,
                after_url TEXT NOT NULL,
                diff_url TEXT NOT NULL,
                pano_before_url TEXT NOT NULL,
                pano_after_url TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                run_name TEXT NOT NULL,
                status TEXT NOT NULL,
                current_stage INTEGER NOT NULL DEFAULT 0,
                stage_label TEXT NOT NULL DEFAULT '',
                progress_pct INTEGER NOT NULL DEFAULT 0,
                log_tail TEXT NOT NULL DEFAULT '',
                error_message TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )


def insert_run_and_events(
    run_id: str,
    run_name: str,
    baseline_route: list[dict],
    current_route: list[dict],
    events: list[dict],
    db_path: Path = DB_PATH,
) -> None:
    """Insert or replace a complete run and its detected change events."""
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM events WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        conn.execute(
            """
            INSERT INTO runs (run_id, run_name, created_at, baseline_route_json, current_route_json, event_count)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                run_name,
                created_at,
                json.dumps(baseline_route),
                json.dumps(current_route),
                len(events),
            ),
        )
        for ev in events:
            conn.execute(
                """
                INSERT INTO events (
                    event_id, run_id, lat, lon, dist_m, view_name, view_label_vi,
                    category, change_status, severity, title_vi, description_vi,
                    confidence, bbox_json, image_size_json, verified_by, review_status,
                    before_url, after_url, diff_url, pano_before_url, pano_after_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ev["event_id"],
                    run_id,
                    ev["lat"],
                    ev["lon"],
                    ev["dist_m"],
                    ev["view_name"],
                    ev["view_label_vi"],
                    ev["category"],
                    ev["change_status"],
                    ev["severity"],
                    ev["title_vi"],
                    ev["description_vi"],
                    ev["confidence"],
                    json.dumps(ev["bbox_xywh"]),
                    json.dumps(ev["image_size"]),
                    ev["verified_by"],
                    ev.get("review_status", "pending"),
                    ev["before_url"],
                    ev["after_url"],
                    ev["diff_url"],
                    ev["pano_before_url"],
                    ev["pano_after_url"],
                ),
            )


def list_runs(db_path: Path = DB_PATH) -> list[dict]:
    """Return summary metadata of all recorded inspection runs."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT run_id, run_name, created_at, event_count FROM runs ORDER BY created_at DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def get_run(run_id: str, db_path: Path = DB_PATH) -> dict | None:
    """Return full run metadata including baseline and current GPS polylines."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return {
            "run_id": row["run_id"],
            "run_name": row["run_name"],
            "created_at": row["created_at"],
            "event_count": row["event_count"],
            "baseline_route": json.loads(row["baseline_route_json"]),
            "current_route": json.loads(row["current_route_json"]),
        }


def _row_to_event(row: sqlite3.Row) -> dict:
    item = dict(row)
    item["bbox_xywh"] = json.loads(item.pop("bbox_json"))
    item["image_size"] = json.loads(item.pop("image_size_json"))
    return item


def list_events(
    run_id: str | None = None,
    category: str | None = None,
    severity: str | None = None,
    review_status: str | None = None,
    db_path: Path = DB_PATH,
) -> list[dict]:
    """List change events filtered by run, category, severity, and review status."""
    init_db(db_path)
    clauses: list[str] = []
    params: list[str] = []
    if run_id:
        clauses.append("run_id = ?")
        params.append(run_id)
    if category and category != "all":
        clauses.append("category = ?")
        params.append(category)
    if severity and severity != "all":
        clauses.append("severity = ?")
        params.append(severity)
    if review_status and review_status != "all":
        clauses.append("review_status = ?")
        params.append(review_status)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _connect(db_path) as conn:
        rows = conn.execute(f"SELECT * FROM events {where} ORDER BY dist_m ASC", params).fetchall()
        return [_row_to_event(r) for r in rows]


def update_event_review(
    event_id: str,
    review_status: str,
    category: str | None = None,
    db_path: Path = DB_PATH,
) -> dict | None:
    """Update review status (and optionally category) of an event."""
    init_db(db_path)
    with _connect(db_path) as conn:
        if category:
            conn.execute(
                "UPDATE events SET review_status = ?, category = ? WHERE event_id = ?",
                (review_status, category, event_id),
            )
        else:
            conn.execute(
                "UPDATE events SET review_status = ? WHERE event_id = ?",
                (review_status, event_id),
            )
        row = conn.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
        return _row_to_event(row) if row else None


def delete_run(run_id: str, db_path: Path = DB_PATH) -> bool:
    """Delete a run, its events, and its stored static image folder."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM events WHERE run_id = ?", (run_id,))
        deleted = cur.rowcount > 0
    ev_dir = STATIC_EVENTS_DIR / run_id
    if ev_dir.exists():
        shutil.rmtree(ev_dir, ignore_errors=True)
    return deleted


def upsert_job(
    job_id: str,
    run_id: str,
    run_name: str,
    status: str,
    current_stage: int = 0,
    stage_label: str = "",
    progress_pct: int = 0,
    log_tail: str = "",
    error_message: str = "",
    db_path: Path = DB_PATH,
) -> None:
    """Insert or update background processing job state."""
    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        existing = conn.execute("SELECT created_at FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        created_at = existing["created_at"] if existing else now
        conn.execute(
            """
            INSERT OR REPLACE INTO jobs (
                job_id, run_id, run_name, status, current_stage, stage_label,
                progress_pct, log_tail, error_message, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                run_id,
                run_name,
                status,
                current_stage,
                stage_label,
                progress_pct,
                log_tail,
                error_message,
                created_at,
                now,
            ),
        )


def get_job(job_id: str, db_path: Path = DB_PATH) -> dict | None:
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None


def list_jobs(limit: int = 10, db_path: Path = DB_PATH) -> list[dict]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
