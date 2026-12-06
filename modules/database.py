"""SQLite persistence layer for datasets, clustering runs, and generated reports."""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from utils.constants import DB_PATH


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Create and return a SQLite connection, ensuring the parent folder exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Initialize required SQLite tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 0,
                row_count INTEGER NOT NULL,
                col_count INTEGER NOT NULL,
                states_count INTEGER NOT NULL,
                districts_count INTEGER NOT NULL,
                uploaded_at TEXT NOT NULL,
                csv_payload TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS clustering_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_name TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 0,
                n_clusters INTEGER NOT NULL,
                recommended_k INTEGER,
                silhouette_score REAL,
                inertia REAL,
                features_json TEXT NOT NULL,
                summary_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                dataset_name TEXT NOT NULL,
                n_clusters INTEGER,
                format TEXT NOT NULL,
                notes TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_dataset_record(
    name: str,
    df: pd.DataFrame,
    is_demo: bool = False,
    db_path: Path = DB_PATH,
) -> int:
    """Persist a dataset snapshot and metadata into SQLite."""
    init_db(db_path)
    states_count = int(df["State"].nunique()) if "State" in df.columns else 0
    districts_count = int(df["District"].nunique()) if "District" in df.columns else 0
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = df.to_csv(index=False)

    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO datasets (
                name, is_demo, row_count, col_count, states_count, districts_count, uploaded_at, csv_payload
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                1 if is_demo else 0,
                int(len(df)),
                int(len(df.columns)),
                states_count,
                districts_count,
                now,
                payload,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_saved_datasets(limit: int = 20, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Return metadata of stored datasets ordered by newest first."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, name, is_demo, row_count, col_count, states_count, districts_count, uploaded_at
            FROM datasets
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def load_saved_dataset(dataset_id: int, db_path: Path = DB_PATH) -> Optional[pd.DataFrame]:
    """Load a previously stored dataset CSV payload by ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT csv_payload FROM datasets WHERE id = ?",
            (dataset_id,),
        ).fetchone()
    if row is None:
        return None
    from io import StringIO
    return pd.read_csv(StringIO(row["csv_payload"]))


def save_clustering_run(
    dataset_name: str,
    is_demo: bool,
    n_clusters: int,
    recommended_k: Optional[int],
    silhouette: Optional[float],
    inertia: Optional[float],
    features: List[str],
    summary: List[Dict[str, Any]],
    db_path: Path = DB_PATH,
) -> int:
    """Persist a K-Means clustering analysis run into SQLite."""
    init_db(db_path)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO clustering_runs (
                dataset_name, is_demo, n_clusters, recommended_k,
                silhouette_score, inertia, features_json, summary_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_name,
                1 if is_demo else 0,
                int(n_clusters),
                int(recommended_k) if recommended_k is not None else None,
                float(silhouette) if silhouette is not None else None,
                float(inertia) if inertia is not None else None,
                json.dumps(features),
                json.dumps(summary),
                now,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_clustering_runs(limit: int = 20, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Fetch recent K-Means analysis runs."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, dataset_name, is_demo, n_clusters, recommended_k,
                   silhouette_score, inertia, features_json, created_at
            FROM clustering_runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def save_report_record(
    title: str,
    dataset_name: str,
    n_clusters: Optional[int],
    fmt: str,
    notes: str = "",
    db_path: Path = DB_PATH,
) -> int:
    """Log a generated report event in SQLite."""
    init_db(db_path)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO reports (title, dataset_name, n_clusters, format, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (title, dataset_name, n_clusters, fmt, notes, now),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_reports(limit: int = 20, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Fetch generated report history."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, title, dataset_name, n_clusters, format, notes, created_at
            FROM reports
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]
