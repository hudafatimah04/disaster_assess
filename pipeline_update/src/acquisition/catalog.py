"""SQLite-backed local imagery catalog for reusable acquisition metadata."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class LocalAcquisitionCatalog:
    """Lightweight catalog storing discovered assets without copying large files."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS acquisitions (
                    id TEXT PRIMARY KEY,
                    sensor TEXT NOT NULL,
                    product_type TEXT,
                    source_path TEXT NOT NULL,
                    acquisition_date TEXT,
                    aoi_bounds TEXT,
                    crs TEXT,
                    width INTEGER,
                    height INTEGER,
                    bands TEXT,
                    metadata TEXT,
                    provenance TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nrt_runs (
                    run_key TEXT PRIMARY KEY,
                    aoi_id TEXT NOT NULL,
                    scene_id TEXT NOT NULL,
                    sensor_mode TEXT,
                    degraded_from TEXT,
                    acquisition_datetime_utc TEXT,
                    image_age_hours REAL,
                    cloud_obscured_percent REAL,
                    status TEXT NOT NULL,
                    alert_type TEXT,
                    assessment_path TEXT,
                    payload_json TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def add_acquisition(self, acquisition: dict[str, Any]) -> None:
        """Add or update an acquisition entry in the catalog."""
        record = dict(acquisition)
        record["id"] = record.get("id") or str(record.get("source_path") or record.get("path") or record.get("scene_id"))
        record["metadata"] = json.dumps(record.get("metadata", {}), sort_keys=True)
        record["bands"] = json.dumps(record.get("bands", []), sort_keys=True)
        record["aoi_bounds"] = json.dumps(record.get("aoi_bounds", []), sort_keys=True)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO acquisitions (id, sensor, product_type, source_path, acquisition_date,
                    aoi_bounds, crs, width, height, bands, metadata, provenance)
                VALUES (:id, :sensor, :product_type, :source_path, :acquisition_date,
                    :aoi_bounds, :crs, :width, :height, :bands, :metadata, :provenance)
                ON CONFLICT(id) DO UPDATE SET
                    sensor=excluded.sensor,
                    product_type=excluded.product_type,
                    source_path=excluded.source_path,
                    acquisition_date=excluded.acquisition_date,
                    aoi_bounds=excluded.aoi_bounds,
                    crs=excluded.crs,
                    width=excluded.width,
                    height=excluded.height,
                    bands=excluded.bands,
                    metadata=excluded.metadata,
                    provenance=excluded.provenance
                """,
                record,
            )

    def find(self, **filters: Any) -> list[dict[str, Any]]:
        """Filter acquisitions by metadata fields."""
        query = "SELECT * FROM acquisitions"
        clauses: list[str] = []
        params: dict[str, Any] = {}
        for key, value in filters.items():
            if value is None:
                continue
            if isinstance(value, (list, tuple, set)):
                placeholders = ",".join(f":{key}_{idx}" for idx in range(len(value)))
                clauses.append(f"{key} IN ({placeholders})")
                for idx, item in enumerate(value):
                    params[f"{key}_{idx}"] = item
            else:
                clauses.append(f"{key} = :{key}")
                params[key] = value
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY acquisition_date DESC, created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def _row_to_record(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "sensor": row["sensor"],
            "product_type": row["product_type"],
            "source_path": row["source_path"],
            "acquisition_date": row["acquisition_date"],
            "aoi_bounds": json.loads(row["aoi_bounds"] or "[]"),
            "crs": row["crs"],
            "width": row["width"],
            "height": row["height"],
            "bands": json.loads(row["bands"] or "[]"),
            "metadata": json.loads(row["metadata"] or "{}"),
            "provenance": row["provenance"],
        }

    def list_all(self) -> list[dict[str, Any]]:
        return self.find()

    def has_processed_scene(self, aoi_id: str, scene_id: str) -> bool:
        """Return True if an NRT run already recorded this AOI + post-scene pair."""
        run_key = f"{aoi_id}::{scene_id}"
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM nrt_runs WHERE run_key = ? AND status IN ('completed', 'succeeded')",
                (run_key,),
            ).fetchone()
        return row is not None

    def record_nrt_run(
        self,
        *,
        aoi_id: str,
        scene_id: str,
        status: str,
        sensor_mode: str | None = None,
        degraded_from: str | None = None,
        acquisition_datetime_utc: str | None = None,
        image_age_hours: float | None = None,
        cloud_obscured_percent: float | None = None,
        alert_type: str | None = None,
        assessment_path: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> str:
        """Insert or update an idempotent NRT AOI polling record."""
        run_key = f"{aoi_id}::{scene_id}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO nrt_runs (
                    run_key, aoi_id, scene_id, sensor_mode, degraded_from,
                    acquisition_datetime_utc, image_age_hours, cloud_obscured_percent,
                    status, alert_type, assessment_path, payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_key) DO UPDATE SET
                    sensor_mode=excluded.sensor_mode,
                    degraded_from=excluded.degraded_from,
                    acquisition_datetime_utc=excluded.acquisition_datetime_utc,
                    image_age_hours=excluded.image_age_hours,
                    cloud_obscured_percent=excluded.cloud_obscured_percent,
                    status=excluded.status,
                    alert_type=excluded.alert_type,
                    assessment_path=excluded.assessment_path,
                    payload_json=excluded.payload_json
                """,
                (
                    run_key,
                    aoi_id,
                    scene_id,
                    sensor_mode,
                    degraded_from,
                    acquisition_datetime_utc,
                    image_age_hours,
                    cloud_obscured_percent,
                    status,
                    alert_type,
                    assessment_path,
                    json.dumps(payload or {}, sort_keys=True),
                ),
            )
        return run_key

    def list_nrt_runs(self, aoi_id: str | None = None) -> list[dict[str, Any]]:
        """List recorded NRT monitor runs, optionally filtered by AOI."""
        query = "SELECT * FROM nrt_runs"
        params: tuple[Any, ...] = ()
        if aoi_id is not None:
            query += " WHERE aoi_id = ?"
            params = (aoi_id,)
        query += " ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        results = []
        for row in rows:
            results.append(
                {
                    "run_key": row["run_key"],
                    "aoi_id": row["aoi_id"],
                    "scene_id": row["scene_id"],
                    "sensor_mode": row["sensor_mode"],
                    "degraded_from": row["degraded_from"],
                    "acquisition_datetime_utc": row["acquisition_datetime_utc"],
                    "image_age_hours": row["image_age_hours"],
                    "cloud_obscured_percent": row["cloud_obscured_percent"],
                    "status": row["status"],
                    "alert_type": row["alert_type"],
                    "assessment_path": row["assessment_path"],
                    "payload": json.loads(row["payload_json"] or "{}"),
                    "created_at": row["created_at"],
                }
            )
        return results
