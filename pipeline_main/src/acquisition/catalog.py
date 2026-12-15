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
