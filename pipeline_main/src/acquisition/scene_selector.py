"""Ranking utilities for candidate satellite scenes."""

from __future__ import annotations

from datetime import date
from typing import Any


class SceneSelector:
    """Rank acquisitions by temporal proximity, coverage, and metadata quality."""

    def select(self, candidates: list[dict[str, Any]], *, reference_date: str | date | None = None) -> list[dict[str, Any]]:
        if not candidates:
            return []
        reference_day = self._parse_date(reference_date) if reference_date is not None else None

        def sort_key(record: dict[str, Any]) -> tuple[float, float, float]:
            rec_date = self._parse_date(record.get("acquisition_date"))
            if reference_day is not None and rec_date is not None:
                delta = abs((reference_day - rec_date).days)
            else:
                delta = 0
            coverage = float(record.get("coverage", 1.0))
            quality = float(record.get("quality_score", 0.0))
            return (delta, -coverage, -quality)

        ranked = sorted(candidates, key=sort_key)
        for index, record in enumerate(ranked):
            record["rank"] = index + 1
        return ranked

    @staticmethod
    def _parse_date(value: str | date | None) -> date | None:
        if value is None:
            return None
        if isinstance(value, date):
            return value
        try:
            return date.fromisoformat(str(value))
        except ValueError:
            return None
