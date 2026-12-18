"""Ranking utilities for candidate satellite scenes."""

from __future__ import annotations

from datetime import date, datetime, timezone

UTC = timezone.utc
from typing import Any


class SceneSelector:
    """Rank acquisitions by temporal proximity, freshness, coverage, and metadata quality."""

    def select(
        self,
        candidates: list[dict[str, Any]],
        *,
        reference_date: str | date | None = None,
        policy: str = "midpoint",
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        if policy not in {"midpoint", "latest_valid", "clearest_then_latest", "clearest_then_midpoint"}:
            raise ValueError(f"Unsupported selection policy: {policy!r}")
        reference_day = self._parse_date(reference_date) if reference_date is not None else None

        def sort_key(record: dict[str, Any]) -> tuple[float, ...]:
            rec_ts = self._parse_timestamp(record.get("acquisition_datetime_utc") or record.get("acquisition_date"))
            rec_date = self._parse_date(record.get("acquisition_date"))
            coverage = float(record.get("coverage", 1.0))
            quality = float(record.get("quality_score", 0.0))

            if policy == "latest_valid":
                # Newest scene first (-timestamp), then highest coverage, then highest quality
                return (-rec_ts, -coverage, -quality)

            if policy == "clearest_then_latest":
                # Highest quality (e.g. AOI valid % / lowest cloud) first, then newest scene, then coverage
                return (-quality, -rec_ts, -coverage)

            if policy == "clearest_then_midpoint":
                delta = abs((reference_day - rec_date).days) if reference_day is not None and rec_date is not None else 0
                return (-quality, delta, -coverage)

            # Default "midpoint": preserves existing behavior
            if reference_day is not None and rec_date is not None:
                delta = abs((reference_day - rec_date).days)
            else:
                delta = 0
            return (delta, -coverage, -quality)

        ranked = sorted(candidates, key=sort_key)
        for index, record in enumerate(ranked):
            record["rank"] = index + 1
        return ranked

    @staticmethod
    def _parse_date(value: str | date | None) -> date | None:
        if value is None:
            return None
        if isinstance(value, date) and not isinstance(value, datetime):
            return value
        if isinstance(value, datetime):
            return value.date()
        try:
            return date.fromisoformat(str(value)[:10])
        except ValueError:
            return None

    @staticmethod
    def _parse_timestamp(value: str | datetime | date | None) -> float:
        if value is None:
            return 0.0
        if isinstance(value, datetime):
            dt_val = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
            return dt_val.timestamp()
        if isinstance(value, date):
            return datetime(value.year, value.month, value.day, tzinfo=UTC).timestamp()
        text = str(value).strip()
        if not text:
            return 0.0
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            return parsed.timestamp()
        except ValueError:
            day = SceneSelector._parse_date(text)
            if day is None:
                return 0.0
            return datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp()
