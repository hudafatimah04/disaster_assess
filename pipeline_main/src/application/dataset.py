"""Metadata and local input discovery for the disaster assessment UI."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METADATA_PATH = ROOT / "data" / "xbd_s12" / "xbd_s12_metadata.geojson"

INPUT_LOCATIONS = {
    "s1_pre": ("s1", "pre", "s1"),
    "s1_post": ("s1", "post", "s1"),
    "s2_pre": ("s2", "pre", "s2"),
    "s2_post": ("s2", "post", "s2"),
}


def load_metadata() -> list[dict]:
    """Load xBD-S12 patch metadata."""
    data = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return [feature["properties"] for feature in data["features"]]


def event_name(event_id: str) -> str:
    """Convert a metadata event slug into a display label."""
    if event_id == "socal-fire":
        return "SoCal Fire"
    return event_id.replace("-", " ").title()


def list_events(rows: list[dict] | None = None) -> list[dict]:
    """Return unique disaster events and their metadata patch counts."""
    rows = load_metadata() if rows is None else rows
    counts: dict[str, int] = {}
    for row in rows:
        event_id = row["disaster"]
        counts[event_id] = counts.get(event_id, 0) + 1
    return [
        {"id": event_id, "name": event_name(event_id), "patch_count": counts[event_id]}
        for event_id in sorted(counts)
    ]


def patches_for_event(event_id: str, rows: list[dict] | None = None) -> list[dict]:
    """Return metadata rows belonging to one exact event."""
    rows = load_metadata() if rows is None else rows
    return [row for row in rows if row["disaster"] == event_id]


def find_patch_inputs(uid: str) -> dict[str, Path]:
    """Find each local TIFF using the repository's xBD-S12 input conventions."""
    paths: dict[str, Path] = {}
    for role, (modality, period, suffix) in INPUT_LOCATIONS.items():
        filename = f"{uid}_{period}_disaster_{suffix}.tif"
        candidates = (
            ROOT / "data" / "xbd_s12_validation" / uid / modality / filename,
            ROOT / "data" / "xbd_s12" / modality / filename,
        )
        paths[role] = next((path for path in candidates if path.is_file()), candidates[0])
    return paths