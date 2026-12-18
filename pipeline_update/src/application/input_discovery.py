"""Helpers to discover candidate local satellite inputs for a disaster request."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.acquisition.local_discovery import LocalImageryDiscovery


def discover_local_inputs(
    request: Any,
    search_roots: list[str | Path] | None = None,
    *,
    include_safe: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Return local satellite candidates for the four required model inputs."""
    discovery = LocalImageryDiscovery(search_roots=search_roots)
    return discovery.discover_for_request(request, include_safe=include_safe)
