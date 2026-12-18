"""Application-facing helpers for disaster event analysis."""

from __future__ import annotations

from typing import Any

from src.application.disaster_request import DisasterRequest, build_disaster_request

__all__ = ["DisasterPipeline", "run_disaster_pipeline", "DisasterRequest", "build_disaster_request"]


def __getattr__(name: str) -> Any:
    if name in {"DisasterPipeline", "run_disaster_pipeline"}:
        from src.application import disaster_pipeline

        return getattr(disaster_pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
