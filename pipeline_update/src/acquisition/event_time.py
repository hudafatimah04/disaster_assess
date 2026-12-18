"""Strict live-event capture checks shared by discovery and manifest validation."""
from datetime import datetime, timezone


def eligible(request, role, item):
    event = getattr(request, "event_time_utc", None)
    if not event:
        return True
    try:
        cutoff = datetime.fromisoformat(event)
        captured = datetime.fromisoformat(item["acquisition_datetime_utc"])
        if captured.tzinfo is None or cutoff.tzinfo is None:
            return False
        captured = captured.astimezone(timezone.utc)
        if captured.date().isoformat() != item.get("acquisition_date"):
            return False
        if role.endswith("_post"):
            return cutoff < captured <= datetime.now(timezone.utc)
        return captured < cutoff
    except (ValueError, KeyError, TypeError, OverflowError):
        return False
