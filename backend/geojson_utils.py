"""Helpers for publishing standards-compliant GeoJSON."""

import math


def replace_non_finite_numeric_properties(collection, property_names):
    for feature in collection.get("features", []):
        properties = feature.get("properties") or {}
        for name in property_names:
            value = properties.get(name)
            if value is not None and not math.isfinite(float(value)):
                properties[name] = None
    return collection
