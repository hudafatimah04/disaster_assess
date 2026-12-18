"""Studio reporting rules and optical image export."""
from collections import Counter
from pathlib import Path
import re

ESSENTIAL = {
    "amenity": {"hospital": "Hospital", "clinic": "Clinic", "doctors": "Medical centre",
                "school": "School", "kindergarten": "Kindergarten", "fire_station": "Fire station",
                "police": "Police station"},
    "healthcare": {"hospital": "Hospital", "clinic": "Clinic", "doctors": "Medical centre",
                   "health_centre": "Medical centre"},
    "emergency": {"disaster_shelter": "Emergency shelter"},
    "shelter_type": {"emergency": "Emergency shelter", "disaster": "Emergency shelter"},
}
LEVELS = ("Critical", "High", "Medium", "Low", "Minimal")
COLORS = ("#b71847", "#ef5632", "#ff9500", "#779b19", "#14958a")
DAMAGED = {"damaged", "minor-damage", "major-damage", "destroyed"}
INTACT = {"intact", "no-damage"}


def apply_damage_assumption(buildings, *, live=False):
    """Apply the studio scenario after GIS alignment, retaining the original labels."""
    adjusted = buildings.copy()
    adjusted["model_damage_class"] = buildings["damage_class"]
    if live:
        return adjusted, 0
    unknown = adjusted["model_damage_class"].eq("unclassified") & adjusted["footprint"].eq(True)
    adjusted.loc[unknown, "damage_class"] = "damaged"
    return adjusted, int(unknown.sum())


def facility_type(properties):
    for key, values in ESSENTIAL.items():
        value = properties.get(key)
        if isinstance(value, str) and value in values:
            return values[value]
    return None


def update_report(result):
    from shapely.geometry import shape
    from shapely.ops import transform
    from shapely.strtree import STRtree
    from pyproj import CRS, Transformer

    if result.get("studio_report_version") == 1:
        return
    west, south, east, north = result["bbox"]
    crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={(south + north) / 2} +lon_0={(west + east) / 2} +datum=WGS84 +units=m"
    )
    project = Transformer.from_crs(4326, crs, always_xy=True).transform

    def geometry(feature):
        return transform(project, shape(feature["geometry"]))

    features, buildings, facilities = [], [], []
    for feature in result["features"]:
        p = feature["properties"]
        if p["kind"] == "facility":
            category = facility_type(p)
            if not category:
                continue
            p["facility_type"] = category
            facilities.append(feature)
        elif p["kind"] == "damage":
            buildings.append(feature)
        features.append(feature)
    result["features"] = features
    shapes = [geometry(f) for f in buildings]
    classes = [f["properties"].get("damage_class") for f in buildings]
    tree = STRtree(shapes)
    facility_tree = STRtree([geometry(f) for f in facilities])
    zones, roads = Counter(), Counter()
    impacted = set()
    for feature in features:
        p = feature["properties"]
        if p["kind"] == "road":
            p["damage_proximity"] = bool(not p.get("is_blocked") and (
                p.get("damage_proximity") or p.get("risk_level") in {"moderate", "high"}
            ))
            if p.get("is_blocked"):
                roads["blocked"] += 1
            elif p["damage_proximity"]:
                roads["caution"] += 1
        if p["kind"] != "severity":
            continue
        cell = geometry(feature)
        counts, hits = Counter(), set()
        for i in tree.query(cell, predicate="intersects"):
            overlap = shapes[i].intersection(cell)
            if overlap.area <= 0:
                continue
            if classes[i] == "unclassified":
                continue
            counts[classes[i]] += 1
            if classes[i] in DAMAGED:
                hits.update(facility_tree.query(overlap, predicate="intersects"))
        impacted.update(hits)
        categories = sorted({facilities[i]["properties"]["facility_type"] for i in hits})
        hospital = "Hospital" in categories
        minor = counts["damaged"] + counts["minor-damage"]
        major, destroyed = counts["major-damage"], counts["destroyed"]
        damaged = minor + major + destroyed
        score = min(100, round((2.5 * minor + 6 * major + 12 * destroyed)
                              * (1 + 0.6 * (p.get("network_isolation_index") or 0))
                              * (1.2 if categories else 1), 1))
        level = ("Critical" if hospital or score >= 65 else "High" if score >= 40
                 else "Medium" if damaged else "Low" if counts else "Minimal")
        zones[level] += 1
        reasons = [f"{damaged} damaged structures overlap this cell."]
        if categories:
            reasons.append("Damage overlaps " + ", ".join(categories) + ".")
        if p.get("isolation_status") not in (None, "reachable"):
            reasons.append("Restricted access contributes to this score.")
        for key in ("population_density_per_km2", "estimated_cell_population", "socio_spatial_urgency_multiplier",
                    "excavation_guidance", "heavy_excavation_recommended", "intact_to_destroyed_ratio",
                    "destroyed_ratio", "power_grid_intersected"):
            p.pop(key, None)
        p.update(severity_score=score, severity_zone=level.upper(),
                 severity_color=COLORS[LEVELS.index(level)], escalation_reasons=reasons,
                 total_buildings=sum(counts.values()), damaged_building_count=damaged,
                 minor_damage_count=minor, major_damage_count=major, destroyed_building_count=destroyed,
                 intact_building_count=sum(counts[c] for c in INTACT),
                 critical_facilities_intersected=categories, hospital_intersected=hospital,
                 infrastructure_criticality_weight=3 if categories else 1)
    for i in impacted:
        facilities[i]["properties"]["damage_overlap"] = True
    result["notes"] = [note for note in result.get("notes", []) if "population" not in note.lower()]
    if zones:
        result["summary"] = {
            "peak_severity": next(level for level in LEVELS if zones[level]),
            "total_grid_cells_assessed": sum(zones.values()),
            **{f"{key}_severity_zones": zones[level] for key, level in
               zip(("critical", "high", "moderate", "low", "minimal"), LEVELS)},
            "total_structures_classified": sum(c in DAMAGED or c in INTACT for c in classes),
            "unclassified_structures_count": classes.count("unclassified") + result.get("assumed_damaged_count", 0),
            "assumed_damaged_count": result.get("assumed_damaged_count", 0),
            "damaged_structures_count": sum(c in DAMAGED for c in classes),
            "intact_structures_count": sum(c in INTACT for c in classes),
            "destroyed_structures_count": classes.count("destroyed"),
            "blocked_road_segments": roads["blocked"], "caution_road_segments": roads["caution"],
            "debris_scatter_zones_generated": sum(f["properties"]["kind"] == "debris" for f in features),
            "essential_facilities_count": len(facilities),
            "essential_facilities_with_damage_overlap": len(impacted),
        }
    result["studio_report_version"] = 1


def optical_preview(source, output, bounds):
    import numpy as np
    import rasterio
    from PIL import Image
    from rasterio.transform import from_bounds
    from rasterio.warp import Resampling, reproject, transform_bounds

    with rasterio.open(source) as raster:
        bands = {("B" + name[1:].zfill(2) if name and name[1:].isdigit() else name): i for i, name in enumerate(raster.descriptions, 1)}
        if not all(name in bands for name in ("B04", "B03", "B02")):
            raise ValueError("Optical raster lacks named RGB bands.")
        west, south, east, north = transform_bounds("EPSG:4326", "EPSG:3857", *bounds)
        scale = min(1 / 10, 1000 / max(east - west, north - south))
        width = max(1, round((east - west) * scale))
        height = max(1, round((north - south) * scale))
        pixels = np.full((3, height, width), np.nan, dtype=np.float32)
        for plane, name in zip(pixels, ("B04", "B03", "B02")):
            reproject(rasterio.band(raster, bands[name]), plane, dst_crs="EPSG:3857",
                      dst_transform=from_bounds(west, south, east, north, width, height),
                      dst_nodata=np.nan, resampling=Resampling.bilinear)
        valid = np.isfinite(pixels).all(axis=0)
        if not valid.any():
            raise ValueError("No optical pixels cover the preview area.")
        peak = 3000 if np.nanpercentile(pixels, 98) > 2 else 0.3
        rgb = (np.clip(np.nan_to_num(pixels) / peak, 0, 1) * 255).astype("uint8")
        Image.fromarray(np.dstack((rgb.transpose(1, 2, 0), valid.astype("uint8") * 255))).save(output)


def publish_previews(result, folder, sources):
    previews = result.setdefault("optical_previews", {})
    for phase, source in sources.items():
        match = re.search(r"\d{4}-\d{2}-\d{2}", Path(source).name)
        name = f"optical-{phase}.png"
        optical_preview(source, folder / name, result["bbox"])
        role = "s2_pre" if phase == "before" else "s2_post"
        item = result.get("imagery", {}).get(role, {})
        previews[phase] = {"file": name, "provider": item.get("source"),
                           "date": item.get("acquisition_date") or (match.group() if match else None)}
