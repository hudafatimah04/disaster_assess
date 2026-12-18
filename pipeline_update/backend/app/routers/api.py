import json
import logging
import math
import os
from pathlib import Path
from threading import RLock

import folium
import geopandas as gpd
import numpy as np

try:
    import osmnx as ox
except ImportError:
    ox = None

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, field_validator
from shapely.geometry import mapping

from app.engine.severity_engine import (
    SeverityAssessmentEngine,
    ZONE_CRITICAL,
    ZONE_HIGH,
    ZONE_MEDIUM,
    ZONE_LOW,
    ZONE_MINIMAL,
)
from app.gis.polygonizer import convert_pixel_array_to_polygons
from app.gis.population import PopulationDataProvider
from app.gis.raster_parser import (
    classify_building_footprints,
    parse_damage_geotiff,
    summarize_raster_mask_coverage,
)
from app.gis.spatial_analytics import (
    aggregate_damage_grid,
    apply_infrastructure_criticality,
    compute_debris_scatter,
    compute_network_isolation,
)
from app.routing.road_risk_updater import extract_graph_edges_as_gdf
from app.routing.router import DisasterRouter
from app.routing.spatial_integration import apply_risk_aware_penalties

router = APIRouter()
logger = logging.getLogger(__name__)
BACKEND_DIR = Path(__file__).resolve().parents[2]
_app_state_lock = RLock()

# Global state references
app_state = {
    "router": None,
    "damage_gdf": None,
    "buildings_gdf": None,
    "critical_infrastructure_gdf": None,
    "map_center": [0.0, 0.0],
    "severity_engine": None,
    "latest_assessment": None,
    "imagery_provenance": None,
}

def init_state(
    router_inst,
    damage_gdf_inst,
    center_coords,
    buildings_gdf_inst=None,
    critical_infrastructure_gdf_inst=None,
    severity_engine_inst=None,
    imagery_provenance=None,
    run_assessment: bool = True,
):
    with _app_state_lock:
        engine = severity_engine_inst or app_state.get("severity_engine") or SeverityAssessmentEngine()
        latest = None
        eval_gdf = buildings_gdf_inst if buildings_gdf_inst is not None else damage_gdf_inst
        if run_assessment and router_inst is not None and eval_gdf is not None and hasattr(eval_gdf, "empty") and not eval_gdf.empty:
            try:
                latest = engine.assess(
                    damage_gdf=eval_gdf,
                    router=router_inst,
                    critical_infrastructure=critical_infrastructure_gdf_inst,
                )
            except Exception as exc:
                logger.warning("Initial severity assessment failed: %s", exc)

        app_state.update({
            "router": router_inst,
            "damage_gdf": damage_gdf_inst,
            "buildings_gdf": buildings_gdf_inst,
            "critical_infrastructure_gdf": critical_infrastructure_gdf_inst,
            "map_center": center_coords,
            "severity_engine": engine,
            "latest_assessment": latest,
            "imagery_provenance": imagery_provenance,
        })


def _state_snapshot():
    with _app_state_lock:
        return app_state.copy()


def _resolve_damage_raster_path(tif_path: str) -> Path:
    allowed_dir = Path(
        os.environ.get("DAMAGE_RASTER_DIR", BACKEND_DIR / "data")
    ).expanduser().resolve()
    requested_path = Path(tif_path).expanduser()
    resolved_path = (
        requested_path if requested_path.is_absolute() else allowed_dir / requested_path
    ).resolve()

    if resolved_path.suffix.lower() not in {".tif", ".tiff"}:
        raise HTTPException(status_code=400, detail="tif_path must refer to a .tif or .tiff file.")
    try:
        resolved_path.relative_to(allowed_dir)
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail="tif_path must be inside the configured damage raster directory.",
        ) from error
    if not resolved_path.is_file():
        raise HTTPException(status_code=404, detail="Damage GeoTIFF file was not found.")
    return resolved_path


def _active_damage_summary(state):
    damage_gdf = state.get("damage_gdf")
    buildings_gdf = state.get("buildings_gdf")
    summary_gdf = buildings_gdf if buildings_gdf is not None else damage_gdf
    classes = (
        summary_gdf["damage_class"]
        if summary_gdf is not None and "damage_class" in summary_gdf
        else None
    )
    return {
        "damage_gdf": damage_gdf,
        "total_buildings": len(buildings_gdf) if buildings_gdf is not None else 0,
        "count_source": "building_footprints" if buildings_gdf is not None else "damage_polygons",
        "buildings_affected": (
            int(classes.isin(["damaged", "minor-damage", "major-damage", "destroyed"]).sum())
            if classes is not None
            else 0
        ),
        "severe_damage_count": (
            int(classes.isin(["major-damage", "destroyed"]).sum())
            if classes is not None
            else 0
        ),
    }


# ==========================================
# PRODUCTION DYNAMIC DASHBOARD STATS
# ==========================================

@router.get("/api/v1/dashboard/stats")
def get_dashboard_stats():
    """Dynamically calculates counts from active ML tensors and graph nodes"""
    state = _state_snapshot()
    damage_summary = _active_damage_summary(state)
    router_inst = state.get("router")

    # Count actual blocked edges in the routing matrix
    blocked_roads = 0
    if router_inst and hasattr(router_inst, 'graph'):
        blocked_roads = sum(1 for u, v, k, d in router_inst.graph.edges(keys=True, data=True) if d.get("is_blocked", False))

    active_disasters = int(damage_summary["damage_gdf"] is not None)
    severe_damage_count = damage_summary["severe_damage_count"]
    return {
        "active_disasters": active_disasters,
        "buildings_affected": damage_summary["buildings_affected"],
        "severe_damage_count": severe_damage_count,
        "blocked_road_segments": blocked_roads,
        "rescue_missions": max(1, severe_damage_count // 2) if active_disasters else 0,
        "rescue_missions_is_estimate": True,
        "damage_count_source": damage_summary["count_source"],
        "imagery_provenance": state.get("imagery_provenance"),
    }

@router.get("/api/v1/assessments")
def get_assessment_requests():
    state = _state_snapshot()
    summary = _active_damage_summary(state)
    if summary["damage_gdf"] is None:
        return []

    provenance = state.get("imagery_provenance")
    is_demo = provenance is None
    experimental = bool(provenance and provenance.get("experimental_sar_placeholder"))
    status_text = (
        provenance.get("provenance_banner") or "UNVALIDATED EXPERIMENTAL PREVIEW (synthetic SAR placeholder)"
        if experimental
        else ("Demo data loaded" if is_demo else "Pipeline assessment ingested")
    )
    return [
        {
            "id": "ASSESS-GOALPARA-01",
            "type": "Flood Damage Assessment",
            "region": "Goalpara, Assam",
            "status": status_text,
            "is_demo": is_demo,
            "is_validated": not experimental,
            "data_source": "Bundled Goalpara demo data" if is_demo else "Ingested disaster pipeline assessment",
            "total_polygons": len(summary["damage_gdf"]),
            "total_buildings": summary["total_buildings"],
            "buildings_affected": summary["buildings_affected"],
            "severe_damage_count": summary["severe_damage_count"],
            "count_source": summary["count_source"],
            "imagery_provenance": provenance,
        }
    ]

@router.get("/api/v1/missions/priority")
def get_priority_mission():
    state = _state_snapshot()
    summary = _active_damage_summary(state)
    if summary["damage_gdf"] is None:
        raise HTTPException(status_code=503, detail="No active demo assessment is loaded.")

    building_damage = (
        f'{summary["severe_damage_count"]} severe / '
        f'{summary["buildings_affected"]} affected buildings in loaded assessment'
        if summary["count_source"] == "building_footprints"
        else f'{summary["buildings_affected"]} affected damage regions; building footprints unavailable'
    )
    return {
        "mission_id": "RES-GOALPARA-01",
        "priority": "HIGH PRIORITY",
        "location": "Goalpara Flood Zone Sector A",
        "building_damage": building_damage,
        "road_condition": "Awaiting route calculation",
        "distance_km": "N/A",
        "est_travel_time": "N/A",
        "is_demo": True,
        "status": "EXAMPLE ONLY - not a dispatched mission",
    }

# ==========================================
# ROUTING & MAP ENDPOINTS
# ==========================================

class RouteRequest(BaseModel):
    origin: list[float]      # [latitude, longitude]
    destination: list[float] # [latitude, longitude]


class ReloadDamageMapRequest(BaseModel):
    tif_path: str


class NearestHospitalRequest(BaseModel):
    current_location: tuple[float, float]

    @field_validator("current_location")
    @classmethod
    def validate_current_location(cls, value):
        return _validate_latlon(value, "current_location")


class SosDispatchRequest(BaseModel):
    victim_location: tuple[float, float]
    responder_base: tuple[float, float]

    @field_validator("victim_location", "responder_base")
    @classmethod
    def validate_coordinates(cls, value, info):
        return _validate_latlon(value, info.field_name)


class SeverityAssessRequest(BaseModel):
    pixel_array: list[list[int]] | None = None
    bounds: list[float] | None = None  # [min_lon, min_lat, max_lon, max_lat]
    cell_size_m: float = 100.0
    responder_bases: list[list[float]] | None = None  # [[lat, lon], ...]
    tif_path: str | None = None


class PopulationQueryRequest(BaseModel):
    bounds: list[float]  # [min_lon, min_lat, max_lon, max_lat]
    cell_size_m: float = 100.0


class IngestAssessmentRequest(BaseModel):
    tif_path: str
    assessment_metadata_path: str | None = None
    provenance: dict | None = None
    cell_size_m: float = 100.0
    responder_bases: list[list[float]] | None = None


def _validate_latlon(value, field_name):
    latitude, longitude = value
    if not math.isfinite(latitude) or not math.isfinite(longitude):
        raise ValueError(f"{field_name} coordinates must be finite numbers.")
    if not -90 <= latitude <= 90:
        raise ValueError(f"{field_name} latitude must be between -90 and 90.")
    if not -180 <= longitude <= 180:
        raise ValueError(f"{field_name} longitude must be between -180 and 180.")
    return value


def _normalized_tag_values(value):
    if isinstance(value, dict):
        values = value.values()
    elif isinstance(value, (tuple, list, set)):
        values = value
    elif value is None:
        return set()
    else:
        values = str(value).split(";")
    return {
        str(item).strip().lower()
        for raw_item in values
        for item in (raw_item if isinstance(raw_item, (tuple, list, set)) else [raw_item])
        if item is not None and str(item).strip().lower() not in {"", "nan", "none", "<na>"}
    }


def _hospital_or_shelter_destinations(critical_infrastructure):
    if critical_infrastructure is None or critical_infrastructure.empty:
        return []

    facilities = []
    for row_index, row in critical_infrastructure.iterrows():
        tags = {
            key: _normalized_tag_values(row.get(key))
            for key in ("amenity", "emergency", "healthcare", "social_facility")
        }
        raw_tags = row.get("tags")
        if isinstance(raw_tags, str):
            try:
                raw_tags = json.loads(raw_tags)
            except json.JSONDecodeError:
                raw_tags = {}
        if isinstance(raw_tags, dict):
            for key in tags:
                tags[key].update(_normalized_tag_values(raw_tags.get(key)))

        shelter = bool(
            tags["amenity"] & {"shelter", "shelter_type"}
            or tags["emergency"] & {"shelter", "evacuation_shelter", "assembly_point"}
            or tags["social_facility"] & {"shelter", "homeless_shelter"}
        )
        hospital = bool(
            tags["amenity"] & {"hospital", "clinic", "doctors"}
            or tags["healthcare"] & {"hospital", "clinic", "doctor", "doctors"}
        )
        if not (shelter or hospital):
            continue

        geometry = row.geometry
        if geometry is None or geometry.is_empty:
            continue
        point = gpd.GeoSeries([geometry], crs=critical_infrastructure.crs).to_crs(4326).iloc[0].representative_point()
        name = row.get("name")
        if name is None or str(name).strip().lower() in {"", "nan", "none", "<na>"}:
            name = f"{'Shelter' if shelter else 'Hospital'} {row_index}"
        facility_id = row.get("osmid", row.get("id", row_index))
        facilities.append(
            {
                "id": str(facility_id),
                "name": str(name),
                "type": "shelter" if shelter else "hospital",
                "location": [float(point.y), float(point.x)],
            }
        )
    return facilities


def _blocked_road_count(router_inst):
    return sum(
        1
        for _, _, _, data in router_inst.graph.edges(keys=True, data=True)
        if data.get("is_blocked", False)
        or not math.isfinite(float(data.get("adjusted_weight", data.get("length", math.inf))))
    )


@router.post("/api/v1/reload-damage-map")
def reload_damage_map(req: ReloadDamageMapRequest):
    tif_path = _resolve_damage_raster_path(req.tif_path)
    try:
        damage_gdf = parse_damage_geotiff(str(tif_path))
        if damage_gdf.empty:
            raise ValueError("The GeoTIFF contains no classified damage features.")
        if damage_gdf.crs is None:
            raise ValueError("The parsed damage layer has no coordinate reference system.")
        bounds = tuple(float(value) for value in damage_gdf.total_bounds)
        if len(bounds) != 4 or not all(math.isfinite(value) for value in bounds):
            raise ValueError("The parsed damage layer has invalid geographic bounds.")
    except Exception as error:
        logger.exception("Unable to parse damage GeoTIFF %s.", tif_path.name)
        raise HTTPException(
            status_code=422,
            detail="Unable to parse the damage GeoTIFF or extract valid map bounds.",
        ) from error

    buildings_path = Path(
        os.environ.get(
            "OVERTURE_BUILDINGS_PATH",
            BACKEND_DIR / "data" / "overture_buildings.geojson",
        )
    ).expanduser()
    try:
        buildings_gdf = (
            classify_building_footprints(str(buildings_path), damage_gdf)
            if buildings_path.is_file()
            else None
        )
    except Exception as error:
        logger.exception("Unable to classify building footprints against reloaded damage.")
        raise HTTPException(
            status_code=422,
            detail="Unable to classify building footprints for the new damage map.",
        ) from error

    try:
        router_inst = DisasterRouter(
            bounds=bounds,
            cache_dir=os.environ.get(
                "OSMNX_CACHE_DIR",
                str(BACKEND_DIR / "cache" / "osmnx"),
            ),
            cache_ttl_hours=float(os.environ.get("OSMNX_CACHE_TTL_HOURS", "24")),
        )
    except Exception as error:
        logger.exception("Unable to load the road network for reloaded damage bounds %s.", bounds)
        raise HTTPException(
            status_code=503,
            detail="Unable to load an OpenStreetMap road network for the new damage area.",
        ) from error

    try:
        blocked_road_segments = apply_risk_aware_penalties(router_inst, damage_gdf)
    except Exception as error:
        logger.exception("Unable to apply road-risk penalties for reloaded damage map.")
        raise HTTPException(
            status_code=422,
            detail="Unable to apply road-risk analysis to the new damage map.",
        ) from error

    min_lon, min_lat, max_lon, max_lat = bounds
    map_center = [(min_lat + max_lat) / 2, (min_lon + max_lon) / 2]
    init_state(
        router_inst,
        damage_gdf,
        map_center,
        buildings_gdf,
        router_inst.critical_infrastructure,
    )
    logger.info(
        "Reloaded damage map %s: %s features, %s blocked road segments.",
        tif_path.name,
        len(damage_gdf),
        blocked_road_segments,
    )
    return {
        "status": "SUCCESS",
        "message": "Damage map and risk-aware road network reloaded.",
        "tif_filename": tif_path.name,
        "processed_features": len(damage_gdf),
        "blocked_road_segments": blocked_road_segments,
        "bounds": list(bounds),
        "map_center": map_center,
    }


@router.post("/api/v1/routing/calculate")
def compute_responder_route(req: RouteRequest):
    router_inst = _state_snapshot().get("router")
    if router_inst is None:
        raise HTTPException(status_code=500, detail="Router not initialized.")
    
    # Pass user-supplied coordinates directly to the router
    result = router_inst.calculate_route(req.origin, req.destination)
    if result["status"] == "FAILED":
        raise HTTPException(status_code=400, detail=f"Routing failed: {result['reason']}")
    return result


@router.post("/api/v1/routing/nearest-hospital")
def route_to_nearest_hospital(req: NearestHospitalRequest):
    state = _state_snapshot()
    router_inst = state.get("router")
    if router_inst is None or not hasattr(router_inst, "graph"):
        raise HTTPException(status_code=503, detail="Router not initialized.")

    facilities = _hospital_or_shelter_destinations(
        state.get("critical_infrastructure_gdf")
    )
    if not facilities:
        raise HTTPException(
            status_code=503,
            detail="No hospital or shelter destinations are available in the loaded OpenStreetMap data.",
        )

    reachable = []
    unreachable_count = 0
    for facility in facilities:
        route = router_inst.calculate_route(
            list(req.current_location),
            facility["location"],
        )
        if route.get("status") != "SUCCESS":
            unreachable_count += 1
            continue
        reachable.append(
            {
                "facility": facility,
                "distance_m": float(route.get("distance_m", math.inf)),
                "route_cost": float(route.get("route_cost", math.inf)),
                "geometry": route["geometry"],
                "nodes_count": route.get("nodes_count"),
            }
        )

    if not reachable:
        return {
            "status": "CRITICAL_ISOLATION",
            "message": "No hospital or shelter is reachable from the current location using unblocked roads.",
            "current_location": list(req.current_location),
            "facilities_considered": len(facilities),
            "unreachable_facilities": unreachable_count,
            "blocked_road_segments": _blocked_road_count(router_inst),
        }

    reachable.sort(key=lambda result: (result["distance_m"], result["route_cost"]))
    best = reachable[0]
    return {
        "status": "SUCCESS",
        "message": f"Safe route found to the nearest reachable {best['facility']['type']}.",
        "facility": best["facility"],
        "current_location": list(req.current_location),
        "distance_m": best["distance_m"],
        "route_cost": best["route_cost"],
        "nodes_count": best["nodes_count"],
        "geometry": best["geometry"],
        "reachable_facilities": [
            {
                "facility": result["facility"],
                "distance_m": result["distance_m"],
                "route_cost": result["route_cost"],
            }
            for result in reachable[:3]
        ],
        "facilities_considered": len(facilities),
        "unreachable_facilities": unreachable_count,
        "blocked_road_segments": _blocked_road_count(router_inst),
    }


@router.post("/api/v1/missions/sos-dispatch")
def dispatch_sos_mission(req: SosDispatchRequest):
    router_inst = _state_snapshot().get("router")
    if router_inst is None or not hasattr(router_inst, "graph"):
        raise HTTPException(status_code=503, detail="Router not initialized.")

    route = router_inst.calculate_route(
        list(req.responder_base),
        list(req.victim_location),
    )
    if route.get("status") != "SUCCESS":
        return {
            "status": "CRITICAL_ISOLATION",
            "message": "The victim is isolated from this responder base by blocked roads; no safe rescue route exists.",
            "responder_base": list(req.responder_base),
            "victim_location": list(req.victim_location),
            "route_reason": route.get("reason", "No safe path found."),
            "blocked_road_segments": _blocked_road_count(router_inst),
            "geometry": None,
        }

    return {
        "status": "ROUTE_READY",
        "message": "A safe rescue route avoiding blocked roads is available.",
        "responder_base": list(req.responder_base),
        "victim_location": list(req.victim_location),
        "distance_m": float(route.get("distance_m", 0.0)),
        "route_cost": float(route.get("route_cost", 0.0)),
        "nodes_count": route.get("nodes_count"),
        "geometry": route["geometry"],
        "blocked_road_segments": _blocked_road_count(router_inst),
    }


@router.get("/api/v1/demo/map", response_class=HTMLResponse)
def get_interactive_demo_map():
    state = _state_snapshot()
    if state["damage_gdf"] is None:
        raise HTTPException(status_code=500, detail="Map initializing.")

    m = folium.Map(location=state["map_center"], zoom_start=17, tiles="OpenStreetMap")
    buildings_gdf = state.get("buildings_gdf")
    map_gdf = buildings_gdf if buildings_gdf is not None else state["damage_gdf"]

    def style_func(feature):
        damage_class = feature["properties"].get("damage_class", "unclassified")
        colors = {
            "intact": "#22c55e",
            "damaged": "#f59e0b",
            "minor-damage": "#f59e0b",
            "major-damage": "#f97316",
            "destroyed": "#dc2626",
            "unclassified": "#94a3b8",
        }
        color = colors.get(damage_class, colors["unclassified"])
        return {"fillColor": color, "color": "#334155", "weight": 1, "fillOpacity": 0.7}

    folium.GeoJson(
        map_gdf.to_crs(4326),
        style_function=style_func,
    ).add_to(m)

    m.get_root().html.add_child(folium.Element('''
    <div style="position: fixed; bottom: 50px; left: 50px; background: white; padding: 10px; border: 2px solid grey; z-index: 9999;">
        <b>Building damage</b><br>
        <i style="background:#22c55e; width:10px; height:10px; display:inline-block;"></i> Intact<br>
        <i style="background:#f59e0b; width:10px; height:10px; display:inline-block;"></i> Damaged<br>
        <i style="background:#f97316; width:10px; height:10px; display:inline-block;"></i> Major damage<br>
        <i style="background:#dc2626; width:10px; height:10px; display:inline-block;"></i> Destroyed<br>
        <i style="background:#94a3b8; width:10px; height:10px; display:inline-block;"></i> No prediction
    </div>'''))

    return HTMLResponse(content=m.get_root().render(), status_code=200)
@router.get("/api/v1/map/geojson")
def get_map_geojson():
    state = _state_snapshot()
    damage_gdf = state.get("damage_gdf")
    buildings_gdf = state.get("buildings_gdf")
    router_inst = state.get("router")
    
    if damage_gdf is None:
        raise HTTPException(status_code=500, detail="Data initializing.")

    # Prefer real building footprints; use raster polygons if footprints are unavailable.
    map_gdf = buildings_gdf if buildings_gdf is not None else damage_gdf
    columns = ["damage_class", "geometry"] if "damage_class" in map_gdf.columns else ["geometry"]
    damage_geojson = json.loads(map_gdf[columns].to_crs(4326).to_json())
    features = damage_geojson["features"]
    for feature in features:
        feature["properties"]["type"] = "building" if buildings_gdf is not None else "damage"

    # Export roads in GeoJSON's required longitude/latitude coordinate order.
    if router_inst and hasattr(router_inst, 'graph'):
        edge_gdf = extract_graph_edges_as_gdf(router_inst.graph).to_crs(4326)
        for edge_index, row in edge_gdf.iterrows():
            u, v, key = edge_index
            edge_data = router_inst.graph[u][v][key]
            features.append({
                "type": "Feature",
                "properties": {
                    "type": "road",
                    "is_blocked": edge_data.get("is_blocked", False),
                    "risk_level": edge_data.get("risk_level", "low"),
                    "highway": edge_data.get("highway", "road"),
                },
                "geometry": mapping(row.geometry),
            })

    return {
        "type": "FeatureCollection",
        "features": features
    }


@router.get("/api/v1/analytics/enriched-map")
def get_enriched_map(
    debris_base_radius_m: float = Query(default=30.0, gt=0.0, le=100.0),
    debris_probability_threshold: float = Query(default=0.25, ge=0.0, le=1.0),
    grid_cell_size_m: float = Query(default=100.0, gt=0.0, le=10000.0),
    heavy_excavation_destroyed_ratio: float = Query(default=0.25, ge=0.0, le=1.0),
    minimum_destroyed_buildings: int = Query(default=3, ge=1),
):
    """Return buildings, roads, debris buffers, and cell-level response metrics."""
    state = _state_snapshot()
    damage_gdf = state.get("damage_gdf")
    router_inst = state.get("router")
    if damage_gdf is None:
        raise HTTPException(status_code=503, detail="Damage map is not initialized.")
    if router_inst is None or not hasattr(router_inst, "graph"):
        raise HTTPException(status_code=503, detail="Road network is not initialized.")
    buildings = state.get("buildings_gdf")
    buildings_are_footprints = buildings is not None
    buildings = buildings if buildings_are_footprints else damage_gdf
    critical = state.get("critical_infrastructure_gdf")
    graph = router_inst.graph

    road_gdf = extract_graph_edges_as_gdf(graph)
    road_ids = [f"{u}:{v}:{key}" for u, v, key in road_gdf.index]
    road_gdf["road_id"] = road_ids
    for column, default in (
        ("is_blocked", False),
        ("risk_level", "low"),
    ):
        road_gdf[column] = [
            graph[u][v][key].get(column, default)
            for u, v, key in road_gdf.index
        ]

    destroyed = buildings[buildings["damage_class"] == "destroyed"]
    debris_roads, debris_buffers = compute_debris_scatter(
        destroyed,
        road_gdf,
        base_radius_m=debris_base_radius_m,
        probability_threshold=debris_probability_threshold,
    )
    buildings, road_gdf = apply_infrastructure_criticality(
        buildings,
        debris_roads,
        critical,
    )
    buildings = compute_network_isolation(buildings, critical, graph)
    grid_gdf, buildings = aggregate_damage_grid(
        buildings,
        cell_size_m=grid_cell_size_m,
        heavy_excavation_destroyed_ratio=heavy_excavation_destroyed_ratio,
        minimum_destroyed_buildings=minimum_destroyed_buildings,
    )

    features = []
    data_availability = {
        "building_footprints": buildings_are_footprints,
        "critical_infrastructure": critical is not None and not critical.empty,
        "destroyed_building_labels": bool(
            buildings["damage_class"].eq("destroyed").any()
        ) if "damage_class" in buildings else False,
        "damage_classification_note": (
            "The current raster distinguishes intact from generic damaged pixels; "
            "it does not identify destroyed buildings separately."
            if "damage_class" in buildings and "destroyed" not in set(buildings["damage_class"])
            else None
        ),
        "road_network": True,
    }
    analytics_config = {
        "debris_base_radius_m": debris_base_radius_m,
        "debris_probability_threshold": debris_probability_threshold,
        "grid_cell_size_m": grid_cell_size_m,
        "heavy_excavation_destroyed_ratio": heavy_excavation_destroyed_ratio,
        "minimum_destroyed_buildings": minimum_destroyed_buildings,
        "debris_probability_model": "exp(-road_distance_m / estimated_scatter_radius_m)",
        "debris_probability_is_calibrated": False,
    }

    def append_features(frame, feature_type, columns):
        if frame.empty:
            return
        available_columns = [column for column in columns if column in frame.columns]
        geojson = json.loads(frame.to_crs(4326).to_json())
        for feature in geojson["features"]:
            feature["properties"] = {
                key: value
                for key, value in feature["properties"].items()
                if key in available_columns
            }
            feature["properties"]["type"] = feature_type
            feature["properties"]["analytics_config"] = analytics_config
            feature["properties"]["data_availability"] = data_availability
            features.append(feature)

    append_features(
        buildings,
        "building" if buildings_are_footprints else "damage_region",
        [
            "damage_class",
            "damage_severity_weight",
            "criticality_weight",
            "severity_multiplier",
            "critical_infrastructure_types",
            "criticality_data_available",
            "nearest_critical_node",
            "isolation_distance_m",
            "isolation_index",
            "isolation_status",
            "grid_cell_id",
            "intact_building_count",
            "destroyed_building_count",
            "intact_to_destroyed_ratio",
            "destroyed_building_ratio",
            "heavy_excavation_recommended",
        ],
    )
    append_features(
        road_gdf,
        "road",
        [
            "road_id",
            "is_blocked",
            "risk_level",
            "debris_blockage_probability",
            "debris_blocked_probabilistically",
            "debris_source_id",
            "criticality_weight",
            "severity_multiplier",
            "critical_infrastructure_types",
            "criticality_data_available",
        ],
    )
    append_features(
        debris_buffers,
        "debris_buffer",
        ["source_id", "scatter_radius_m"],
    )
    append_features(
        grid_gdf,
        "analytics_grid",
        [
            "grid_cell_id",
            "intact_building_count",
            "destroyed_building_count",
            "intact_to_destroyed_ratio",
            "destroyed_building_ratio",
            "heavy_excavation_recommended",
        ],
    )

    return {"type": "FeatureCollection", "features": features}


@router.get("/demo/openfreemap", response_class=HTMLResponse)
def get_openfree_map_demo():
    """Serves a standalone OpenFreeMap visualizer demo file"""
    html_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../demo.html"))
    if not os.path.exists(html_path):
        raise HTTPException(status_code=404, detail="demo.html template not found in backend/")
    return FileResponse(html_path)


# ==========================================
# SEVERITY ASSESSMENT ENGINE ENDPOINTS
# ==========================================

@router.post("/api/v1/severity/assess")
def assess_severity_pipeline(req: SeverityAssessRequest):
    """End-to-end disaster severity assessment from 2D pixel array, GeoTIFF, or active state."""
    state = _state_snapshot()
    router_inst = state.get("router")
    if router_inst is None:
        raise HTTPException(status_code=503, detail="Routing graph is not initialized.")

    engine = state.get("severity_engine") or SeverityAssessmentEngine()
    critical_infra = state.get("critical_infrastructure_gdf")
    responder_bases = [(b[0], b[1]) for b in req.responder_bases] if req.responder_bases else None

    # Case A: 2D pixel classification array provided
    if req.pixel_array is not None and len(req.pixel_array) > 0:
        if req.bounds is None or len(req.bounds) != 4:
            raise HTTPException(
                status_code=400,
                detail="bounds [min_lon, min_lat, max_lon, max_lat] is required when passing pixel_array.",
            )
        arr = np.array(req.pixel_array, dtype=np.uint8)
        bounds_tuple = (float(req.bounds[0]), float(req.bounds[1]), float(req.bounds[2]), float(req.bounds[3]))
        results = engine.assess_from_pixel_array(
            pixel_array=arr,
            bounds=bounds_tuple,
            router=router_inst,
            critical_infrastructure=critical_infra,
            responder_bases=responder_bases,
            cell_size_m=req.cell_size_m,
        )

    # Case B: GeoTIFF path provided
    elif req.tif_path is not None:
        tif_path = _resolve_damage_raster_path(req.tif_path)
        damage_gdf = parse_damage_geotiff(str(tif_path))
        bounds_tuple = tuple(float(v) for v in damage_gdf.total_bounds)
        results = engine.assess(
            damage_gdf=damage_gdf,
            router=router_inst,
            bounds=bounds_tuple,
            critical_infrastructure=critical_infra,
            responder_bases=responder_bases,
            cell_size_m=req.cell_size_m,
        )

    # Case C: Run on active loaded damage map
    else:
        damage_gdf = state.get("buildings_gdf") or state.get("damage_gdf")
        if damage_gdf is None or damage_gdf.empty:
            raise HTTPException(status_code=400, detail="No active damage data available for assessment.")
        bounds_tuple = tuple(float(v) for v in damage_gdf.total_bounds)
        results = engine.assess(
            damage_gdf=damage_gdf,
            router=router_inst,
            bounds=bounds_tuple,
            critical_infrastructure=critical_infra,
            responder_bases=responder_bases,
            cell_size_m=req.cell_size_m,
        )

    # Cache latest assessment in global state
    with _app_state_lock:
        app_state["latest_assessment"] = results
        app_state["severity_engine"] = engine

    return results


@router.get("/api/v1/severity/zones")
def get_severity_zones():
    """Return rule-based severity zones as a GeoJSON FeatureCollection."""
    state = _state_snapshot()
    latest = state.get("latest_assessment")
    if latest is None:
        damage_gdf = state.get("buildings_gdf") or state.get("damage_gdf")
        router_inst = state.get("router")
        if damage_gdf is None or router_inst is None:
            raise HTTPException(status_code=503, detail="Severity assessment engine is not initialized.")
        engine = state.get("severity_engine") or SeverityAssessmentEngine()
        latest = engine.assess(
            damage_gdf=damage_gdf,
            router=router_inst,
            critical_infrastructure=state.get("critical_infrastructure_gdf"),
        )
        with _app_state_lock:
            app_state["latest_assessment"] = latest

    return latest.get("severity_grid_geojson", {"type": "FeatureCollection", "features": []})


@router.get("/api/v1/analytics/variables")
def get_novel_extracted_variables():
    """Return an executive analytical breakdown of the 5 Novel Extracted Variables."""
    state = _state_snapshot()
    latest = state.get("latest_assessment")
    if latest is None:
        damage_gdf = state.get("buildings_gdf") or state.get("damage_gdf")
        router_inst = state.get("router")
        if damage_gdf is None or router_inst is None:
            raise HTTPException(status_code=503, detail="Disaster assessment engine not initialized.")
        engine = state.get("severity_engine") or SeverityAssessmentEngine()
        latest = engine.assess(
            damage_gdf=damage_gdf,
            router=router_inst,
            critical_infrastructure=state.get("critical_infrastructure_gdf"),
        )
        with _app_state_lock:
            app_state["latest_assessment"] = latest

    summary = latest.get("summary", {})
    grid_features = latest.get("severity_grid_geojson", {}).get("features", [])
    debris_features = latest.get("debris_buffers_geojson", {}).get("features", [])

    # Extract variable statistics across grid cells
    isolation_indices = [f["properties"].get("network_isolation_index", 0.0) for f in grid_features]
    urgency_multipliers = [f["properties"].get("socio_spatial_urgency_multiplier", 1.0) for f in grid_features]
    pop_densities = [f["properties"].get("population_density_per_km2", 0.0) for f in grid_features]
    ratios = [f["properties"].get("intact_to_destroyed_ratio") for f in grid_features if f["properties"].get("intact_to_destroyed_ratio") is not None]

    return {
        "status": "SUCCESS",
        "variables": {
            "a_debris_scatter_buffer": {
                "name": "Debris Scatter Buffer",
                "description": "Spatial radius expanding outward from collapsed structures to probabilistically infer adjacent road blockages without explicit road labels.",
                "formula": "R = min(R_max, max(R_base, R_base * sqrt(Area / A_ref))); P(blockage) = exp(-d / R)",
                "base_radius_m": 30.0,
                "maximum_radius_m": 100.0,
                "total_scatter_buffers": len(debris_features),
                "blocked_road_segments": summary.get("blocked_road_segments", 0),
            },
            "b_network_isolation_index": {
                "name": "Network Isolation Index",
                "description": "Graph traversal metric quantifying neighborhood disconnection from emergency responder bases along safe roads.",
                "formula": "Index = d / (d + d_ref) for reachable nodes; Index = 1.0 for completely disconnected / isolated zones.",
                "mean_isolation_index": round(float(np.mean(isolation_indices)), 3) if isolation_indices else 0.0,
                "max_isolation_index": round(float(np.max(isolation_indices)), 3) if isolation_indices else 0.0,
                "isolated_neighborhoods_count": sum(1 for i in isolation_indices if i >= 1.0),
            },
            "c_socio_spatial_urgency_multiplier": {
                "name": "Socio-Spatial Urgency Multiplier",
                "description": "Composite scoring variable multiplying AI structural damage classification by underlying localized population density.",
                "formula": "Urgency = DamageSeverityScore * (1.0 + log10(max(1.0, PopDensity / 1000)))",
                "mean_urgency_multiplier": round(float(np.mean(urgency_multipliers)), 2) if urgency_multipliers else 1.0,
                "max_urgency_multiplier": round(float(np.max(urgency_multipliers)), 2) if urgency_multipliers else 1.0,
                "population_in_hazard_zones": summary.get("estimated_population_in_hazard_zones", 0),
                "mean_population_density_per_km2": round(float(np.mean(pop_densities)), 1) if pop_densities else 0.0,
            },
            "d_infrastructure_criticality_weight": {
                "name": "Infrastructure Criticality Weight",
                "description": "Scaled variable that automatically escalates the severity classification of a grid cell if damage polygons intersect hospitals or power grids.",
                "criticality_scale": {
                    "hospital": 5.0,
                    "power_grid": 4.5,
                    "emergency_station": 4.5,
                    "water_supply": 4.0,
                    "general": 2.0,
                },
                "hospitals_impacted": summary.get("critical_hospitals_impacted", 0),
                "power_grids_impacted": summary.get("critical_power_grids_impacted", 0),
                "automatic_escalations_triggered": sum(1 for f in grid_features if f["properties"].get("hospital_intersected") or f["properties"].get("power_grid_intersected")),
            },
            "e_intact_to_destroyed_ratio": {
                "name": "Intact-to-Destroyed Ratio",
                "description": "Localized density variable measuring surviving vs collapsed structures to dictate heavy excavation machinery deployment.",
                "formula": "Ratio = N_intact / N_destroyed; Heavy excavation needed when destroyed >= 2 and (destroyed_ratio >= 0.25 or ratio <= 1.5)",
                "heavy_excavation_zones_count": summary.get("heavy_excavation_zones_count", 0),
                "mean_ratio_in_affected_cells": round(float(np.mean(ratios)), 2) if ratios else None,
                "operational_guidance": summary.get("priority_recommendation", ""),
            },
        },
        "summary": summary,
    }


@router.post("/api/v1/population/query")
def query_localized_population(req: PopulationQueryRequest):
    """Dynamically pull or estimate localized population density for any bounding box."""
    if len(req.bounds) != 4:
        raise HTTPException(status_code=400, detail="bounds must be [min_lon, min_lat, max_lon, max_lat].")

    bounds_tuple = (float(req.bounds[0]), float(req.bounds[1]), float(req.bounds[2]), float(req.bounds[3]))
    provider = PopulationDataProvider()
    pop_grid = provider.fetch_or_estimate_population_grid(
        bounds=bounds_tuple,
        grid_cell_size_m=req.cell_size_m,
    )

    total_pop = int(pop_grid["estimated_cell_population"].sum()) if "estimated_cell_population" in pop_grid.columns else 0
    mean_density = round(float(pop_grid["population_density_per_km2"].mean()), 1) if "population_density_per_km2" in pop_grid.columns else 0.0

    return {
        "status": "SUCCESS",
        "bounds": list(bounds_tuple),
        "total_estimated_population": total_pop,
        "mean_population_density_per_km2": mean_density,
        "cells_count": len(pop_grid),
        "population_grid_geojson": json.loads(pop_grid.to_crs(4326).to_json()),
    }


def _extract_provenance_from_metadata(metadata_path: Path | None, raster_summary: dict | None, override: dict | None) -> dict:
    prov: dict = {}
    if metadata_path is not None:
        raw = json.loads(metadata_path.read_text(encoding="utf-8"))
        stages = raw.get("stages") or {}
        acq_meta = (stages.get("acquisition") or {}).get("metadata") or {}
        inf_meta = (stages.get("inference") or {}).get("metadata") or {}
        prep_meta = (stages.get("preprocessing") or {}).get("metadata") or {}
        selection = acq_meta.get("selection") or {}
        freshness = acq_meta.get("freshness") or {}
        post_role = next((r for r in ("s2_post", "s1_post") if r in selection), next(iter(selection), None))
        post_sel = selection.get(post_role, {}) if post_role else {}
        post_fresh = freshness.get(post_role, {}) if post_role else {}
        prov.update(
            {
                "sensor_mode": inf_meta.get("sensor_mode") or prep_meta.get("sensor_mode") or acq_meta.get("sensor_mode"),
                "degraded_from": inf_meta.get("degraded_from") or prep_meta.get("degraded_from") or acq_meta.get("degraded_from"),
                "acquisition_datetime_utc": post_sel.get("acquisition_datetime_utc") or post_fresh.get("acquisition_datetime_utc"),
                "image_age_hours": post_fresh.get("image_age_hours"),
                "cloud_obscured_percent": inf_meta.get("cloud_obscured_percent"),
                "scene_id": post_sel.get("scene_id"),
                "model": inf_meta.get("model"),
                "experimental_sar_placeholder": bool(inf_meta.get("experimental_sar_placeholder", False)),
                "validated": inf_meta.get("validated", True),
                "provenance_banner": inf_meta.get("provenance_banner"),
            }
        )
    if raster_summary:
        prov.setdefault("cloud_obscured_percent", raster_summary.get("cloud_obscured_percent"))
        prov["masked_pixels"] = raster_summary.get("masked_pixels", 0)
        prov["total_pixels"] = raster_summary.get("total_pixels", 0)
        tags = raster_summary.get("tags") or {}
        if tags.get("experimental_sar_placeholder") == "true":
            prov["experimental_sar_placeholder"] = True
            prov["validated"] = False
            prov.setdefault(
                "provenance_banner",
                tags.get("provenance_warning") or "UNVALIDATED EXPERIMENTAL PREVIEW (synthetic SAR placeholder)",
            )
    if override:
        prov.update({k: v for k, v in override.items() if v is not None})
    if prov.get("experimental_sar_placeholder"):
        prov["validated"] = False
        prov.setdefault("provenance_banner", "UNVALIDATED EXPERIMENTAL PREVIEW (synthetic SAR placeholder)")
    return prov


@router.post("/api/v1/severity/ingest-assessment")
def ingest_pipeline_assessment(req: IngestAssessmentRequest):
    """Ingest a pipeline-generated `damage_map.tif` + imagery provenance and refresh severity state."""
    tif_path = _resolve_damage_raster_path(req.tif_path)

    meta_path: Path | None = None
    if req.assessment_metadata_path:
        allowed_dir = Path(os.environ.get("DAMAGE_RASTER_DIR", BACKEND_DIR / "data")).expanduser().resolve()
        candidate = Path(req.assessment_metadata_path).expanduser()
        resolved_meta = (candidate if candidate.is_absolute() else allowed_dir / candidate).resolve()
        try:
            resolved_meta.relative_to(allowed_dir)
        except ValueError as error:
            raise HTTPException(
                status_code=400,
                detail="assessment_metadata_path must be inside the configured damage raster directory.",
            ) from error
        if not resolved_meta.is_file():
            raise HTTPException(status_code=404, detail="assessment_metadata_path file was not found.")
        meta_path = resolved_meta

    try:
        raster_summary = summarize_raster_mask_coverage(str(tif_path))
        damage_gdf = parse_damage_geotiff(str(tif_path))
        if damage_gdf.empty or damage_gdf.crs is None:
            raise ValueError("Parsed damage layer is empty or missing CRS.")
        bounds = tuple(float(v) for v in damage_gdf.total_bounds)
        if len(bounds) != 4 or not all(math.isfinite(v) for v in bounds):
            raise ValueError("Invalid geographic bounds.")
    except Exception as error:
        logger.exception("Unable to ingest damage raster %s.", tif_path.name)
        raise HTTPException(
            status_code=422,
            detail=f"Unable to parse damage raster {tif_path.name}: {error}",
        ) from error

    buildings_path = Path(
        os.environ.get("OVERTURE_BUILDINGS_PATH", BACKEND_DIR / "data" / "overture_buildings.geojson")
    ).expanduser()
    buildings_gdf = classify_building_footprints(str(buildings_path), damage_gdf) if buildings_path.is_file() else None

    try:
        router_inst = DisasterRouter(
            bounds=bounds,
            cache_dir=os.environ.get("OSMNX_CACHE_DIR", str(BACKEND_DIR / "cache" / "osmnx")),
            cache_ttl_hours=float(os.environ.get("OSMNX_CACHE_TTL_HOURS", "24")),
        )
    except Exception as error:
        logger.exception("Unable to initialize road network during assessment ingest.")
        raise HTTPException(
            status_code=503,
            detail="Unable to load OpenStreetMap road network for the ingested assessment bounds.",
        ) from error

    blocked_road_segments = apply_risk_aware_penalties(router_inst, damage_gdf)
    provenance = _extract_provenance_from_metadata(meta_path, raster_summary, req.provenance)

    responder_bases = [tuple(pt) for pt in req.responder_bases] if req.responder_bases else None
    engine = SeverityAssessmentEngine(default_cell_size_m=req.cell_size_m)
    min_lon, min_lat, max_lon, max_lat = bounds
    map_center = [(min_lat + max_lat) / 2, (min_lon + max_lon) / 2]

    init_state(
        router_inst,
        damage_gdf,
        map_center,
        buildings_gdf,
        router_inst.critical_infrastructure,
        severity_engine_inst=engine,
        imagery_provenance=provenance,
        run_assessment=False,
    )
    eval_gdf = buildings_gdf if buildings_gdf is not None else damage_gdf
    assessment = engine.assess(
        damage_gdf=eval_gdf,
        router=router_inst,
        critical_infrastructure=router_inst.critical_infrastructure,
        responder_bases=responder_bases,
    )
    with _app_state_lock:
        app_state["latest_assessment"] = assessment

    return {
        "status": "SUCCESS",
        "tif_filename": tif_path.name,
        "processed_features": len(damage_gdf),
        "blocked_road_segments": blocked_road_segments,
        "provenance": provenance,
        "assessment_summary": assessment.get("summary", {}),
    }

    