"""Metric-safe spatial and network analytics for enriched disaster GeoJSON."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely.geometry import box

try:
    import osmnx as ox
except ImportError:
    ox = None


def _find_nearest_nodes(graph: nx.Graph, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Find nearest graph nodes to coordinates (x, y) with osmnx or scipy KDTree fallback."""
    if ox is not None and hasattr(ox, "distance") and hasattr(ox.distance, "nearest_nodes"):
        return ox.distance.nearest_nodes(graph, x, y)

    from scipy.spatial import cKDTree
    nodes = list(graph.nodes(data=True))
    node_ids = [n for n, _ in nodes]
    coords = np.array([[float(d.get("x", 0.0)), float(d.get("y", 0.0))] for _, d in nodes])
    tree = cKDTree(coords)
    pts = np.column_stack([np.atleast_1d(x), np.atleast_1d(y)])
    _, idxs = tree.query(pts)
    res = [node_ids[i] for i in np.atleast_1d(idxs)]
    return np.array(res)

OSM_CRITICAL_TAGS = ("amenity", "emergency", "healthcare", "power", "man_made", "social_facility")
CRITICALITY_WEIGHTS = {
    "hospital": 5.0,
    "emergency": 4.0,
    "power": 3.0,
    "water": 3.0,
    "healthcare": 3.0,
    "other": 2.0,
}
DAMAGE_SEVERITY_WEIGHTS = {
    "intact": 1.0,
    "damaged": 1.5,
    "minor-damage": 1.5,
    "major-damage": 2.0,
    "destroyed": 3.0,
}


def _require_crs(frame: gpd.GeoDataFrame, name: str) -> None:
    if frame.crs is None:
        raise ValueError(f"{name} must declare a coordinate reference system.")


def metric_crs_for(*frames: gpd.GeoDataFrame) -> CRS:
    """Choose one UTM CRS covering all supplied layers."""
    geographic_frames = []
    for frame in frames:
        _require_crs(frame, "Spatial layer")
        if not frame.empty:
            geographic_frames.append(frame.to_crs(4326)[["geometry"]])

    if not geographic_frames:
        raise ValueError("At least one non-empty spatial layer is required to estimate a metric CRS.")

    combined = gpd.GeoDataFrame(
        geometry=pd.concat([frame.geometry for frame in geographic_frames], ignore_index=True),
        crs=4326,
    )
    metric_crs = combined.estimate_utm_crs()
    if metric_crs is None:
        raise ValueError("Unable to determine a metric UTM CRS for the supplied spatial layers.")
    return CRS.from_user_input(metric_crs)


def _numeric_attribute(row: pd.Series, names: Iterable[str]) -> float | None:
    for name in names:
        value = row.get(name)
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric_value) and numeric_value > 0:
            return numeric_value
    return None


def compute_debris_scatter(
    destroyed_buildings: gpd.GeoDataFrame,
    roads: gpd.GeoDataFrame,
    *,
    base_radius_m: float = 30.0,
    default_height_m: float = 10.0,
    maximum_radius_m: float = 100.0,
    probability_threshold: float = 0.25,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Estimate debris probability on nearby roads and return candidate debris buffers.

    Radius scales with height as its square root, or with estimated volume as its
    cube root. Missing or invalid dimensions use ``base_radius_m``. The reported
    probability is an exponential distance-decay estimate, not a calibrated
    physical failure probability.
    """
    if base_radius_m <= 0 or default_height_m <= 0 or maximum_radius_m < base_radius_m:
        raise ValueError("Debris radii and default height must be positive; maximum radius must cover the base radius.")
    if not 0.0 <= probability_threshold <= 1.0:
        raise ValueError("Debris probability threshold must be between 0 and 1.")
    _require_crs(roads, "Road layer")
    _require_crs(destroyed_buildings, "Destroyed-building layer")

    metric_crs = metric_crs_for(roads, destroyed_buildings)
    roads_metric = roads.to_crs(metric_crs).copy()
    destroyed_metric = destroyed_buildings.to_crs(metric_crs)
    roads_metric["debris_blockage_probability"] = 0.0
    roads_metric["debris_blocked_probabilistically"] = False
    roads_metric["debris_source_id"] = None

    buffer_rows: list[dict[str, Any]] = []
    road_index = roads_metric.sindex if not roads_metric.empty else None
    for building_index, building in destroyed_metric.iterrows():
        geometry = building.geometry
        if geometry is None or geometry.is_empty:
            continue

        volume = _numeric_attribute(building, ("volume_m3", "building_volume", "volume"))
        height = _numeric_attribute(building, ("height_m", "building_height", "height"))
        if volume is not None:
            scale = (volume / (math.pi * default_height_m**3 / 4.0)) ** (1.0 / 3.0)
        elif height is not None:
            scale = math.sqrt(height / default_height_m)
        else:
            scale = 1.0
        radius_m = min(maximum_radius_m, max(base_radius_m, base_radius_m * scale))
        debris_buffer = geometry.buffer(radius_m)
        search_radius_m = (
            radius_m * -math.log(probability_threshold)
            if probability_threshold > 0
            else math.inf
        )
        scatter_zone = geometry.buffer(search_radius_m) if math.isfinite(search_radius_m) else None
        buffer_rows.append(
            {
                "source_id": str(building.get("building_id", building.get("id", building_index))),
                "scatter_radius_m": radius_m,
                "geometry": debris_buffer,
            }
        )

        if road_index is None:
            continue
        candidate_roads = (
            road_index.query(scatter_zone, predicate="intersects")
            if scatter_zone is not None
            else range(len(roads_metric))
        )
        for road_position in candidate_roads:
            road_geometry = roads_metric.geometry.iloc[road_position]
            distance_m = road_geometry.distance(geometry)
            probability = math.exp(-distance_m / radius_m)
            if probability > roads_metric.iloc[road_position]["debris_blockage_probability"]:
                roads_metric.iloc[
                    road_position,
                    roads_metric.columns.get_loc("debris_blockage_probability"),
                ] = probability
                roads_metric.iloc[
                    road_position,
                    roads_metric.columns.get_loc("debris_source_id"),
                ] = buffer_rows[-1]["source_id"]

    roads_metric["debris_blocked_probabilistically"] = (
        roads_metric["debris_blockage_probability"] >= probability_threshold
    )
    buffers = gpd.GeoDataFrame(
        buffer_rows,
        columns=["source_id", "scatter_radius_m", "geometry"],
        geometry="geometry",
        crs=metric_crs,
    )
    return roads_metric.to_crs(roads.crs), buffers.to_crs(roads.crs)


def _criticality_for(row: pd.Series) -> tuple[float, list[str]]:
    tags: dict[str, Any] = {}
    raw_tags = row.get("tags")
    if isinstance(raw_tags, str):
        try:
            parsed_tags = json.loads(raw_tags)
        except json.JSONDecodeError:
            parsed_tags = {}
        if isinstance(parsed_tags, dict):
            tags.update(parsed_tags)
    elif isinstance(raw_tags, dict):
        tags.update(raw_tags)

    for key in OSM_CRITICAL_TAGS:
        if key in row and pd.notna(row[key]):
            tags[key] = row[key]

    weights: dict[str, float] = {}
    for key, raw_value in tags.items():
        values = raw_value if isinstance(raw_value, (list, tuple, set)) else str(raw_value).split(";")
        for raw_item in values:
            value = str(raw_item).strip().lower()
            if not value or value in {"nan", "none", "no", "false"}:
                continue
            category = (
                "hospital" if value in {"hospital", "clinic", "doctors"}
                else "emergency" if key == "emergency" or value in {"ambulance_station", "fire_station", "police", "rescue_station"}
                else "power" if key == "power"
                else "water" if value in {"water_works", "water_tower", "reservoir"}
                else "healthcare" if key == "healthcare" or value == "healthcare"
                else None
            )
            if category is not None:
                weights[category] = max(weights.get(category, 1.0), CRITICALITY_WEIGHTS[category])

    return max(weights.values(), default=1.0), sorted(weights)


def apply_infrastructure_criticality(
    buildings: gpd.GeoDataFrame,
    roads: gpd.GeoDataFrame,
    critical_infrastructure: gpd.GeoDataFrame | None,
    *,
    road_buffer_m: float = 10.0,
    point_influence_radius_m: float = 100.0,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Mark buildings and roads influenced by critical OSM infrastructure tags."""
    buildings_result = buildings.copy()
    roads_result = roads.copy()
    for frame in (buildings_result, roads_result):
        frame["criticality_weight"] = 1.0
        frame["severity_multiplier"] = 1.0
        frame["damage_severity_weight"] = 1.0
        frame["critical_infrastructure_types"] = [[] for _ in range(len(frame))]
        frame["criticality_data_available"] = (
            critical_infrastructure is not None and not critical_infrastructure.empty
        )
    if critical_infrastructure is None or critical_infrastructure.empty:
        buildings_result["criticality_weight"] = np.nan
        buildings_result["severity_multiplier"] = np.nan
        roads_result["criticality_weight"] = np.nan
        roads_result["severity_multiplier"] = np.nan
        return buildings_result, roads_result

    for frame, name in (
        (buildings_result, "Building layer"),
        (roads_result, "Road layer"),
        (critical_infrastructure, "Critical-infrastructure layer"),
    ):
        _require_crs(frame, name)
    if road_buffer_m < 0 or point_influence_radius_m < 0:
        raise ValueError("Critical-infrastructure buffers cannot be negative.")

    metric_crs = metric_crs_for(buildings_result, roads_result, critical_infrastructure)
    critical_metric = critical_infrastructure.to_crs(metric_crs).copy()
    category_data = [_criticality_for(row) for _, row in critical_metric.iterrows()]
    critical_metric["_criticality_weight"] = [item[0] for item in category_data]
    critical_metric["_criticality_types"] = [item[1] for item in category_data]
    critical_metric["_influence_geometry"] = [
        geometry.buffer(point_influence_radius_m) if geometry.geom_type in {"Point", "MultiPoint"} else geometry
        for geometry in critical_metric.geometry
    ]
    influence_index = gpd.GeoSeries(
        critical_metric["_influence_geometry"],
        index=critical_metric.index,
        crs=metric_crs,
    ).sindex

    def enrich(frame: gpd.GeoDataFrame, is_road: bool) -> gpd.GeoDataFrame:
        result = frame.to_crs(metric_crs).copy()
        buffered_geometries = result.geometry.buffer(road_buffer_m) if is_road else result.geometry
        for position, geometry in enumerate(buffered_geometries):
            weights: list[float] = []
            categories: set[str] = set()
            for candidate_position in influence_index.query(geometry, predicate="intersects"):
                feature = critical_metric.iloc[candidate_position]
                if geometry.intersects(feature["_influence_geometry"]):
                    weights.append(float(feature["_criticality_weight"]))
                    categories.update(feature["_criticality_types"])
            weight = max(weights, default=1.0)
            result.iloc[position, result.columns.get_loc("criticality_weight")] = weight
            result.iloc[position, result.columns.get_loc("critical_infrastructure_types")] = sorted(categories)
            if not is_road:
                damage_class = str(result.iloc[position].get("damage_class", "unknown"))
                severity = DAMAGE_SEVERITY_WEIGHTS.get(damage_class, 1.0)
                result.iloc[position, result.columns.get_loc("damage_severity_weight")] = severity
                result.iloc[position, result.columns.get_loc("severity_multiplier")] = severity * weight
            else:
                result.iloc[position, result.columns.get_loc("severity_multiplier")] = weight
        return result.to_crs(frame.crs)

    return enrich(buildings_result, is_road=False), enrich(roads_result, is_road=True)


def compute_network_isolation(
    targets: gpd.GeoDataFrame,
    critical_infrastructure: gpd.GeoDataFrame | None,
    graph: nx.Graph | None,
    *,
    weight: str = "length",
    reference_distance_m: float = 1000.0,
) -> gpd.GeoDataFrame:
    """Measure road-network distance from each target to its nearest critical site."""
    result = targets.copy()
    result["nearest_critical_node"] = None
    result["isolation_distance_m"] = np.nan
    result["isolation_index"] = np.nan
    result["isolation_status"] = "critical_infrastructure_unavailable"
    if targets.empty:
        return result
    if critical_infrastructure is None or critical_infrastructure.empty:
        return result
    if graph is None or graph.number_of_nodes() == 0:
        result["isolation_status"] = "road_network_unavailable"
        return result
    if reference_distance_m <= 0:
        raise ValueError("Isolation reference distance must be positive.")
    _require_crs(targets, "Isolation target layer")
    _require_crs(critical_infrastructure, "Critical-infrastructure layer")
    graph_crs = CRS.from_user_input(graph.graph.get("crs", "EPSG:4326"))
    critical_points = critical_infrastructure.geometry.representative_point()
    infra_graph = critical_points.to_crs(graph_crs)
    critical_nodes = _find_nearest_nodes(
        graph,
        infra_graph.x.to_numpy(),
        infra_graph.y.to_numpy(),
    )
    critical_node_to_ids: dict[Any, list[str]] = {}
    for position, node in enumerate(np.atleast_1d(critical_nodes)):
        identifier = str(
            critical_infrastructure.iloc[position].get(
                "osmid",
                critical_infrastructure.iloc[position].get("id", position),
            )
        )
        critical_node_to_ids.setdefault(node, []).append(identifier)

    safe_graph = graph.copy()
    if safe_graph.is_multigraph():
        safe_graph.remove_edges_from(
            (u, v, key)
            for u, v, key, data in graph.edges(keys=True, data=True)
            if data.get("is_blocked", False)
        )
    else:
        safe_graph.remove_edges_from(
            (u, v) for u, v, data in graph.edges(data=True) if data.get("is_blocked", False)
        )
    reverse_graph = safe_graph.reverse(copy=False) if safe_graph.is_directed() else safe_graph
    distance_by_node, path_by_node = nx.multi_source_dijkstra(
        reverse_graph,
        sources=list(critical_node_to_ids),
        weight=weight,
    )

    targets_graph = targets.geometry.representative_point().to_crs(graph_crs)
    target_nodes = _find_nearest_nodes(
        graph,
        targets_graph.x.to_numpy(),
        targets_graph.y.to_numpy(),
    )
    for position, target_node in enumerate(np.atleast_1d(target_nodes)):
        distance = distance_by_node.get(target_node)
        if distance is None:
            result.iloc[position, result.columns.get_loc("isolation_status")] = "unreachable"
            result.iloc[position, result.columns.get_loc("isolation_index")] = 1.0
            continue
        path = path_by_node[target_node]
        result.iloc[position, result.columns.get_loc("nearest_critical_node")] = str(
            critical_node_to_ids[path[0]][0]
        )
        result.iloc[position, result.columns.get_loc("isolation_distance_m")] = float(distance)
        result.iloc[position, result.columns.get_loc("isolation_index")] = float(
            distance / (distance + reference_distance_m)
        )
        result.iloc[position, result.columns.get_loc("isolation_status")] = "reachable"
    return result


def compute_socio_spatial_urgency(
    buildings: gpd.GeoDataFrame,
    population_density_per_km2: float | pd.Series,
    *,
    baseline_density_per_km2: float = 1000.0,
    alpha: float = 1.0,
) -> gpd.GeoDataFrame:
    """Compute the Socio-Spatial Urgency Multiplier.

    Composite scoring variable multiplying the AI structural damage classification
    by the underlying localized population density:
      Urgency = DamageSeverityScore * (1.0 + alpha * log10(max(1, PopDensity / Baseline)))
    """
    _require_crs(buildings, "Building layer")
    result = buildings.copy()
    if buildings.empty:
        result["socio_spatial_urgency"] = []
        result["population_density_per_km2"] = []
        return result

    if isinstance(population_density_per_km2, (pd.Series, np.ndarray, list)):
        densities = pd.Series(population_density_per_km2, index=buildings.index).fillna(baseline_density_per_km2)
    else:
        densities = pd.Series(float(population_density_per_km2), index=buildings.index)

    urgencies: list[float] = []
    for idx, row in result.iterrows():
        dmg_cls = str(row.get("damage_class", "damaged")).lower()
        base_severity = {
            "destroyed": 4.0,
            "major-damage": 3.0,
            "damaged": 2.0,
            "minor-damage": 1.8,
            "intact": 1.0,
            "unclassified": 1.0,
        }.get(dmg_cls, 1.5)

        pop_density = float(densities.loc[idx])
        demographic_factor = 1.0 + alpha * math.log10(max(1.0, pop_density / baseline_density_per_km2))
        urgencies.append(round(base_severity * demographic_factor, 2))

    result["population_density_per_km2"] = densities.values
    result["socio_spatial_urgency"] = urgencies
    return result


def aggregate_damage_grid(
    buildings: gpd.GeoDataFrame,
    *,
    cell_size_m: float = 100.0,
    heavy_excavation_destroyed_ratio: float = 0.25,
    minimum_destroyed_buildings: int = 3,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Aggregate intact/destroyed counts into metric grid cells and annotate buildings."""
    if cell_size_m <= 0:
        raise ValueError("Grid cell size must be positive.")
    if not 0.0 <= heavy_excavation_destroyed_ratio <= 1.0:
        raise ValueError("Heavy-excavation destroyed ratio must be between 0 and 1.")
    if minimum_destroyed_buildings < 1:
        raise ValueError("Minimum destroyed-building count must be at least one.")
    _require_crs(buildings, "Building layer")
    if buildings.empty:
        grid = gpd.GeoDataFrame(
            columns=[
                "grid_cell_id",
                "intact_building_count",
                "destroyed_building_count",
                "intact_to_destroyed_ratio",
                "destroyed_building_ratio",
                "heavy_excavation_recommended",
                "geometry",
            ],
            geometry="geometry",
            crs=buildings.crs,
        )
        return grid, buildings.copy()
    metric_crs = metric_crs_for(buildings)
    metric_buildings = buildings.to_crs(metric_crs).copy()
    bounds = metric_buildings.total_bounds
    min_x, min_y = math.floor(bounds[0] / cell_size_m) * cell_size_m, math.floor(bounds[1] / cell_size_m) * cell_size_m
    metric_buildings["_grid_col"] = np.floor(
        (metric_buildings.geometry.representative_point().x - min_x) / cell_size_m
    ).astype(int)
    metric_buildings["_grid_row"] = np.floor(
        (metric_buildings.geometry.representative_point().y - min_y) / cell_size_m
    ).astype(int)
    metric_buildings["grid_cell_id"] = (
        metric_buildings["_grid_row"].astype(str) + ":" + metric_buildings["_grid_col"].astype(str)
    )
    counts = (
        metric_buildings.groupby(["_grid_row", "_grid_col", "grid_cell_id", "damage_class"], dropna=False)
        .size()
        .unstack("damage_class", fill_value=0)
    )
    for damage_class in ("intact", "destroyed"):
        if damage_class not in counts:
            counts[damage_class] = 0
    grid_rows: list[dict[str, Any]] = []
    cell_properties: dict[str, dict[str, Any]] = {}
    for (row, column, cell_id), values in counts.groupby(level=["_grid_row", "_grid_col", "grid_cell_id"]).sum().iterrows():
        intact_count = int(values["intact"])
        destroyed_count = int(values["destroyed"])
        classified_count = intact_count + destroyed_count
        destroyed_ratio = destroyed_count / classified_count if classified_count else None
        intact_destroyed_ratio = intact_count / destroyed_count if destroyed_count else None
        machinery = (
            destroyed_count >= minimum_destroyed_buildings
            and destroyed_ratio is not None
            and destroyed_ratio >= heavy_excavation_destroyed_ratio
        )
        properties = {
            "grid_cell_id": str(cell_id),
            "intact_building_count": intact_count,
            "destroyed_building_count": destroyed_count,
            "intact_to_destroyed_ratio": intact_destroyed_ratio,
            "destroyed_building_ratio": destroyed_ratio,
            "heavy_excavation_recommended": machinery,
        }
        cell_properties[str(cell_id)] = properties
        grid_rows.append(
            {
                **properties,
                "geometry": box(
                    min_x + column * cell_size_m,
                    min_y + row * cell_size_m,
                    min_x + (column + 1) * cell_size_m,
                    min_y + (row + 1) * cell_size_m,
                ),
            }
        )

    grid = gpd.GeoDataFrame(grid_rows, geometry="geometry", crs=metric_crs)
    for key, default in (
        ("intact_building_count", 0),
        ("destroyed_building_count", 0),
        ("intact_to_destroyed_ratio", np.nan),
        ("destroyed_building_ratio", np.nan),
        ("heavy_excavation_recommended", False),
    ):
        metric_buildings[key] = metric_buildings["grid_cell_id"].map(
            {cell_id: values[key] for cell_id, values in cell_properties.items()}
        ).fillna(default)
    return grid.to_crs(buildings.crs), metric_buildings.drop(columns=["_grid_col", "_grid_row"]).to_crs(buildings.crs)
