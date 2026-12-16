"""Calculate safe routes from the road features in an assessment map."""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence

RISK_MULTIPLIERS = {
    "low": 1.0,
    "moderate": 2.0,
    "high": 4.0,
}
EARTH_RADIUS_METERS = 6_371_008.8


def _coordinate(value, name: str) -> tuple[float, float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) < 2:
        raise ValueError(f"{name} must be [longitude, latitude].")
    longitude, latitude = float(value[0]), float(value[1])
    if not math.isfinite(longitude) or not math.isfinite(latitude):
        raise ValueError(f"{name} coordinates must be finite.")
    if not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
        raise ValueError(f"{name} is outside WGS84 coordinate limits.")
    return longitude, latitude


def _distance_m(first: tuple[float, float], second: tuple[float, float]) -> float:
    lon1, lat1 = map(math.radians, first)
    lon2, lat2 = map(math.radians, second)
    delta_lon, delta_lat = lon2 - lon1, lat2 - lat1
    value = math.sin(delta_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    return 2 * EARTH_RADIUS_METERS * math.asin(min(1.0, math.sqrt(value)))


def _node_key(coordinate: tuple[float, float]) -> tuple[float, float]:
    return round(coordinate[0], 7), round(coordinate[1], 7)


def _line_parts(geometry: Mapping):
    geometry_type = geometry.get("type")
    coordinates = geometry.get("coordinates")
    if geometry_type == "LineString" and isinstance(coordinates, list):
        return [coordinates]
    if geometry_type == "MultiLineString" and isinstance(coordinates, list):
        return coordinates
    return []


def _is_blocked(properties: Mapping) -> bool:
    blocked = properties.get("is_blocked", False)
    if isinstance(blocked, str):
        blocked = blocked.strip().lower() in {"true", "1", "yes"}
    return bool(blocked) or str(properties.get("risk_level", "")).lower() == "blocked"


def _road_graph(features):
    adjacency = defaultdict(list)
    node_coordinates = {}
    segment_count = 0

    for feature_index, feature in enumerate(features):
        properties = feature.get("properties") or {}
        if properties.get("kind") != "road" or _is_blocked(properties):
            continue

        parts = [
            [_coordinate(point, f"road feature {feature_index}") for point in part]
            for part in _line_parts(feature.get("geometry") or {})
        ]
        parts = [part for part in parts if len(part) >= 2]
        if not parts:
            continue

        all_segment_lengths = [
            _distance_m(start, end)
            for part in parts
            for start, end in zip(part, part[1:])
        ]
        total_geometry_length = sum(all_segment_lengths)
        if total_geometry_length <= 0:
            continue

        try:
            feature_length = float(properties.get("length", total_geometry_length))
        except (TypeError, ValueError):
            feature_length = total_geometry_length
        if not math.isfinite(feature_length) or feature_length <= 0:
            feature_length = total_geometry_length

        try:
            feature_cost = float(properties.get("adjusted_weight", feature_length))
        except (TypeError, ValueError):
            feature_cost = feature_length
        if not math.isfinite(feature_cost) or feature_cost <= 0:
            feature_cost = feature_length
        if "adjusted_weight" not in properties:
            risk = str(properties.get("risk_level", "low")).lower()
            feature_cost *= RISK_MULTIPLIERS.get(risk, 1.0)

        road_id = str(properties.get("road_id", feature.get("id", f"road-{feature_index}")))
        segment_index = 0
        for part in parts:
            for start, end in zip(part, part[1:]):
                segment_length = _distance_m(start, end)
                if segment_length <= 0:
                    continue
                start_key, end_key = _node_key(start), _node_key(end)
                node_coordinates[start_key] = start
                node_coordinates[end_key] = end
                adjacency[start_key].append(
                    (
                        end_key,
                        feature_cost * segment_length / total_geometry_length,
                        segment_length,
                        start,
                        end,
                        f"{road_id}:{segment_index}",
                    )
                )
                segment_index += 1
                segment_count += 1

    return adjacency, node_coordinates, segment_count


def calculate_safe_route(map_data: Mapping, origin, destination) -> dict:
    """Find a route on a saved assessment's road layer, excluding blocked edges."""
    origin = _coordinate(origin, "origin")
    destination = _coordinate(destination, "destination")
    bounds = map_data.get("bbox")
    if not isinstance(bounds, Sequence) or len(bounds) != 4:
        raise ValueError("Assessment map does not contain a valid analysis bounding box.")
    min_lon, min_lat, max_lon, max_lat = map(float, bounds)
    if (
        not all(math.isfinite(value) for value in (min_lon, min_lat, max_lon, max_lat))
        or not (-180 <= min_lon < max_lon <= 180 and -90 <= min_lat < max_lat <= 90)
    ):
        raise ValueError("Assessment map bounding box is not a valid WGS84 extent.")
    for name, point in (("origin", origin), ("destination", destination)):
        if not (min_lon <= point[0] <= max_lon and min_lat <= point[1] <= max_lat):
            raise ValueError(f"{name} must be inside the assessment bounds.")

    features = map_data.get("features")
    if not isinstance(features, list):
        raise ValueError("Assessment map features are invalid.")
    adjacency, node_coordinates, segment_count = _road_graph(features)
    if not node_coordinates:
        return {
            "status": "FAILED",
            "reason": "No usable road segments are available for this assessment.",
            "blocked_edges_excluded": True,
        }

    start = min(node_coordinates, key=lambda node: _distance_m(origin, node_coordinates[node]))
    finish = min(node_coordinates, key=lambda node: _distance_m(destination, node_coordinates[node]))
    snap_origin_m = _distance_m(origin, node_coordinates[start])
    snap_destination_m = _distance_m(destination, node_coordinates[finish])

    costs = {start: 0.0}
    previous = {}
    queue = [(0.0, start)]
    while queue:
        current_cost, current = heapq.heappop(queue)
        if current_cost != costs.get(current):
            continue
        if current == finish:
            break
        for edge in adjacency.get(current, ()):
            neighbor, edge_cost = edge[0], edge[1]
            candidate = current_cost + edge_cost
            if candidate < costs.get(neighbor, math.inf):
                costs[neighbor] = candidate
                previous[neighbor] = (current, edge)
                heapq.heappush(queue, (candidate, neighbor))

    if finish not in costs:
        return {
            "status": "FAILED",
            "reason": "No safe route exists between the selected points.",
            "blocked_edges_excluded": True,
        }

    segments = []
    current = finish
    while current != start:
        parent, edge = previous[current]
        segments.append(edge)
        current = parent
    segments.reverse()

    route_coordinates = []
    distance_m = 0.0
    road_ids = []
    for _, _, segment_distance, start_point, end_point, road_id in segments:
        if not route_coordinates:
            route_coordinates.append(list(start_point))
        route_coordinates.append(list(end_point))
        distance_m += segment_distance
        road_ids.append(road_id)

    if not route_coordinates:
        route_coordinates = [list(node_coordinates[start])]

    return {
        "status": "SUCCESS",
        "geometry": {"type": "LineString", "coordinates": route_coordinates},
        "distance_m": distance_m,
        "route_cost": costs[finish],
        "roads": road_ids,
        "road_segments": len(segments),
        "road_segments_available": segment_count,
        "origin_snap_distance_m": snap_origin_m,
        "destination_snap_distance_m": snap_destination_m,
        "blocked_edges_excluded": True,
    }
