import hashlib
import inspect
import json
import logging
import math
import os
import tempfile
import time
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
from pyproj import CRS, Transformer
from shapely.geometry import Point

try:
    import osmnx as ox
except ImportError:
    class _DummyOSMnx:
        @staticmethod
        def graph_from_bbox(bbox=None, network_type="drive", retain_all=True, truncate_by_edge=True, **kwargs):
            raise RuntimeError("OSMnx is not installed.")
        @staticmethod
        def features_from_bbox(bbox=None, tags=None, **kwargs):
            raise RuntimeError("OSMnx is not installed.")
        class distance:
            @staticmethod
            def nearest_nodes(*args, **kwargs):
                raise RuntimeError("OSMnx is not installed.")
    ox = _DummyOSMnx()

from app.gis.spatial_analytics import OSM_CRITICAL_TAGS, _find_nearest_nodes

logger = logging.getLogger(__name__)
NETWORK_TYPE = "drive"
CRITICAL_TAGS = OSM_CRITICAL_TAGS


class DisasterRouter:
    def __init__(
        self,
        bounds: tuple[float, float, float, float],
        cache_dir: str | Path | None = None,
        cache_ttl_hours: float = 24.0,
    ):
        self.bounds = self._validate_bounds(bounds)
        if cache_ttl_hours <= 0:
            raise ValueError("OSM graph cache TTL must be positive.")
        self.cache_ttl_seconds = cache_ttl_hours * 3600
        self.cache_dir = Path(
            cache_dir
            or os.environ.get(
                "OSMNX_CACHE_DIR",
                Path(__file__).resolve().parents[2] / "cache" / "osmnx",
            )
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.graph, self.graph_source = self._load_graph()
        self.critical_infrastructure, self.infrastructure_source = self._load_critical_infrastructure()

        edge_iter = self.graph.edges(keys=True, data=True) if self.graph.is_multigraph() else (
            (u, v, 0, d) for u, v, d in self.graph.edges(data=True)
        )
        for _, _, _, data in edge_iter:
            base_weight = data.get("travel_time", data.get("length", 1.0))
            data["base_weight"] = float(base_weight)
            data["adjusted_weight"] = float(base_weight)
            data["risk_multiplier"] = 1.0
            data["risk_level"] = "low"
            data["is_blocked"] = False

    @staticmethod
    def _validate_bounds(bounds):
        if len(bounds) != 4:
            raise ValueError("Bounds must be (min_lon, min_lat, max_lon, max_lat) in EPSG:4326.")
        min_lon, min_lat, max_lon, max_lat = map(float, bounds)
        if not all(math.isfinite(value) for value in (min_lon, min_lat, max_lon, max_lat)):
            raise ValueError("OSM bounds must contain finite coordinates.")
        if not (-180 <= min_lon < max_lon <= 180 and -90 <= min_lat < max_lat <= 90):
            raise ValueError("Bounds must be a non-empty WGS84 bounding box.")
        return min_lon, min_lat, max_lon, max_lat

    def _cache_key(self, kind, options):
        cache_parameters = {
            "kind": kind,
            "bounds": [round(value, 8) for value in self.bounds],
            "options": options,
        }
        digest = hashlib.sha256(
            json.dumps(cache_parameters, sort_keys=True).encode("utf-8")
        ).hexdigest()[:24]
        return digest

    def _is_cache_fresh(self, path):
        return path.exists() and time.time() - path.stat().st_mtime <= self.cache_ttl_seconds

    def _graph_cache_path(self):
        cache_key = self._cache_key(
            "road-network",
            {"network_type": NETWORK_TYPE, "retain_all": True, "truncate_by_edge": True},
        )
        return self.cache_dir / f"roads-{cache_key}.graphml", cache_key

    def _feature_cache_path(self):
        cache_key = self._cache_key(
            "critical-infrastructure",
            {"tags": CRITICAL_TAGS, "filter_version": 2},
        )
        return self.cache_dir / f"infrastructure-{cache_key}.geojson", cache_key

    @staticmethod
    def _download_graph(bounds):
        if ox is None:
            raise RuntimeError("OSMnx is not installed; cannot download live OSM road graph.")
        graph_from_bbox = ox.graph_from_bbox
        parameters = inspect.signature(graph_from_bbox).parameters
        if "bbox" in parameters:
            return graph_from_bbox(
                bounds,
                network_type=NETWORK_TYPE,
                retain_all=True,
                truncate_by_edge=True,
            )

        min_lon, min_lat, max_lon, max_lat = bounds
        return graph_from_bbox(
            max_lat,
            min_lat,
            max_lon,
            min_lon,
            network_type=NETWORK_TYPE,
            retain_all=True,
            truncate_by_edge=True,
        )

    def _read_graph_cache(self, path, cache_key):
        if callable(getattr(ox, "load_graphml", None)):
            graph = ox.load_graphml(path)
        else:
            from shapely import wkt
            raw_graph = nx.read_graphml(path)
            graph = nx.MultiDiGraph(raw_graph)
            # Restore LineString geometry if serialized as string
            for u, v, k, d in graph.edges(keys=True, data=True):
                geom_val = d.get("geometry")
                if isinstance(geom_val, str) and geom_val.startswith("LINESTRING"):
                    try:
                        d["geometry"] = wkt.loads(geom_val)
                    except Exception:
                        pass
        if graph.graph.get("disaster_cache_key") != cache_key:
            raise ValueError("Cached road graph metadata does not match the requested bounding box.")
        if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
            raise ValueError("Cached road graph is empty.")
        return graph

    def _write_graph_cache(self, graph, path, cache_key):
        graph.graph["disaster_cache_key"] = cache_key
        with tempfile.NamedTemporaryFile(
            prefix=f"{path.stem}-",
            suffix=".graphml",
            dir=self.cache_dir,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
        try:
            if hasattr(ox, "save_graphml"):
                ox.save_graphml(graph, temp_path)
            else:
                # Prepare a copy for GraphML with serialized WKT geometry
                g_copy = graph.copy()
                for u, v, k, d in g_copy.edges(keys=True, data=True) if g_copy.is_multigraph() else ((u, v, 0, d) for u, v, d in g_copy.edges(data=True)):
                    geom = d.get("geometry")
                    if geom is not None and hasattr(geom, "wkt"):
                        d["geometry"] = geom.wkt
                nx.write_graphml(g_copy, temp_path)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)

    def _create_fallback_grid_graph(self):
        min_lon, min_lat, max_lon, max_lat = self.bounds
        graph = nx.MultiDiGraph(crs="EPSG:4326")
        nx_steps, ny_steps = 6, 6
        lons = np.linspace(min_lon, max_lon, nx_steps)
        lats = np.linspace(min_lat, max_lat, ny_steps)
        node_id = 1
        grid_nodes = {}
        for r, lat in enumerate(lats):
            for c, lon in enumerate(lons):
                grid_nodes[(r, c)] = node_id
                graph.add_node(node_id, x=float(lon), y=float(lat))
                node_id += 1
        for r in range(ny_steps):
            for c in range(nx_steps):
                curr = grid_nodes[(r, c)]
                if c + 1 < nx_steps:
                    nxt = grid_nodes[(r, c + 1)]
                    dist = float(abs(lons[c + 1] - lons[c]) * 111000.0)
                    graph.add_edge(curr, nxt, key=0, length=dist, travel_time=dist / 11.1)
                    graph.add_edge(nxt, curr, key=0, length=dist, travel_time=dist / 11.1)
                if r + 1 < ny_steps:
                    nxt = grid_nodes[(r + 1, c)]
                    dist = float(abs(lats[r + 1] - lats[r]) * 111000.0)
                    graph.add_edge(curr, nxt, key=0, length=dist, travel_time=dist / 11.1)
                    graph.add_edge(nxt, curr, key=0, length=dist, travel_time=dist / 11.1)
        return graph

    def _load_graph(self):
        path, cache_key = self._graph_cache_path()
        stale_graph = None
        if path.exists():
            try:
                cached_graph = self._read_graph_cache(path, cache_key)
                if self._is_cache_fresh(path):
                    logger.info("Using cached OSM road graph: %s", path)
                    return cached_graph, "cache"
                stale_graph = cached_graph
                logger.info("OSM road graph cache expired; refreshing from OpenStreetMap.")
            except Exception:
                logger.warning("Ignoring invalid OSM graph cache %s.", path, exc_info=True)

        try:
            logger.info("Downloading OSM driving graph for bbox %s.", self.bounds)
            graph = self._download_graph(self.bounds)
            if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
                raise ValueError(f"No drivable roads found within bbox {self.bounds}.")
            graph.graph["disaster_cache_key"] = cache_key
            self._write_graph_cache(graph, path, cache_key)
            return graph, "download"
        except Exception:
            if stale_graph is not None:
                logger.exception("OSM refresh failed; continuing with stale road graph cache %s.", path)
                return stale_graph, "stale-cache"
            logger.info("OSM road graph unavailable; using synthetic road grid for bbox %s.", self.bounds)
            return self._create_fallback_grid_graph(), "fallback-grid"

    @staticmethod
    def _download_critical_infrastructure(bounds):
        if ox is None:
            raise RuntimeError("OSMnx is not installed; cannot download live OSM infrastructure.")
        features_from_bbox = ox.features_from_bbox
        parameters = inspect.signature(features_from_bbox).parameters
        tags = {
            "amenity": ["hospital", "clinic", "doctors", "school", "kindergarten", "fire_station", "police"],
            "healthcare": ["hospital", "clinic", "doctors", "health_centre"],
            "emergency": ["disaster_shelter"],
            "shelter_type": ["emergency", "disaster"],
        }
        if "bbox" in parameters:
            features = features_from_bbox(bounds, tags)
        else:
            min_lon, min_lat, max_lon, max_lat = bounds
            features = features_from_bbox(max_lat, min_lat, max_lon, min_lon, tags)
        if features.crs is None and not features.empty:
            raise ValueError("Downloaded critical-infrastructure features have no CRS.")
        if features.crs is not None:
            features = features.to_crs(4326)
        return features

    def _read_infrastructure_cache(self, path, cache_key):
        with path.open(encoding="utf-8") as cache_file:
            payload = json.load(cache_file)
        if payload.get("cache_key") != cache_key:
            raise ValueError("Cached infrastructure metadata does not match the requested bounding box.")
        features = payload.get("features")
        if not isinstance(features, list):
            raise ValueError("Cached infrastructure features are invalid.")
        if features:
            return gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
        return gpd.GeoDataFrame(
            columns=[*CRITICAL_TAGS, "name", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )

    def _write_infrastructure_cache(self, features, path, cache_key):
        payload = {"cache_key": cache_key, "features": json.loads(features.to_json())["features"]}
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f"{path.stem}-",
            suffix=".geojson",
            dir=self.cache_dir,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(payload, temp_file)
        try:
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)

    def _load_critical_infrastructure(self):
        path, cache_key = self._feature_cache_path()
        stale_features = None
        if path.exists():
            try:
                cached_features = self._read_infrastructure_cache(path, cache_key)
                if self._is_cache_fresh(path):
                    logger.info("Using cached OSM critical infrastructure: %s", path)
                    return cached_features, "cache"
                stale_features = cached_features
                logger.info("OSM infrastructure cache expired; refreshing from OpenStreetMap.")
            except Exception:
                logger.warning("Ignoring invalid OSM infrastructure cache %s.", path, exc_info=True)

        try:
            logger.info("Downloading OSM critical infrastructure for bbox %s.", self.bounds)
            features = self._download_critical_infrastructure(self.bounds)
            self._write_infrastructure_cache(features, path, cache_key)
            return features, "download"
        except Exception:
            if stale_features is None:
                logger.exception(
                    "OSM critical-infrastructure download failed; continuing without facility data."
                )
                return (
                    gpd.GeoDataFrame(
                        columns=[*CRITICAL_TAGS, "name", "geometry"],
                        geometry="geometry",
                        crs="EPSG:4326",
                    ),
                    "unavailable",
                )
            logger.exception(
                "OSM infrastructure refresh failed; continuing with stale cache %s.",
                path,
            )
            return stale_features, "stale-cache"

    def calculate_route(self, origin_latlon: list[float], dest_latlon: list[float]):
        """Find a route that excludes blocked edges and follows road geometries."""
        try:
            graph_crs = CRS.from_user_input(self.graph.graph.get("crs", "EPSG:4326"))
            to_graph = Transformer.from_crs("EPSG:4326", graph_crs, always_xy=True)
            origin_x, origin_y = to_graph.transform(origin_latlon[1], origin_latlon[0])
            destination_x, destination_y = to_graph.transform(dest_latlon[1], dest_latlon[0])
            origin_node = _find_nearest_nodes(self.graph, np.array([origin_x]), np.array([origin_y]))[0]
            destination_node = _find_nearest_nodes(self.graph, np.array([destination_x]), np.array([destination_y]))[0]

            safe_graph = self.graph.copy()
            safe_graph.remove_edges_from(
                (u, v, key)
                for u, v, key, data in self.graph.edges(keys=True, data=True)
                if data.get("is_blocked", False)
                or not math.isfinite(float(data.get("adjusted_weight", data.get("length", math.inf))))
            )
            route_nodes = nx.shortest_path(
                safe_graph,
                origin_node,
                destination_node,
                weight="adjusted_weight",
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound, ValueError, TypeError) as error:
            return {"status": "FAILED", "reason": f"No safe path found: {error}"}

        to_wgs84 = Transformer.from_crs(graph_crs, "EPSG:4326", always_xy=True)
        route_coordinates = []
        distance_m = 0.0
        route_cost = 0.0
        for u, v in zip(route_nodes, route_nodes[1:]):
            edge_options = self.graph.get_edge_data(u, v)
            safe_edges = [
                data for data in edge_options.values()
                if not data.get("is_blocked", False)
                and math.isfinite(float(data.get("adjusted_weight", data.get("length", math.inf))))
            ]
            if not safe_edges:
                return {"status": "FAILED", "reason": "No safe road segment found for the selected route."}

            edge = min(safe_edges, key=lambda data: float(data.get("adjusted_weight", math.inf)))
            distance_m += float(edge.get("length", 0.0))
            route_cost += float(edge.get("adjusted_weight", edge.get("length", 0.0)))
            start_node = (float(self.graph.nodes[u]["x"]), float(self.graph.nodes[u]["y"]))
            end_node = (float(self.graph.nodes[v]["x"]), float(self.graph.nodes[v]["y"]))
            geometry = edge.get("geometry")
            coordinates = list(geometry.coords) if geometry is not None else [start_node, end_node]
            coordinates = [(float(point[0]), float(point[1])) for point in coordinates]

            if Point(coordinates[-1]).distance(Point(start_node)) < Point(coordinates[0]).distance(Point(start_node)):
                coordinates.reverse()

            if route_coordinates and Point(route_coordinates[-1]).distance(Point(coordinates[0])) < 1e-8:
                coordinates = coordinates[1:]
            route_coordinates.extend(coordinates)

        if not route_nodes:
            return {"status": "FAILED", "reason": "No safe path found."}
        if not route_coordinates:
            route_coordinates = [
                (float(self.graph.nodes[route_nodes[0]]["x"]), float(self.graph.nodes[route_nodes[0]]["y"]))
            ]

        geographic_coordinates = [list(to_wgs84.transform(x, y)) for x, y in route_coordinates]
        return {
            "status": "SUCCESS",
            "nodes_count": len(route_nodes),
            "distance_m": distance_m,
            "route_cost": route_cost,
            "geometry": {"type": "LineString", "coordinates": geographic_coordinates},
        }
