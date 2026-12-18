import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString

from app.routing.router import DisasterRouter


class DisasterRouterCacheTests(unittest.TestCase):
    def setUp(self):
        self.bounds = (90.0, 26.0, 90.01, 26.01)
        self.graph = nx.MultiDiGraph(crs="EPSG:4326")
        self.graph.add_node(1, x=90.001, y=26.001)
        self.graph.add_node(2, x=90.002, y=26.002)
        self.graph.add_edge(
            1,
            2,
            key=0,
            length=150.0,
            geometry=LineString([(90.001, 26.001), (90.002, 26.002)]),
        )
        self.critical = gpd.GeoDataFrame(
            {"amenity": ["hospital"], "name": ["Test Hospital"]},
            geometry=[LineString([(90.003, 26.003), (90.004, 26.004)])],
            crs="EPSG:4326",
        )

    def test_graph_and_infrastructure_are_cached_and_reused(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            with (
                patch.object(DisasterRouter, "_download_graph", return_value=self.graph) as download_graph,
                patch.object(
                    DisasterRouter,
                    "_download_critical_infrastructure",
                    return_value=self.critical,
                ) as download_critical,
            ):
                first = DisasterRouter(self.bounds, cache_dir=cache_dir)

            self.assertEqual(first.graph_source, "download")
            self.assertEqual(first.infrastructure_source, "download")
            self.assertTrue(first.graph[1][2][0]["base_weight"] == 150.0)
            download_graph.assert_called_once_with(self.bounds)
            download_critical.assert_called_once_with(self.bounds)

            with (
                patch.object(
                    DisasterRouter,
                    "_download_graph",
                    side_effect=AssertionError("fresh graph cache should be reused"),
                ),
                patch.object(
                    DisasterRouter,
                    "_download_critical_infrastructure",
                    side_effect=AssertionError("fresh infrastructure cache should be reused"),
                ),
            ):
                second = DisasterRouter(self.bounds, cache_dir=cache_dir)

            self.assertEqual(second.graph_source, "cache")
            self.assertEqual(second.infrastructure_source, "cache")
            self.assertEqual(second.graph.number_of_edges(), 1)
            self.assertEqual(second.critical_infrastructure.iloc[0]["name"], "Test Hospital")

    def test_expired_cache_is_used_if_osm_download_fails(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            with (
                patch.object(DisasterRouter, "_download_graph", return_value=self.graph),
                patch.object(
                    DisasterRouter,
                    "_download_critical_infrastructure",
                    return_value=self.critical,
                ),
            ):
                DisasterRouter(self.bounds, cache_dir=cache_dir, cache_ttl_hours=24)

            cache_files = list(Path(cache_dir).glob("*"))
            for cache_file in cache_files:
                os.utime(cache_file, (1, 1))

            with (
                patch.object(
                    DisasterRouter,
                    "_download_graph",
                    side_effect=RuntimeError("Overpass unavailable"),
                ),
                patch.object(
                    DisasterRouter,
                    "_download_critical_infrastructure",
                    side_effect=RuntimeError("Overpass unavailable"),
                ),
            ):
                router = DisasterRouter(self.bounds, cache_dir=cache_dir, cache_ttl_hours=0.001)

            self.assertEqual(router.graph_source, "stale-cache")
            self.assertEqual(router.infrastructure_source, "stale-cache")

    def test_graph_download_receives_direct_raster_bounds(self):
        with patch("app.routing.router.ox.graph_from_bbox", autospec=True, return_value=self.graph) as download:
            graph = DisasterRouter._download_graph(self.bounds)

        self.assertIs(graph, self.graph)
        download.assert_called_once_with(
            self.bounds,
            network_type="drive",
            retain_all=True,
            truncate_by_edge=True,
        )

    def test_router_starts_without_critical_infrastructure_when_download_fails(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            with (
                patch.object(DisasterRouter, "_download_graph", return_value=self.graph),
                patch.object(
                    DisasterRouter,
                    "_download_critical_infrastructure",
                    side_effect=RuntimeError("Overpass unavailable"),
                ),
                self.assertLogs("app.routing.router", level="ERROR"),
            ):
                router = DisasterRouter(self.bounds, cache_dir=cache_dir)

        self.assertEqual(router.graph_source, "download")
        self.assertEqual(router.infrastructure_source, "unavailable")
        self.assertTrue(router.critical_infrastructure.empty)
        self.assertEqual(str(router.critical_infrastructure.crs), "EPSG:4326")

    def test_invalid_raster_bounds_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "WGS84 bounding box"):
            DisasterRouter._validate_bounds((90.0, 26.0, 90.0, 26.01))


if __name__ == "__main__":
    unittest.main()
