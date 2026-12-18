"""Local data for the Chashoti preset where the mapped motor road ends outside the box."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "saved_runs" / "fc861fe1d368401d97b256afcfdeb852" / "imagery"
BOUNDS = (76.2725, 33.3735, 76.286, 33.385)
WARNING = ("No mapped vehicle road inside the selection. The OSM approach road ends about "
           "130 m west. Road risk and access are incomplete. Do not use for navigation or triage.")


def snapshot_router(base):
    import osmnx as ox
    import geopandas as gpd

    class SnapshotRouter(base):
        def _load_graph(self):
            graph = ox.graph_from_xml(ROOT / "chashoti.osm", simplify=False, retain_all=True)
            edges = [(u, v, k) for u, v, k, data in graph.edges(keys=True, data=True)
                     if data.get("highway") == "unclassified"
                     and all(76.2675 <= graph.nodes[i]["x"] <= 76.291
                             and 33.3685 <= graph.nodes[i]["y"] <= 33.39 for i in (u, v))]
            if not edges:
                raise ValueError("No mapped approach road in the Chashoti extract.")
            return graph.edge_subgraph(edges).copy(), "osm-approach"

        def _load_critical_infrastructure(self):
            # This extract contains no mapped critical facilities.
            return gpd.GeoDataFrame(geometry=[], crs=4326), "osm-snapshot"

    return SnapshotRouter


def mark_limited_coverage(output):
    output["routing_unavailable"] = WARNING
    if output.get("summary"):
        for key in ("blocked_road_segments", "caution_road_segments",
                    "essential_facilities_count", "essential_facilities_with_damage_overlap"):
            output["summary"][key] = None
