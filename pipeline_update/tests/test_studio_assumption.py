import json
from types import SimpleNamespace

import geopandas as gpd
import networkx as nx
from shapely.geometry import box, mapping

from app.routing.road_risk_updater import update_road_weights_dynamically
from studio_report import apply_damage_assumption, update_report


def test_assumed_building_influences_roads_and_report():
    area = box(76.278, 33.378, 76.281, 33.381)
    buildings = gpd.GeoDataFrame(
        {"damage_class": ["unclassified", "intact"], "footprint": [True, True]},
        geometry=[box(76.279, 33.379, 76.2791, 33.3791),
                  box(76.280, 33.380, 76.2801, 33.3801)], crs=4326)
    live, assumed = apply_damage_assumption(buildings, live=True)
    assert assumed == 0
    assert list(live.damage_class) == ["unclassified", "intact"]
    adjusted, count = apply_damage_assumption(buildings)
    assert count == 1
    assert list(adjusted.damage_class) == ["damaged", "intact"]
    assert list(adjusted.model_damage_class) == list(buildings.damage_class) == ["unclassified", "intact"]
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    graph.add_node(1, x=76.2789, y=33.37905)
    graph.add_node(2, x=76.2792, y=33.37905)
    graph.add_edge(1, 2, length=30, weight=30)
    update_road_weights_dynamically(SimpleNamespace(graph=graph), adjusted)
    edge = graph[1][2][0]
    assert edge["is_blocked"] or edge["risk_multiplier"] > 1
    features = json.loads(adjusted.to_json())["features"]
    for feature in features:
        feature["properties"]["kind"] = "damage"
    features.extend([{"properties": {"kind": "severity"}, "geometry": mapping(area)},
                     {"properties": {"kind": "road", **edge}}])
    result = {"bbox": area.bounds, "features": features, "assumed_damaged_count": count}
    update_report(result)
    summary = result["summary"]
    assert summary["damaged_structures_count"] == summary["assumed_damaged_count"] == 1
    assert summary["intact_structures_count"] == 1
    assert summary["blocked_road_segments"] + summary["caution_road_segments"] == 1
    assert features[-2]["properties"]["severity_score"] > 0
