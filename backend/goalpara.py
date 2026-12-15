"""Offline Goalpara exercise backed by the saved assessment and OSM graph."""
import heapq
import json
import math
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

AREA = "26.1800,90.6220"
RUNS = Path(__file__).resolve().parent / "saved_runs"


def segment(a, b, key):
    return "-".join((*sorted((a, b)), key))


@lru_cache(maxsize=1)
def load():
    ns = {"g": "http://graphml.graphdrawing.org/xmlns"}
    root = ElementTree.parse(RUNS / "osm_cache/roads-97e6f629a183d483ebf2db44.graphml").getroot()
    keys = {item.get("id"): item.get("attr.name") for item in root.findall("g:key", ns)}
    graph = root.find("g:graph", ns)

    def data(item):
        return {keys[entry.get("key")]: entry.text for entry in item}

    nodes = {}
    for item in graph.findall("g:node", ns):
        props = data(item)
        nodes[item.get("id")] = [float(props["x"]), float(props["y"])]
    edges = []
    for item in graph.findall("g:edge", ns):
        a, b, key = (item.get(field) for field in ("source", "target", "id"))
        props = data(item)
        line = props.get("geometry")
        points = ([list(map(float, pair.split())) for pair in line.split("(")[1].rstrip(")").split(",")]
                  if line else [nodes[a], nodes[b]])
        if math.dist(points[-1], nodes[a]) < math.dist(points[0], nodes[a]):
            points.reverse()
        edges.append((a, b, segment(a, b, key), float(props["length"]), points))

    source = RUNS / "705b8c64c6a74a00bd0efc545672fab0/map.geojson"
    features = json.loads(source.read_text(encoding="utf-8"))["features"]
    blocked = set()
    layers = []
    for feature in features:
        p = feature["properties"]
        shape = feature["geometry"]
        coords = shape["coordinates"]
        if p["kind"] == "road" and p.get("is_blocked") and shape["type"] == "LineString":
            blocked.add(frozenset((tuple(coords[0]), tuple(coords[-1]))))
        for rings in {"Polygon": [coords], "MultiPolygon": coords}.get(shape["type"], []):
            kind = {"severity": "zone", "damage": "building", "debris": "debris",
                    "facility": "infrastructure"}.get(p["kind"])
            if kind:
                layers.append({**p, "kind": kind, "points": rings[0], "holes": rings[1:],
                               "damage": p.get("damage_class"), "footprint": False,
                               "zone": p.get("severity_zone"), "score": p.get("severity_score"),
                               "total": p.get("total_buildings"),
                               "damaged": sum(p.get(key, 0) for key in ("minor_damage_count", "major_damage_count", "destroyed_building_count")),
                               "isolation": p.get("isolation_status")})
    estimated = {key for a, b, key, _, _ in edges
                 if frozenset((tuple(nodes[a]), tuple(nodes[b]))) in blocked}
    return nodes, edges, estimated, layers


def nearest(nodes, point):
    x, y = map(float, point)
    if not (90.615 <= x <= 90.630 and 26.174 <= y <= 26.188):
        raise ValueError("Select a pin inside the Goalpara exercise area.")
    return min(nodes, key=lambda n: math.hypot((nodes[n][0]-x)*.898, nodes[n][1]-y))


def snapshot(reports):
    nodes, edges, estimated, layers = load()
    active = {row["road"]: row["status"] for row in reports
              if row["status"] in ("pending", "confirmed")}
    roads = {}
    for _, _, key, _, points in edges:
        status = active.get(key, "estimated" if key in estimated else "open")
        roads[key] = {"id": key, "points": points, "status": status}
    return list(roads.values()), facilities(nodes), layers


def facilities(nodes):
    node = nearest(nodes, [90.6245, 26.1775])
    return [{"name": "Exercise medical handoff", "type": "Simulated medical destination",
             "node": node, "point": nodes[node]}]


def route(origin, destination, closed):
    nodes, edges, estimated, _ = load()
    start = nearest(nodes, origin)
    targets = ({nearest(nodes, destination)} if destination is not None else
               {facility["node"] for facility in facilities(nodes)})
    queue = [(0, start, [nodes[start]], [])]
    visited = set()
    while queue:
        cost, current, line, links = heapq.heappop(queue)
        if current in visited:
            continue
        visited.add(current)
        if current in targets:
            return {"points": line, "reachable": True, "distance_m": round(cost), "roads": links}
        for a, b, key, length, geometry in edges:
            if a == current and b not in visited and key not in estimated and key not in closed:
                heapq.heappush(queue, (cost + length, b, line + geometry[1:], links + [key]))
    return {"points": [], "reachable": False, "roads": []}
