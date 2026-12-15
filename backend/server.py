"""Shared demo state and map layers. Start with python server.py."""
import argparse
import heapq
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit, urlencode
from urllib.request import Request, urlopen

import admin
import goalpara

ROOT = Path(__file__).resolve().parent
DB = ROOT / "response.sqlite3"
ASSESSMENT = ROOT / "assessment.geojson"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def database():
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    return db


def initialize():
    with closing(database()) as db, db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY, area TEXT NOT NULL, road TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending', updated TEXT NOT NULL);
            CREATE UNIQUE INDEX IF NOT EXISTS active_report ON reports(area, road)
                WHERE status IN ('pending', 'confirmed');
            CREATE TABLE IF NOT EXISTS sos (
                id INTEGER PRIMARY KEY, area TEXT NOT NULL, lat REAL NOT NULL,
                lon REAL NOT NULL, note TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'sent',
                updated TEXT NOT NULL);
        """)


def square(lon, lat, dx, dy):
    return [[lon-dx, lat-dy], [lon+dx, lat-dy], [lon+dx, lat+dy],
            [lon-dx, lat+dy], [lon-dx, lat-dy]]


def scenario(area, closed):
    """Generate a disclosed fixture at any chosen map location."""
    lat, lon = map(float, area.split(","))
    dx = 0.0015 / max(0.15, math.cos(math.radians(lat)))
    dy = 0.0015
    nodes = [[lon + (x-1)*dx, lat + (y-1)*dy] for y in range(3) for x in range(3)]
    pairs = [(a, b) for a in range(9) for b in range(a+1, 9)
             if abs(a//3-b//3) + abs(a%3-b%3) == 1]
    roads = [{"id": f"{a}-{b}", "points": [nodes[a], nodes[b]],
              "status": "confirmed" if f"{a}-{b}" in closed else
              "estimated" if (a, b) == (4, 5) else "open"} for a, b in pairs]
    facilities = [{"name": name, "node": node, "point": nodes[node]}
                  for node, name in [(5, "Demo hospital"), (8, "Demo clinic"), (0, "Demo pharmacy")]]
    layers = []
    for index, (x, y, damaged) in enumerate([(-.55, -.5, 1), (.5, -.5, 6), (.5, .5, 7), (-.55, .5, 3), (1.55, .5, 0)]):
        center = [lon+x*dx, lat+y*dy]
        density = [700, 1600, 2800, 1000, 400][index]
        nearby = [i for i, point in enumerate(nodes)
                  if abs(point[0]-center[0]) <= 1.1*dx and abs(point[1]-center[1]) <= 1.1*dy]
        links = [road for road, pair in zip(roads, pairs) if any(i in nearby for i in pair)]
        isolation = round(sum(r["status"] != "open" for r in links)/max(1, len(links)), 2)
        facility = "Demo hospital" if index == 2 else None
        score = min(100, round(damaged * 6 * (1 + math.log10(max(1, density/1000)))
                               * (1 + 0.6*isolation) * (2 if facility else 1)))
        zone = "CRITICAL" if facility or score >= 65 else "HIGH" if score >= 40 else "MEDIUM" if score >= 18 else "LOW" if damaged else "MINIMAL"
        layers.append({"id": f"zone-{index+1}", "kind": "zone", "points": square(*center, dx*.45, dy*.43),
                       "zone": zone, "score": score, "damaged": damaged, "total": 8 if damaged else 0,
                       "population": density, "isolation": isolation, "facility": facility})
        for building in range(8 if damaged else 0):
            hx = center[0] + (building%4-1.5)*dx*.19
            hy = center[1] + (building//4-.5)*dy*.34
            layers.append({"id": f"building-{index}-{building}", "kind": "building",
                           "damage": "damaged" if building < damaged else "intact",
                           "points": square(hx, hy, dx*.044, dy*.048)})
            if building < damaged:
                rx = 30 / (111320 * max(.15, math.cos(math.radians(lat))))
                ry = 30 / 111320
                layers.append({"id": f"debris-{index}-{building}", "kind": "debris",
                               "points": [[hx + rx*math.cos(t*math.pi/12), hy + ry*math.sin(t*math.pi/12)]
                                          for t in range(25)]})
    return nodes, roads, facilities, layers


def simulated_route(nodes, roads, origin, targets):
    def distance(a, b):
        return math.hypot((a[0]-b[0])*math.cos(math.radians(a[1])), a[1]-b[1])
    start = min(range(len(nodes)), key=lambda i: distance(nodes[i], origin))
    queue = [(0, start, [start])]
    visited = set()
    while queue:
        cost, node, path = heapq.heappop(queue)
        if node in visited:
            continue
        visited.add(node)
        if node in targets:
            return [nodes[i] for i in path], node
        for road in roads:
            a, b = map(int, road["id"].split("-"))
            if road["status"] != "open" or node not in (a, b):
                continue
            other = b if node == a else a
            heapq.heappush(queue, (cost+distance(nodes[node], nodes[other]), other, path+[other]))
    return [], None


def facilities_near(lat, lon):
    query = '[out:json][timeout:12];nwr["amenity"~"^(hospital|clinic|pharmacy)$"](around:6000,%s,%s);out center 40;' % (lat, lon)
    request = Request("https://overpass-api.de/api/interpreter?" + urlencode({"data": query}),
                      headers={"User-Agent": "DisasterResponseAcademicDemo/1.0"})
    with urlopen(request, timeout=16) as response:
        elements = json.load(response)["elements"]
    results = []
    for entry in elements:
        point = entry.get("center", entry)
        if "lat" in point and "lon" in point:
            tags = entry.get("tags", {})
            results.append({"name": tags.get("name", tags.get("amenity", "Facility").title()),
                            "type": tags.get("amenity"), "point": [point["lon"], point["lat"]]})
    return sorted(results, key=lambda f: (f["point"][0]-lon)**2*math.cos(math.radians(lat))**2
                  + (f["point"][1]-lat)**2)


class Handler(BaseHTTPRequestHandler):
    def send_json(self, payload, status=200):
        data = json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Rescuer-Code")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_json({})

    def do_GET(self):
        self.handle_api()

    def do_POST(self):
        self.handle_api()

    def handle_api(self):
        try:
            self.dispatch()
        except PermissionError as error:
            self.send_json({"error": str(error)}, 403)
        except sqlite3.IntegrityError:
            self.send_json({"error": "This road already has an active report."}, 409)
        except (ValueError, KeyError, TypeError) as error:
            self.send_json({"error": str(error)}, 400)
        except OSError:
            self.send_json({"error": "The external map service is unavailable. Try again."}, 503)

    def dispatch(self):
        url = urlsplit(self.path)
        query = {key: value[0] for key, value in parse_qs(url.query).items()}
        payload = {}
        if self.command == "POST":
            payload = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 16384)))
        if url.path.startswith("/admin/"):
            admin.dispatch(self, url.path, payload)
            return
        if url.path == "/assessment":
            self.send_json(json.loads(ASSESSMENT.read_text(encoding="utf-8")) if ASSESSMENT.exists() else
                           {"type": "FeatureCollection", "features": []})
            return
        area = payload.get("area", query.get("area", "0,0"))
        lat, lon = map(float, area.split(","))
        if not (-80 <= lat <= 80 and -180 <= lon <= 180):
            raise ValueError("Choose a location within the supported map latitude.")
        simulation = payload.get("demo", query.get("demo") == "true") is True
        rescuer = self.headers.get("X-Rescuer-Code") == self.server.rescuer_code
        with closing(database()) as db, db:
            reports = [dict(r) for r in db.execute("SELECT * FROM reports WHERE area=? ORDER BY id DESC", (area,))]
            closed = {r["road"] for r in reports if r["status"] == "confirmed"}
            exercise = simulation and area == goalpara.AREA
            if exercise:
                roads, facilities, layers = goalpara.snapshot(reports)
            elif simulation:
                nodes, roads, facilities, layers = scenario(area, closed)
            if url.path == "/state":
                sos = [dict(r) for r in db.execute("SELECT * FROM sos WHERE area=? ORDER BY id DESC", (area,))] if rescuer else []
                self.send_json({"reports": reports if rescuer or exercise else [r for r in reports if r["status"] == "confirmed"],
                                "sos": sos, "roads": roads if simulation else [],
                                "layers": layers if simulation else [], "facilities": facilities if simulation else []})
            elif url.path == "/facilities":
                self.send_json({"facilities": facilities_near(lat, lon)})
            elif url.path == "/sos" and self.command == "POST":
                origin = payload["origin"]
                x, y = map(float, origin)
                if not (-180 <= x <= 180 and -90 <= y <= 90):
                    raise ValueError("Invalid SOS location.")
                item = db.execute("INSERT INTO sos(area,lat,lon,note,updated) VALUES (?,?,?,?,?)",
                                  (area, y, x, str(payload.get("note", ""))[:300], now()))
                db.commit()
                self.send_json({"id": item.lastrowid, "status": "sent"}, 201)
            elif url.path in ("/sos-status", "/accept") and self.command == "POST":
                target = int(payload["id"])
                if url.path == "/accept":
                    if not rescuer:
                        raise PermissionError("Enter the rescuer access code.")
                    changed = db.execute("UPDATE sos SET status='accepted', updated=? WHERE id=? AND area=? AND status='sent'",
                                         (now(), target, area)).rowcount
                    if not changed:
                        raise ValueError("This SOS is no longer awaiting acceptance.")
                    db.commit()
                row = db.execute("SELECT status,updated FROM sos WHERE id=? AND area=?", (target, area)).fetchone()
                self.send_json(dict(row) if row else {"status": "unknown"})
            elif url.path == "/report" and self.command == "POST":
                if not simulation or payload["road"] not in {r["id"] for r in roads if r["status"] != "estimated"}:
                    raise ValueError("Choose a road segment in the simulation.")
                db.execute("INSERT INTO reports(area,road,updated) VALUES (?,?,?)", (area, payload["road"], now()))
                db.commit()
                self.send_json({"status": "pending"}, 201)
            elif url.path == "/review" and self.command == "POST":
                if not rescuer:
                    raise PermissionError("Enter the rescuer access code.")
                status = payload["status"]
                previous = {"confirmed": "pending", "dismissed": "pending", "reopened": "confirmed"}.get(status)
                if previous is None:
                    raise ValueError("Unknown review action.")
                updated = db.execute("UPDATE reports SET status=?,updated=? WHERE area=? AND id=? AND status=?",
                                     (status, now(), area, int(payload["id"]), previous)).rowcount
                if not updated:
                    raise ValueError("This report has already changed. Refresh the map.")
                db.commit()
                self.send_json({"status": status})
            elif url.path == "/route" and self.command == "POST":
                if exercise:
                    self.send_json(goalpara.route(payload["origin"], payload.get("destination"), closed))
                    return
                if not simulation:
                    raise ValueError("Closure-aware routes are available in the simulation. Live routing is pending.")
                goal = payload.get("destination")
                if goal is None:
                    targets = {item["node"] for item in facilities if "hospital" in item["name"]}
                else:
                    targets = {min(range(len(nodes)), key=lambda i: math.dist(nodes[i], goal))}
                line, node = simulated_route(nodes, roads, payload["origin"], targets)
                self.send_json({"points": line, "reachable": node is not None})
            else:
                self.send_json({"error": "Unknown endpoint."}, 404)


if __name__ == "__main__":
    import os
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    initialize()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.rescuer_code = os.environ.get("RESPONSE_RESCUER_CODE", "demo-rescuer")
    print(f"Response API on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()
