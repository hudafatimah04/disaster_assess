"""Serve the MapLibre UI and reuse the existing local assessment API and worker."""
import json
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT.parent / "backend"
sys.path.insert(0, str(BACKEND))

import admin

MAIN_PYTHON = admin.MAIN / ".venv/Scripts/python.exe"
if MAIN_PYTHON.is_file():
    os.environ.setdefault("ASSESSMENT_PYTHON", str(MAIN_PYTHON))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def send_json(self, value, status=200):
        data = json.dumps(value, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def translate_path(self, path):
        url = unquote(urlsplit(path).path)
        if url.startswith("/saved/"):
            parts = url.removeprefix("/saved/").split("/")
            if len(parts) == 2:
                key, name = parts
                preset = next((p for p in admin.read(ROOT / "presets.json") if p["key"] == key), None)
                if preset and preset.get("run"):
                    run = admin.SAVED / preset["run"]
                    target = run / name if name in ("map.geojson", "optical-before.png", "optical-after.png") else run / "imagery" / name
                    if target.resolve().is_relative_to(run.resolve()) and target.is_file():
                        return str(target)
            return str(ROOT / "missing")
        if url in ("/", "/index.html", "/studio.css", "/studio.js", "/presets.json",
                   "/research.html", "/research/style.css", "/research/palisades.png",
                   "/research/valencia.png", "/research/kashmir.png"):
            return super().translate_path(path)
        return str(ROOT / "missing")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path.startswith("/admin/"):
            self.api(path, {})
        else:
            super().do_GET()

    def do_POST(self):
        try:
            path = urlsplit(self.path).path
            if path not in ("/admin/assessments", "/admin/latest-imagery"):
                self.send_json({"error": "Unknown endpoint."}, 404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16384:
                raise ValueError("Invalid assessment request size.")
            self.api(path, json.loads(self.rfile.read(length)))
        except (ValueError, TypeError) as exc:
            self.send_json({"error": str(exc)}, 400)

    def api(self, path, payload):
        try:
            admin.dispatch(self, path, payload)
        except PermissionError as exc:
            self.send_json({"error": str(exc)}, 403)
        except (ValueError, KeyError, TypeError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except OSError as exc:
            self.send_json({"error": str(exc)}, 503)


if __name__ == "__main__":
    port = int(os.environ.get("STUDIO_PORT", "8092"))
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Disaster Assessment Studio: http://127.0.0.1:{port}", flush=True)
        server.serve_forever()
