"""Small standard-library HTTP server for the single-page assessment UI."""

from __future__ import annotations

import argparse
import json
import logging
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from src.application.dataset import ROOT
from src.application.result_store import OUTPUT_ROOT, list_ready_events
from src.application.service import analyze_event

WEB_ROOT = ROOT / "web"
LOGGER = logging.getLogger("disaster-assessment")


class AssessmentHandler(BaseHTTPRequestHandler):
    """Serve the web page, local output images, and assessment API."""

    def do_GET(self) -> None:
        request = urlparse(self.path)
        if request.path == "/api/events":
            self._send_json({"events": list_ready_events()})
        elif request.path == "/":
            self._send_file(WEB_ROOT / "index.html", WEB_ROOT)
        elif request.path in ("/app.js", "/styles.css"):
            self._send_file(WEB_ROOT / request.path.lstrip("/"), WEB_ROOT)
        elif request.path.startswith("/files/"):
            relative = Path(unquote(request.path.removeprefix("/files/")))
            self._send_file(ROOT / relative, OUTPUT_ROOT)
        else:
            self.send_error(404, "Not found")

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/analyse":
            self.send_error(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1024:
                raise ValueError("Request body must contain a disaster event ID.")
            payload = json.loads(self.rfile.read(length))
            event_id = payload.get("event_id")
            if not isinstance(event_id, str):
                raise ValueError("event_id must be a string.")
            self._send_json(analyze_event(event_id))
        except (json.JSONDecodeError, ValueError, KeyError) as error:
            self._send_json({"error": str(error)}, status=400)
        except Exception:
            LOGGER.exception("Disaster assessment failed")
            self._send_json({"error": "Assessment failed unexpectedly. Check the server log."}, status=500)

    def _send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path: Path, allowed_root: Path) -> None:
        resolved = path.resolve()
        root = allowed_root.resolve()
        if not resolved.is_relative_to(root) or not resolved.is_file():
            self.send_error(404, "File not found")
            return
        content = resolved.read_bytes()
        content_type = mimetypes.guess_type(resolved.name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format_string: str, *args) -> None:
        LOGGER.info("%s - %s", self.address_string(), format_string % args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the xBD-S12 disaster damage assessment page.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    server = ThreadingHTTPServer((args.host, args.port), AssessmentHandler)
    LOGGER.info("Disaster Damage Assessment available at http://%s:%s", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Stopping assessment server")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()