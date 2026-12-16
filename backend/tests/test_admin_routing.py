import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import admin


class RouteHandler:
    client_address = ("127.0.0.1", 12345)
    headers = {}
    command = "POST"

    def __init__(self):
        self.response = None

    def send_json(self, payload, status=200):
        self.response = (payload, status)


class AdminRoutingTests(unittest.TestCase):
    def test_completed_assessment_route_endpoint_uses_saved_roads(self):
        assessment_id = uuid4().hex
        route_dir = Path(tempfile.mkdtemp())
        run_dir = route_dir / assessment_id
        run_dir.mkdir()
        map_data = {
            "bbox": [0.0, 0.0, 0.02, 0.02],
            "features": [
                {
                    "type": "Feature",
                    "properties": {"kind": "road", "risk_level": "low"},
                    "geometry": {
                        "type": "LineString",
                        "coordinates": [[0.001, 0.001], [0.009, 0.001]],
                    },
                },
            ],
        }
        (run_dir / "status.json").write_text('{"state":"complete"}', encoding="utf-8")
        (run_dir / "map.geojson").write_text(json.dumps(map_data), encoding="utf-8")
        handler = RouteHandler()

        try:
            with patch.object(admin, "RUNS", route_dir), patch.object(
                admin, "SAVED", route_dir / "saved"
            ):
                admin.dispatch(
                    handler,
                    f"/admin/assessments/{assessment_id}/route",
                    {"origin": [0.001, 0.001], "destination": [0.009, 0.001]},
                )
        finally:
            for path in run_dir.iterdir():
                path.unlink()
            run_dir.rmdir()
            route_dir.rmdir()

        self.assertIsNotNone(handler.response)
        payload, status = handler.response
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "SUCCESS")
        self.assertEqual(payload["road_segments"], 1)


if __name__ == "__main__":
    unittest.main()
