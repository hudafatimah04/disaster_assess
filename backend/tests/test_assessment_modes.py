"""Offline contract checks for the shared assessment API and integrated GIS."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import admin


class AssessmentModes(unittest.TestCase):
    def setUp(self):
        self.presets = json.loads((admin.ROOT.parent / "website/presets.json").read_text(encoding="utf8"))

    def test_saved_presets(self):
        for key in ("palisades", "valencia"):
            preset = next(p for p in self.presets if p["key"] == key)
            run = admin.start(dict(preset, saved_only=True))
            # The API can select a newer local run. Also verify the website's bundled original.
            folder = admin.RUNS / run["id"]
            if not folder.is_dir():
                folder = admin.SAVED / run["id"]
            for source in (folder, admin.SAVED / preset["run"]):
                data = admin.read(source / "map.geojson")
                self.assertTrue(data["features"])
                self.assertFalse(data.get("experimental"))
        self.assertTrue(any("goalpara" in p["key"] for p in self.presets))

    def test_historical_optical_retry(self):
        with TemporaryDirectory() as tmp, patch.object(admin, "RUNS", Path(tmp)), \
                patch.object(admin, "ACTIVE", set()), patch.object(admin.threading, "Thread"):
            preset = next(p for p in self.presets if p["key"] == "kashmir")
            parent = admin.start(preset)["id"]
            admin.ACTIVE.clear()
            with self.assertRaises(ValueError):
                admin.start({"optical_retry": parent})
            admin.save(admin.RUNS / parent / "status.json", {"state": "failed", "optical_retry": True})
            child = admin.start({"optical_retry": parent})["id"]
            config = admin.read(admin.RUNS / child / "request.json")
            self.assertEqual(config["sensor_mode"], "optical_pair")
            self.assertTrue(config["allow_unvalidated_sar_placeholder"])
            self.assertEqual(config["min_aoi_valid_percent"], 90)
            self.assertEqual(config["post_date_range"], preset["after"])
            self.assertEqual(config["pre_date_range"], preset["before"])
            self.assertEqual(config["aoi"], preset["bounds"])
            self.assertFalse(admin.read(admin.RUNS / parent / "request.json")["allow_unvalidated_sar_placeholder"])

    def test_request_modes_and_preview_reopen(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(admin, "RUNS", Path(tmp)),
            patch.object(admin, "ACTIVE", set()),
            patch.object(admin.threading, "Thread"),
        ):
            for mode in ("paired", "sar_pair", "optical_pair"):
                payload = dict(self.presets[0], sensor_mode=mode, allow_unvalidated_sar_placeholder=True)
                folder = admin.RUNS / admin.start(payload)["id"]
                admin.ACTIVE.clear()
                config = admin.read(folder / "request.json")
                self.assertEqual(config["sensor_mode"], mode)
                self.assertEqual(config["allow_unvalidated_sar_placeholder"], mode == "optical_pair")
                self.assertEqual(config["pre_date_range"], payload["before"])
            self.assertEqual(config["selection_policy"], "latest_valid")
            self.assertFalse(config["force_full_predictions"])
            admin.save(folder / "map.geojson", {"experimental": True})
            admin.save(folder / "status.json", {"state": "complete"})
            self.assertEqual(admin.start(dict(payload, saved_only=True))["id"], folder.name)
            with self.assertRaisesRegex(ValueError, "Experimental"):
                admin.route_assessment(folder.name, {})
