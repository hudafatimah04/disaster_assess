import unittest

try:
    from src.application.dataset import list_events
    from src.application.result_store import list_ready_events
    from src.application.service import analyze_event
    _SRC_AVAILABLE = True
except ImportError:
    _SRC_AVAILABLE = False


@unittest.skipIf(not _SRC_AVAILABLE, "src.application dependencies (rasterio) not installed in current environment")
class AssessmentServiceTests(unittest.TestCase):
    def test_all_metadata_events_are_available(self):
        events = list_events()
        self.assertEqual(len(events), 16)
        self.assertIn("nepal-flooding", {event["id"] for event in events})

    def test_only_events_with_ready_results_are_listed_for_selection(self):
        events = list_ready_events()
        self.assertEqual(
            [(event["id"], event["patch_count"]) for event in events],
            [
                ("hurricane-matthew", 3),
                ("nepal-flooding", 1),
                ("santa-rosa-wildfire", 3),
            ],
        )

    def test_nepal_results_are_deduplicated_and_read_from_rasters(self):
        result = analyze_event("nepal-flooding")
        self.assertEqual(result["patches_found"], 619)
        self.assertEqual(result["processed_count"], 1)
        self.assertEqual(result["newly_processed_count"], 0)
        self.assertEqual([patch["uid"] for patch in result["results"]], ["nepal-flooding_00000209"])
        self.assertEqual(
            result["results"][0]["pixel_counts"],
            {"background": 11225, "intact": 4161, "damaged": 998, "masked": 0},
        )

    def test_santa_rosa_has_three_saved_patch_results(self):
        result = analyze_event("santa-rosa-wildfire")
        self.assertEqual(result["processed_count"], 3)
        self.assertEqual(result["newly_processed_count"], 0)

    def test_hurricane_matthew_has_three_saved_patch_results(self):
        result = analyze_event("hurricane-matthew")
        self.assertEqual(result["processed_count"], 3)
        self.assertEqual(result["newly_processed_count"], 0)

    def test_event_without_local_data_is_reported_as_unavailable(self):
        result = analyze_event("guatemala-volcano")
        self.assertEqual(result["patches_found"], 28)
        self.assertEqual(result["processed_count"], 0)
        self.assertEqual(result["skipped_count"], 28)
        self.assertIn("Missing local satellite input(s)", result["skipped"][0]["reason"])

    def test_unknown_event_fails_clearly(self):
        with self.assertRaisesRegex(KeyError, "Unknown disaster event"):
            analyze_event("not-a-real-event")


if __name__ == "__main__":
    unittest.main()