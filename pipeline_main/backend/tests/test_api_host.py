import unittest

from app.main import app


class ApiHostTests(unittest.TestCase):
    def test_asgi_app_exposes_health_reload_and_routing_endpoints(self):
        paths = set(app.openapi()["paths"])

        self.assertIn("/health", paths)
        self.assertIn("/api/v1/reload-damage-map", paths)
        self.assertIn("/api/v1/routing/calculate", paths)
        self.assertIn("/api/v1/routing/nearest-hospital", paths)


if __name__ == "__main__":
    unittest.main()
