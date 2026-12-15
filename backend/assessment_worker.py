"""Run Main's model pipeline and publish the severity result for Flutter."""
import importlib.util
import logging
import os
import sys
from pathlib import Path

from admin import read, save

main, folder = (Path(value).resolve() for value in sys.argv[1:3])
sys.path[:0] = [str(main), str(main / "backend")]
step = 0


def update(index, message, state="running"):
    global step
    step = index
    save(folder / "status.json", {"step": index, "message": message, "state": state})


class PipelineProgress(logging.Handler):
    def emit(self, record):
        message = record.getMessage()
        if message.startswith("Local discovery completed"):
            decision = record.args if isinstance(record.args, dict) else record.args[0]
            reused = ", ".join(item["role"] for item in decision["reused"])
            missing = ", ".join(decision["missing"] + decision["replacement_required"])
            details = f"Reusing local imagery: {reused}. " if reused else ""
            details += f"Searching online for: {missing}." if missing else "All required imagery is available locally."
            update(2, details)
        elif message.startswith("Acquisition completed"):
            update(3, "Aligning and validating the satellite rasters.")
        elif message.startswith("Using a ") and "clear area for inference" in message:
            update(4, message)
        elif message.startswith("Unified preprocessing"):
            update(4, "Running xBD-S12 building damage inference.")


def reject_unusable_optical(result, manager):
    errors = result.get("stages", {}).get("preprocessing", {}).get("errors", [])
    roles = [role for role in ("s2_pre", "s2_post") if any(
        f"{role} has no valid pixels after AOI, source nodata, and SCL masking" in error
        for error in errors
    )]
    if not roles or not result.get("acquisition_manifest"):
        return []
    acquired = read(Path(result["acquisition_manifest"]))
    for role in roles:
        item = acquired["inputs"][role]
        manager.rejected_local_paths.add(Path(item["path"]).resolve())
        manager.rejected_scene_ids.update(item["scene_ids"])
    return roles


def run(saved_report=None):
    dependencies = ("rasterio", "geopandas", "torch", "ee", "geemap", "torchgeo",
                    "segmentation_models_pytorch", "osmnx")
    missing = [name for name in dependencies if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError("Assessment Python is missing: " + ", ".join(missing) +
                           ". Set ASSESSMENT_PYTHON to the Python environment for Main.")
    from app.engine.severity_engine import SeverityAssessmentEngine
    from app.gis.population import PopulationDataProvider
    from app.gis.raster_parser import parse_damage_geotiff
    from app.routing.road_risk_updater import extract_graph_edges_as_gdf
    from app.routing.router import DisasterRouter
    import json

    class AssessmentPopulation(PopulationDataProvider):
        def fetch_or_estimate_population_grid(self, bounds, grid_cell_size_m=100, buildings_gdf=None):
            raster = os.environ.get("POPULATION_RASTER_PATH")
            if raster:
                grid = self._sample_from_local_raster(Path(raster), bounds, grid_cell_size_m)
                if grid is None:
                    raise ValueError("The configured population raster could not be sampled for this area.")
                return grid
            grid = self._generate_demographic_model_grid(bounds, grid_cell_size_m)
            # The engine uses 1,000 as its neutral multiplier. Suppress the placeholder values in output.
            grid["population_density_per_km2"] = 1000.0
            grid["estimated_cell_population"] = 0
            return grid

    config = read(folder / "request.json")
    if saved_report is not None:
        if not saved_report.is_relative_to(folder):
            raise ValueError("The saved pipeline report must belong to this assessment.")
        result = read(saved_report)
    else:
        from src.application.cli import load_disaster_request
        from src.application.disaster_pipeline import DisasterPipeline
        request = load_disaster_request(folder / "request.json")
        if "max_cloud_cover" not in config:
            request.max_cloud_cover = 65.0
        previous_downloads = sorted(
            (path for path in folder.parent.glob("*/pipeline/*/acquisition") if path.is_dir()),
            reverse=True,
        )
        request.local_data_dirs = tuple(dict.fromkeys([*request.local_data_dirs, *map(str, previous_downloads)]))
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger("src.application.disaster_pipeline")
        logger.addHandler(PipelineProgress())
        update(1, "Checking for local imagery that matches the area and dates.")
        pipeline = DisasterPipeline(request, allow_clear_crop=True)
        for report in folder.parent.glob("*/pipeline/*/assessment_run*.json"):
            try:
                previous = read(report)
                if previous.get("request", {}).get("aoi") != request.to_dict().get("aoi"):
                    continue
                reject_unusable_optical(previous, pipeline.manager)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        reuse = {}
        previous_preparations = sorted(
            folder.parent.glob("*/pipeline/*/preprocessed/preprocessing_manifest.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        for preparation in previous_preparations:
            if folder in preparation.parents:
                continue
            previous_run = preparation.parents[3]
            try:
                previous = read(previous_run / "request.json")
                if any(previous.get(field) != config.get(field) for field in (
                    "location", "aoi", "aoi_crs", "pre_date_range", "post_date_range", "max_cloud_cover",
                )):
                    continue
                manifest = preparation.parent.parent / "acquisition_manifest.json"
                pipeline.preprocessing._validate_manifest_request(manifest)
                pipeline._prepare_or_reuse(manifest, preparation.parent)
                reuse = {"acquisition_manifest": manifest, "prepared_output_dir": preparation.parent}
                update(3, "Reusing the verified aligned imagery from a previous run.")
                break
            except (OSError, ValueError, KeyError, TypeError):
                continue
        original_workspace = request.event_workspace
        for attempt in range(4):
            result = pipeline.run(**reuse)
            rejected = reject_unusable_optical(result, pipeline.manager)
            if not rejected or attempt == 3:
                break
            update(2, f"Looking for a replacement optical image for {', '.join(rejected)}.")
            acquisition = Path(request.event_workspace) / "acquisition"
            request.local_data_dirs = tuple(dict.fromkeys([*request.local_data_dirs, str(acquisition)]))
            request.event_workspace = original_workspace.with_name(f"{original_workspace.name}-retry-{attempt + 1}")
            replacement = DisasterPipeline(request, allow_clear_crop=True)
            replacement.manager.rejected_local_paths.update(pipeline.manager.rejected_local_paths)
            replacement.manager.rejected_scene_ids.update(pipeline.manager.rejected_scene_ids)
            pipeline, reuse = replacement, {}
    if not result["inference_executed"] or not result["prediction_paths"]:
        messages = []
        for name, stage in result["stages"].items():
            if stage["status"] in ("failed", "blocked"):
                detail = stage.get("errors") or stage.get("reason") or stage["status"]
                messages.append(f"{name}: {detail}")
        raise RuntimeError(" | ".join(messages) or "Inference did not produce a GeoTIFF.")

    update(5, "Reading the AI GeoTIFF and loading OpenStreetMap roads and facilities.")
    damage = parse_damage_geotiff(result["prediction_paths"][0], allow_empty=True)
    bounds = tuple(config["aoi"])
    features = []
    summary = {}
    notes = [] if not damage.empty else ["The model predicted no building polygons in the assessed area."]
    if result["stages"]["inference"]["metadata"].get("clear_area_crop"):
        import rasterio
        from rasterio.warp import transform_bounds
        with rasterio.open(result["prediction_paths"][0]) as prediction:
            bounds = transform_bounds(prediction.crs, "EPSG:4326", *prediction.bounds)
        notes.append("AI and severity cover only the cloud-free patch shared by all four images.")

    def add(collection, kind):
        for feature in collection["features"]:
            feature["properties"]["kind"] = kind
            features.append(feature)

    add(json.loads(damage.to_json()), "damage")

    def publish():
        save(folder / "map.geojson", {
            "type": "FeatureCollection", "features": features, "bbox": bounds,
            "summary": summary, "notes": notes, "location": config["location"],
        })

    publish()
    if saved_report is not None:
        class CachedRouter(DisasterRouter):
            @staticmethod
            def _download_graph(bounds):
                raise RuntimeError("Cached road graph required for offline recovery.")

            @staticmethod
            def _download_critical_infrastructure(bounds):
                raise RuntimeError("Cached infrastructure required for offline recovery.")

        router = CachedRouter(bounds=bounds, cache_dir=folder.parent / "osm_cache", cache_ttl_hours=float("inf"))
    else:
        router = DisasterRouter(bounds=bounds, cache_dir=folder.parent / "osm_cache")
    if router.graph_source == "fallback-grid":
        raise RuntimeError("OpenStreetMap roads were unavailable. AI damage is available. Severity needs a real road network.")
    update(6, "Calculating severity, debris estimates and road risk.")
    assessment = SeverityAssessmentEngine(population_provider=AssessmentPopulation()).assess(
        damage_gdf=damage, router=router, bounds=bounds,
    )
    summary.update(assessment["summary"])
    zones = assessment["severity_grid_geojson"]
    if not os.environ.get("POPULATION_RASTER_PATH"):
        notes.append("Population raster unavailable. Population weighting is neutral and population counts are omitted.")
        summary.pop("estimated_population_in_hazard_zones", None)
        for feature in zones["features"]:
            feature["properties"].pop("population_density_per_km2", None)
            feature["properties"].pop("estimated_cell_population", None)
    add(zones, "severity")
    add(assessment["debris_buffers_geojson"], "debris")
    infra = router.critical_infrastructure
    if infra is not None and not infra.empty:
        add(json.loads(infra.to_crs(4326).to_json()), "facility")
    else:
        notes.append("OpenStreetMap returned no critical facilities for this area.")
    roads = extract_graph_edges_as_gdf(router.graph)
    if not roads.empty:
        columns = [name for name in ("name", "is_blocked", "risk_level", "geometry") if name in roads]
        add(json.loads(roads[columns].to_crs(4326).to_json()), "road")
    publish()
    update(7, "Damage and severity layers are ready.", "complete")


if __name__ == "__main__":
    try:
        run(Path(sys.argv[4]).resolve() if sys.argv[3:4] == ["--resume-severity"] else None)
    except Exception as error:
        logging.exception("Assessment failed")
        update(step, str(error), "failed")
        sys.exit(1)

