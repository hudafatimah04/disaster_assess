"""Run Main's model pipeline and publish the severity result for Flutter."""
import importlib.util
import logging
import os
import sys
from pathlib import Path

from admin import read, save
from geojson_utils import replace_non_finite_numeric_properties
from studio_report import apply_damage_assumption, publish_previews, update_report

main, folder = (Path(value).resolve() for value in sys.argv[1:3])
# Use the updated satellite stack and the integrated footprint/severity implementation.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "pipeline_update"), str(main / "backend")]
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
    logger = logging.getLogger(__name__)
    dependencies = ("rasterio", "geopandas", "torch", "ee", "geemap", "torchgeo",
                    "segmentation_models_pytorch", "osmnx")
    config = read(folder / "request.json")
    recent = config.get("sensor_mode") == "optical_pair"
    live = bool(config.get("event_time_utc"))
    if recent or live or config.get("sensor_mode") == "paired":
        dependencies = tuple(name for name in dependencies if name not in ("ee", "geemap"))
    missing = [name for name in dependencies if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError("Assessment Python is missing: " + ", ".join(missing) +
                           ". Set ASSESSMENT_PYTHON to the Python environment for Main.")
    import json

    from app.engine.severity_engine import SeverityAssessmentEngine
    from app.gis.building_footprints import resolve_building_damage
    from app.gis.population import PopulationDataProvider
    from app.gis.raster_parser import damage_raster_bounds, parse_damage_geotiff
    from app.routing.road_risk_updater import extract_graph_edges_as_gdf
    from app.routing.router import DisasterRouter

    class AssessmentPopulation(PopulationDataProvider):
        def fetch_or_estimate_population_grid(self, bounds, grid_cell_size_m=100, buildings_gdf=None):
            grid = self._generate_demographic_model_grid(bounds, grid_cell_size_m)
            # The engine uses 1,000 as its neutral multiplier. Suppress the placeholder values in output.
            grid["population_density_per_km2"] = 1000.0
            grid["estimated_cell_population"] = 0
            return grid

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
        pipeline.manager.scl_cache = folder.parent / "scl_cache"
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
        for preparation in ([] if recent or live else previous_preparations):
            if folder in preparation.parents:
                continue
            previous_run = preparation.parents[3]
            try:
                previous = read(previous_run / "request.json")
                if any(previous.get(field) != config.get(field) for field in (
                    "sensor_mode", "selection_policy", "s2_provider", "location", "aoi", "aoi_crs", "pre_date_range", "post_date_range", "max_cloud_cover", "min_aoi_valid_percent",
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
            if live:
                request.allow_masked_pixels = request.allow_unvalidated_sar_placeholder = False
                request.force_full_predictions = True
                acquired = pipeline.run(stages=("discovery", "acquisition"))
                stage = acquired["stages"]["acquisition"]
                decision = stage["metadata"].get("decision", {})
                roles = decision.get("roles", {})
                mode = decision.get("active_sensor_mode")
                availability = []
                for role in ("s1_post", "s2_post", "s1_pre", "s2_pre"):
                    candidate = roles.get(role, {}).get("candidate") or {}
                    sensor, phase = role.split("_")
                    label = "Radar" if sensor == "s1" else "Optical"
                    when = "before" if phase == "pre" else "after"
                    availability.append(f"{label} {when}: {candidate.get('acquisition_datetime_utc') or 'unavailable'}.")
                if not acquired.get("acquisition_manifest") or mode == "sar_pair":
                    if not roles:
                        raise RuntimeError(str(acquired["stages"]["discovery"]["errors"] or stage["errors"]))
                    errors = sorted({v["reason"] for v in roles.values() if v.get("status") == "failed"})
                    if not errors:
                        raise RuntimeError(str(stage["errors"]))
                    reason = ("Radar only. No validated SAR-only model is installed." if mode == "sar_pair"
                              else "No usable verified before/after pair yet.")
                    update(2, " ".join([reason, *availability, *errors]), "waiting")
                    return
                optical = mode == "optical_pair"
                request.allow_masked_pixels = request.allow_unvalidated_sar_placeholder = optical
                request.force_full_predictions = not optical
                update(3, f"Selected {mode}. " + " | ".join(availability))
                result = pipeline.run(acquisition_manifest=acquired["acquisition_manifest"])
                result["stages"]["acquisition"]["warnings"].extend(stage["warnings"])
            else:
                result = pipeline.run(**reuse)
                if getattr(pipeline.manager, "optical_retry_available", False):
                    save(folder / "status.json", {
                        "step": 2, "state": "failed", "optical_retry": True,
                        "message": "SAR unavailable. Both optical images are ready for an unvalidated optical-only preview.",
                    })
                    return
            rejected = reject_unusable_optical(result, pipeline.manager)
            if not rejected or attempt == 3:
                break
            update(2, f"Looking for a replacement optical image for {', '.join(rejected)}.")
            acquisition = Path(request.event_workspace) / "acquisition"
            request.local_data_dirs = tuple(dict.fromkeys([*request.local_data_dirs, str(acquisition)]))
            request.event_workspace = original_workspace.with_name(f"{original_workspace.name}-retry-{attempt + 1}")
            replacement = DisasterPipeline(request, allow_clear_crop=True)
            replacement.manager.scl_cache = pipeline.manager.scl_cache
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
    damage_raster = parse_damage_geotiff(result["prediction_paths"][0], allow_empty=True)
    raster_bounds = damage_raster_bounds(result["prediction_paths"][0])
    bounds = tuple(config["aoi"])
    features = []
    summary = {}
    notes = [] if not damage_raster.empty else ["The model predicted no building polygons in the assessed area."]
    metadata = result["stages"]["inference"]["metadata"]
    experimental = recent or bool(metadata.get("experimental_sar_placeholder"))
    if live:
        notes.append(f"Disaster time {config['event_time_utc']} UTC. Selected {result.get('active_sensor_mode')}.")
    if experimental:
        notes.insert(0, "UNVALIDATED EXPERIMENTAL PREVIEW - Synthetic SAR placeholder. Visual exploration only. Do not use for severity decisions or triage.")
    inputs = read(Path(result["acquisition_manifest"]))["inputs"] if result.get("acquisition_manifest") else {}
    imagery = {}
    for role, item in inputs.items():
        imagery[role] = {key: item.get(key) for key in ("source", "acquisition_date", "acquisition_datetime_utc", "scene_ids", "freshness", "aoi_scl_coverage")}
        notes.append(f"{role}: {item.get('acquisition_datetime_utc') or item.get('acquisition_date')} - {item.get('source') or 'Local imagery'}")
    for stage in result["stages"].values():
        notes.extend(stage.get("warnings") or [])
    if metadata.get("input_imputation"):
        coverage = ", ".join(f"{role} {stats['imputed_pixel_percent']:.2f}%" for role, stats in metadata["input_imputation"].items())
        notes.append(f"Midpoint-filled pixels ({coverage}) are excluded from building classification.")
    elif metadata.get("masked_pixels"):
        notes.append(f"{metadata['masked_pixels']} masked pixels remain unknown (class 99).")
    if metadata.get("clear_area_crop"):
        bounds = raster_bounds
        notes.append("AI and severity cover only the cloud-free patch shared by all four images.")

    import chashoti
    snapshot = bounds == chashoti.BOUNDS and (chashoti.ROOT / "chashoti.osm").is_file()
    router_type = DisasterRouter
    if snapshot:
        router_type = chashoti.snapshot_router(DisasterRouter)
    elif saved_report is not None:
        class CachedRouter(DisasterRouter):
            @staticmethod
            def _download_graph(bounds):
                raise RuntimeError("Cached road graph required for offline recovery.")

            @staticmethod
            def _download_critical_infrastructure(bounds):
                raise RuntimeError("Cached infrastructure required for offline recovery.")

        router_type = CachedRouter
    osm_cache_dir = os.environ.get("OSMNX_CACHE_DIR", str(folder.parent / "osm_cache"))
    router = router_type(bounds=bounds, cache_dir=osm_cache_dir,
                         cache_ttl_hours=float("inf") if saved_report else 24)
    local_buildings = Path(os.environ.get("OVERTURE_BUILDINGS_PATH",
                           str(main / "backend" / "data" / "overture_buildings.geojson"))).expanduser()
    if snapshot:
        local_buildings = chashoti.ROOT / "buildings.geojson"
        notes.extend([chashoti.WARNING, "Road: OpenStreetMap contributors. Footprints: Microsoft Global ML Building Footprints. Building dates may differ from the flood.",
                      "ISRO comparison images are for reference only. The model used Sentinel imagery."])
    damage_buildings, footprint_source = resolve_building_damage(
        damage_raster,
        bounds=raster_bounds,
        local_path=local_buildings,
        cache_dir=router.cache_dir,
        cache_ttl_hours=router.cache_ttl_seconds / 3600,
    )
    if damage_buildings is None:
        damage = damage_raster.copy()
        damage["footprint"] = False
        logger.warning("No building footprints available; retaining polygonized raster damage regions.")
        notes.append("No building footprints were available; damage outlines show model-predicted raster regions.")
    else:
        damage = damage_buildings
        logger.info("Using %s building footprints for damage alignment.", footprint_source)
        notes.append(
            f"Building outlines use {footprint_source} footprints; damage classes are assigned by greatest overlap with model pixels."
        )

    def add(collection, kind):
        for feature in collection["features"]:
            feature["properties"]["kind"] = kind
            features.append(feature)

    damage, assumed_count = apply_damage_assumption(damage, live=live)
    if live:
        notes.append("Live assessment: unclassified buildings remain unknown and are excluded from damage and road risk calculations.")
    if assumed_count:
        notes.append(f"Scenario estimate: {assumed_count} unclassified buildings are assumed damaged "
                     "in totals, severity and road risk. These are not confirmed losses or road closures.")
    damage_columns = [name for name in ("damage_class", "model_damage_class", "footprint", "geometry") if name in damage]
    add(json.loads(damage[damage_columns].to_json()), "damage")

    def publish(final=False):
        output = {"type": "FeatureCollection", "features": features, "bbox": bounds,
                  "summary": summary, "notes": notes, "location": config["location"]}
        output.update(assumed_damaged_count=assumed_count, experimental=experimental, imagery=imagery, inference=metadata,
                      event_time_utc=config.get("event_time_utc"),
                      sensor_mode=result.get("active_sensor_mode", config.get("sensor_mode", "paired")))
        if final:
            update_report(output)
        if experimental:
            # Run the normal analysis internally but never publish actionable layers.
            output["features"] = [f for f in output["features"] if f["properties"]["kind"] == "damage"]
            output["summary"] = {}
        if final:
            if "s2_pre" in imagery and "s2_post" in imagery:
                try:
                    inputs = read(Path(result["acquisition_manifest"]))["inputs"]
                    publish_previews(output, folder, {
                        "before": inputs["s2_pre"]["path"], "after": inputs["s2_post"]["path"],
                    })
                except (KeyError, OSError, RuntimeError, ValueError):
                    logging.exception("Could not export optical previews.")
        if snapshot:
            chashoti.mark_limited_coverage(output)
            if not experimental:
                output["optical_previews"] = read(chashoti.ROOT / "references.json")
        save(folder / "map.geojson", output)

    publish()
    if router.graph_source == "fallback-grid" and experimental:
        notes.append("Roads unavailable. Severity processing skipped.")
        publish(final=True)
        update(7, notes[0], "complete")
        return
    if router.graph_source == "fallback-grid":
        raise RuntimeError("OpenStreetMap roads were unavailable. AI damage is available. Severity needs a real road network.")
    update(6, "Calculating severity, debris estimates and road risk.")
    assessment = SeverityAssessmentEngine(population_provider=AssessmentPopulation()).assess(
        damage_gdf=damage[damage["damage_class"] != "unclassified"].copy(), router=router, bounds=bounds,
    )
    summary.update(assessment["summary"])
    zones = assessment["severity_grid_geojson"]
    add(zones, "severity")
    add(assessment["debris_buffers_geojson"], "debris")
    infra = router.critical_infrastructure
    if infra is not None and not infra.empty:
        add(json.loads(infra.to_crs(4326).to_json()), "facility")
    else:
        notes.append("OpenStreetMap returned no critical facilities for this area.")
    roads = extract_graph_edges_as_gdf(router.graph)
    if not roads.empty:
        if roads.index.nlevels == 3:
            edge_ids = list(roads.index)
            roads["road_id"] = [f"{u}:{v}:{key}" for u, v, key in edge_ids]
            roads["u"] = [str(u) for u, _, _ in edge_ids]
            roads["v"] = [str(v) for _, v, _ in edge_ids]
        columns = [
            name
            for name in (
                "name",
                "road_id",
                "u",
                "v",
                "length",
                "adjusted_weight",
                "risk_multiplier",
                "is_blocked",
                "risk_level",
                "geometry",
            )
            if name in roads
        ]
        road_features = json.loads(roads[columns].to_crs(4326).to_json())
        replace_non_finite_numeric_properties(
            road_features,
            ("adjusted_weight", "risk_multiplier"),
        )
        add(road_features, "road")
    publish(final=True)
    update(7, notes[0] if experimental else "Damage and severity layers are ready.", "complete")


if __name__ == "__main__":
    try:
        run(Path(sys.argv[4]).resolve() if sys.argv[3:4] == ["--resume-severity"] else None)
    except Exception as error:
        logging.exception("Assessment failed")
        update(step, str(error), "failed")
        sys.exit(1)

