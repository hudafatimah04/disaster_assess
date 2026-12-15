"""Local-first acquisition manager for disaster-grade inputs."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer
from shapely.geometry import mapping, shape
from shapely.ops import transform as transform_geometry

from src.acquisition.catalog import LocalAcquisitionCatalog
from src.acquisition.local_discovery import LocalImageryDiscovery
from src.acquisition.providers.sentinel1_gee import download_sentinel1, get_s1_collection
from src.acquisition.providers.sentinel2_stac import clear_area_fraction, download_sentinel2, search_sentinel2_scenes
from src.acquisition.scene_selector import SceneSelector
from src.constants import S1_BANDS, S2_BANDS
from src.utils.gee import init_gee

ROLE_ORDER = ("s1_pre", "s1_post", "s2_pre", "s2_post")
SCL_MASK_CLASSES = [0, 1, 3, 7, 8, 9, 10, 11]
SCL_RETAINED_CLASSES = [2, 4, 5, 6]


class AcquisitionManager:
    """Assess local inputs, acquire only unusable roles, and record scene provenance."""

    def __init__(
        self,
        request: Any,
        *,
        local_roots: list[str | Path] | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        self.request = request
        roots = local_roots if local_roots is not None else getattr(request, "local_data_dirs", ())
        self.local_roots = [Path(root) for root in roots]
        self.rejected_local_paths: set[Path] = set()
        self.rejected_scene_ids: set[str] = set()
        self.catalog = LocalAcquisitionCatalog(db_path or (Path.cwd() / "outputs" / "acquisition_catalog.db"))
        self.discovery = LocalImageryDiscovery(search_roots=self.local_roots)
        self.selector = SceneSelector()
        self._gee_initialized = False

    def discover_local_inputs(self) -> dict[str, list[dict[str, Any]]]:
        records = self.discovery.discover_for_request(self.request)
        for role, items in records.items():
            if role == "safe":
                continue
            for item in items:
                self.catalog.add_acquisition(
                    {
                        "id": f"{role}:{item.get('path', role)}",
                        "sensor": item.get("sensor"),
                        "product_type": item.get("product_type"),
                        "source_path": item.get("path"),
                        "acquisition_date": item.get("acquisition_date"),
                        "aoi_bounds": item.get("bounds"),
                        "crs": item.get("crs"),
                        "width": item.get("width"),
                        "height": item.get("height"),
                        "bands": item.get("bands"),
                        "metadata": item,
                        "provenance": item.get("provenance", "local-discovery"),
                    }
                )
        return records

    def decide_required_inputs(self, discovery: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, Any]:
        discovery = self.discover_local_inputs() if discovery is None else discovery
        decision: dict[str, Any] = {
            "missing": [],
            "reused": [],
            "unsuitable": [],
            "replacement_required": [],
            "roles": {},
        }
        for role in self.request.required_inputs:
            candidates = [
                item for item in discovery.get(role, [])
                if Path(item["path"]).resolve() not in self.rejected_local_paths
            ]
            if not candidates:
                decision["missing"].append(role)
                decision["roles"][role] = {
                    "status": "missing",
                    "path": None,
                    "candidate": None,
                    "reason": "no local candidate in the requested date window",
                }
                continue
            ranked = self.selector.select(candidates, reference_date=self._preferred_reference_date(role))
            chosen = ranked[0]
            suitability = self._assess_candidate(chosen, role)
            if not suitability["suitable"]:
                for candidate in ranked[1:]:
                    candidate_suitability = self._assess_candidate(candidate, role)
                    if candidate_suitability["suitable"]:
                        chosen, suitability = candidate, candidate_suitability
                        break
            if suitability["suitable"]:
                decision["reused"].append({"role": role, "path": chosen["path"], "reason": suitability["reason"], "scene_ids": chosen["scene_ids"]})
                decision["roles"][role] = {
                    "status": "available",
                    "path": chosen["path"],
                    "candidate": chosen,
                    "reason": suitability["reason"],
                }
            else:
                reason = suitability["reason"]
                decision["unsuitable"].append({"role": role, "path": chosen.get("path"), "reason": reason})
                decision["replacement_required"].append(role)
                decision["roles"][role] = {
                    "status": "unsuitable",
                    "path": chosen.get("path"),
                    "candidate": chosen,
                    "reason": reason,
                }
        for role in set(ROLE_ORDER) - set(self.request.required_inputs):
            decision["roles"][role] = {"status": "not-required", "path": None, "candidate": None}
        return decision

    def _assess_candidate(self, candidate: dict[str, Any], role: str) -> dict[str, Any]:
        if not candidate.get("suitable", False):
            return {"suitable": False, "reason": candidate.get("unsuitable_reason") or "local candidate failed raster validation"}
        expected = S1_BANDS if role.startswith("s1") else S2_BANDS
        if candidate.get("bands") != expected:
            return {"suitable": False, "reason": f"band order must be {expected}"}
        if not candidate.get("scene_ids"):
            return {"suitable": False, "reason": "scene provenance is missing"}
        if not candidate.get("acquisition_date"):
            return {"suitable": False, "reason": "acquisition date is missing"}
        if role.startswith("s1"):
            if self.request.relative_orbit is not None and candidate.get("relative_orbit") != self.request.relative_orbit:
                return {"suitable": False, "reason": f"relative orbit does not match requested orbit {self.request.relative_orbit}"}
            if self.request.orbit_direction and candidate.get("orbit_direction") != self.request.orbit_direction:
                return {"suitable": False, "reason": f"orbit direction does not match {self.request.orbit_direction}"}
        return {"suitable": True, "reason": "date, AOI coverage, band order, provenance, CRS and valid raster data passed local checks"}

    def _preferred_reference_date(self, role: str) -> str:
        window = self.request.pre_window if role.endswith("pre") else self.request.post_window
        start, end = (date.fromisoformat(value) for value in window)
        return (start + (end - start) / 2).isoformat()

    def fetch_remote_missing(self, decision: dict[str, Any]) -> dict[str, Any]:
        """Acquire missing or unsuitable roles independently and retain selected-scene provenance."""
        for role in self.request.required_inputs:
            state = decision["roles"].get(role)
            if state is None or state.get("status") == "available":
                continue
            if state.get("status") not in {"missing", "unsuitable"}:
                continue
            if self.request.aoi_geometry is None:
                reason = "remote acquisition requires an AOI geometry; location-only geocoding is not configured"
                state.update(status="failed", path=None, reason=reason)
                raise RuntimeError(f"Remote acquisition failed for {role}: {reason}")

            start_day, end_day = self.request.pre_window if role.endswith("pre") else self.request.post_window
            reference = self._preferred_reference_date(role)
            output_dir = Path(self.request.event_workspace) / "acquisition"
            try:
                if role.startswith("s1"):
                    if self.request.earth_engine_project and not self._gee_initialized:
                        init_gee(self.request.earth_engine_project)
                        self._gee_initialized = True
                    scenes = get_s1_collection(
                        start_day,
                        end_day,
                        geo=self.request.aoi_geometry,
                        geo_crs=self.request.aoi_crs,
                        orbit_number=self.request.relative_orbit,
                        direction=self.request.orbit_direction,
                    )
                    catalog_count = len(scenes)
                    scenes = [scene for scene in scenes if scene.get("id") and scene.get("acquisition_date")]
                    scenes = [scene for scene in scenes if self._scene_covers_request(scene)]
                    for scene in scenes:
                        scene["coverage"] = 1.0
                        scene["quality_score"] = 0.0
                    scenes = self.selector.select(scenes, reference_date=reference)
                    if not scenes:
                        raise FileNotFoundError(
                            f"No usable Sentinel-1 scene in {start_day}..{end_day}. "
                            f"Earth Engine returned {catalog_count} candidate(s), but none had valid metadata "
                            "and covered the entire selected area. Try a smaller area or a wider date window."
                        )
                    scene = scenes[0]
                    output = download_sentinel1(
                        folder=output_dir,
                        date=scene["acquisition_date"],
                        scene_id=scene["id"],
                        orbit_number=self.request.relative_orbit,
                        geo=self.request.aoi_geometry,
                        geo_crs=self.request.aoi_crs,
                        bands=S1_BANDS,
                        crs=self.request.crs,
                        clip_to_geo=True,
                        direction=self.request.orbit_direction,
                    )
                else:
                    diagnostics: dict[str, int] = {}
                    scenes = search_sentinel2_scenes(
                        start_date=start_day,
                        end_date=end_day,
                        aoi=self.request.aoi_geometry,
                        aoi_crs=self.request.aoi_crs,
                        bands=S2_BANDS,
                        max_results=100,
                        cloud_cover_max=self.request.max_cloud_cover,
                        diagnostics=diagnostics,
                    )
                    if not scenes and diagnostics.get("full_coverage", 0):
                        scenes = search_sentinel2_scenes(
                            start_date=start_day, end_date=end_day,
                            aoi=self.request.aoi_geometry, aoi_crs=self.request.aoi_crs,
                            bands=S2_BANDS, max_results=100, cloud_cover_max=None,
                        )
                    if not scenes:
                        detail = (
                            f"Catalog returned {diagnostics['returned']} scenes; "
                            f"{diagnostics['with_bands']} had all bands, "
                            f"{diagnostics['full_coverage']} also covered the full selection, "
                            f"and 0 passed the {self.request.max_cloud_cover:g}% cloud limit. "
                        ) if diagnostics else ""
                        raise FileNotFoundError(
                            f"No usable Sentinel-2 scene for {start_day}..{end_day}. "
                            f"Candidates need all 12 model bands, full area coverage and catalog cloud cover "
                            f"at or below {self.request.max_cloud_cover:g}%. "
                            f"{detail}Try extending this imagery window or supplying a compatible local GeoTIFF."
                        )
                    for scene_record in scenes:
                        scene_record["coverage"] = scene_record.get("aoi_coverage_percent", 0.0) / 100.0
                        cloud = scene_record.get("cloud_coverage")
                        scene_record["quality_score"] = 0.0 if cloud is None else 100.0 - cloud
                    ranked = self.selector.select(scenes, reference_date=reference)
                    scene = self._choose_clear_optical_scene(ranked)
                    if scene is None:
                        broader = search_sentinel2_scenes(
                            start_date=start_day, end_date=end_day,
                            aoi=self.request.aoi_geometry, aoi_crs=self.request.aoi_crs,
                            bands=S2_BANDS, max_results=100, cloud_cover_max=None,
                        )
                        checked = {candidate["id"] for candidate in ranked}
                        alternatives = [candidate for candidate in broader if candidate["id"] not in checked]
                        for candidate in alternatives:
                            cloud = candidate.get("cloud_coverage")
                            candidate["quality_score"] = 0.0 if cloud is None else 100.0 - cloud
                        scene = self._choose_clear_optical_scene(alternatives)
                    if scene is None:
                        raise FileNotFoundError(
                            f"No Sentinel-2 scene with usable pixels in the selected area for {start_day}..{end_day}. "
                            "Try widening this date window."
                        )
                    output = download_sentinel2(
                        out_folder=output_dir,
                        date=scene["acquisition_date"],
                        start_date=start_day,
                        end_date=end_day,
                        scene_id=scene["id"],
                        selected_scene=scene,
                        aoi=self.request.aoi_geometry,
                        aoi_crs=self.request.aoi_crs,
                        bands=S2_BANDS,
                        force_recreate=False,
                        max_cloud_cover=self.request.max_cloud_cover,
                    )

                candidate = self._inspect_acquired(output, role, scene)
                suitability = self._assess_candidate(candidate, role)
                if not suitability["suitable"]:
                    raise ValueError(f"Downloaded {role} raster failed validation: {suitability['reason']}")
                state.update(
                    {
                        "status": "downloaded",
                        "path": output,
                        "candidate": candidate,
                        "reason": "Selected within requested dates by temporal proximity (S1) or cloud cover then temporal proximity (S2).",
                        "selection": {
                            "scene_id": scene["id"],
                            "acquisition_date": scene["acquisition_date"],
                            "requested_date_range": [start_day, end_day],
                            "cloud_cover": scene.get("cloud_coverage"),
                            "relative_orbit": scene.get("relative_orbit"),
                            "orbit_direction": scene.get("orbit_direction"),
                            "provider_metadata": scene,
                        },
                    }
                )
            except Exception as exc:
                reason = str(exc)
                if role.startswith("s1") and "not initialized" in reason.lower():
                    reason = (
                        "Earth Engine is not initialized. Provide earth_engine_project in DisasterRequest "
                        "or initialize it with src.utils.gee.init_gee(project); original provider error: "
                        f"{reason}"
                    )
                state.update(status="failed", path=None, reason=reason)
                raise RuntimeError(f"Remote acquisition failed for {role}: {reason}") from exc
        return decision

    @staticmethod
    def _inspect_acquired(path: str | Path, role: str, scene: dict[str, Any]) -> dict[str, Any]:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Provider returned no raster file for {role}: {path}")
        with rasterio.open(path) as dataset:
            bands = S1_BANDS if role.startswith("s1") else S2_BANDS
            if dataset.count != len(bands) or list(dataset.descriptions) != bands:
                raise ValueError(f"{role} provider output has invalid band count/order: {dataset.count}, {dataset.descriptions}")
            if dataset.crs is None or dataset.width <= 0 or dataset.height <= 0:
                raise ValueError(f"{role} provider output has invalid CRS or dimensions.")
            valid_count = 0
            band_min = [float("inf")] * dataset.count
            band_max = [float("-inf")] * dataset.count
            for _, window in dataset.block_windows(1):
                values = dataset.read(window=window)
                valid = np.all(dataset.read_masks(window=window) > 0, axis=0)
                finite = np.all(np.isfinite(values), axis=0)
                usable = valid & finite
                valid_count += int(usable.sum())
                for index, band_values in enumerate(values):
                    if usable.any():
                        band_min[index] = min(band_min[index], float(band_values[usable].min()))
                        band_max[index] = max(band_max[index], float(band_values[usable].max()))
            if not valid_count:
                raise ValueError(f"{role} provider output contains no finite valid pixels.")
            if any(low == high for low, high in zip(band_min, band_max, strict=True)):
                raise ValueError(f"{role} provider output contains an empty or constant band.")
            tags = dataset.tags()
            scene_ids = json.loads(tags.get("scene_ids", "[]")) if role.startswith("s1") else [tags.get("scene_id", "")]
            if scene["id"] not in scene_ids:
                raise ValueError(f"{role} output provenance does not match selected scene {scene['id']}: {scene_ids}")
            if tags.get("acquisition_date") != scene["acquisition_date"]:
                raise ValueError(f"{role} output date does not match selected scene {scene['acquisition_date']}.")
            return {
                "kind": "geotiff",
                "product_type": tags.get("source") or tags.get("collection"),
                "path": str(path.resolve()),
                "sensor": "s1" if role.startswith("s1") else "s2",
                "acquisition_date": tags["acquisition_date"],
                "crs": dataset.crs.to_string(),
                "bounds": list(dataset.bounds),
                "width": dataset.width,
                "height": dataset.height,
                "resolution": [float(value) for value in dataset.res],
                "bands": bands,
                "scene_ids": scene_ids,
                "relative_orbit": scene.get("relative_orbit"),
                "orbit_direction": scene.get("orbit_direction"),
                "scl_asset_href": tags.get("scl_asset_href"),
                "metadata": {"tags": tags},
                "suitable": True,
                "aoi_covered": True,
                "provenance": tags.get("source") or tags.get("collection"),
            }

    def _choose_clear_optical_scene(self, ranked):
        preferred = [candidate for candidate in ranked if candidate["quality_score"] >= 70.0]
        remaining = sorted(
            (candidate for candidate in ranked if candidate["quality_score"] < 70.0),
            key=lambda candidate: candidate["quality_score"], reverse=True,
        )
        best, best_fraction = None, 0.0
        for candidate in [*preferred, *remaining]:
            if candidate["id"] in self.rejected_scene_ids:
                continue
            try:
                fraction = clear_area_fraction(candidate, self.request.aoi_geometry, self.request.aoi_crs)
            except (OSError, ValueError, rasterio.errors.RasterioError):
                continue
            if fraction == 1.0:
                return candidate
            if fraction > best_fraction:
                best, best_fraction = candidate, fraction
        return best

    def _scene_covers_request(self, scene: dict[str, Any]) -> bool:
        geometry = scene.get("geometry")
        if not isinstance(geometry, dict) or self.request.aoi_geometry is None:
            return False
        scene_geometry = shape(geometry)
        transformer = Transformer.from_crs(self.request.aoi_crs, "EPSG:4326", always_xy=True)
        request_geometry = transform_geometry(transformer.transform, self.request.aoi_geometry)
        return scene_geometry.is_valid and scene_geometry.covers(request_geometry)

    def write_acquisition_manifest(self, decision: dict[str, Any], path: str | Path | None = None) -> Path:
        """Write one complete provenance manifest after all required role acquisitions validate."""
        manifest_path = Path(path) if path is not None else Path(self.request.event_workspace) / "acquisition_manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        inputs: dict[str, Any] = {}
        for role in self.request.required_inputs:
            state = decision["roles"].get(role, {})
            candidate = state.get("candidate")
            if state.get("status") not in {"available", "downloaded"} or not candidate:
                raise ValueError(f"Cannot create acquisition manifest: {role} is not available.")
            record = self._manifest_input(role, candidate)
            inputs[role] = record

        for role in set(ROLE_ORDER) - set(inputs):
            raise ValueError(f"Unified preprocessing requires all four model inputs; {role} was not requested.")
        if self.request.aoi_geometry is None:
            raise ValueError("An AOI geometry is required to create a preprocessing acquisition manifest.")
        payload = {
            "reference": self.request.location or self.request.disaster_type or "disaster request",
            "area": {
                "crs": self.request.aoi_crs,
                "bounds": [float(value) for value in self.request.aoi_geometry.bounds],
                "geometry": mapping(self.request.aoi_geometry),
            },
            "request": self.request.to_dict(),
            "inputs": inputs,
            "scl_policy": {
                "mask_source": "SCL asset from the exact Sentinel-2 STAC scene",
                "mask_classes": SCL_MASK_CLASSES,
                "retained_classes": SCL_RETAINED_CLASSES,
            },
        }
        serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        if manifest_path.exists():
            if manifest_path.read_text(encoding="utf-8") != serialized:
                raise FileExistsError(f"Refusing to overwrite an existing acquisition manifest: {manifest_path}")
        else:
            manifest_path.write_text(serialized, encoding="utf-8")
        return manifest_path.resolve()

    def _manifest_input(self, role: str, candidate: dict[str, Any]) -> dict[str, Any]:
        path = Path(candidate["path"])
        with rasterio.open(path) as dataset:
            tags = dataset.tags()
            bands = S1_BANDS if role.startswith("s1") else S2_BANDS
            scene_ids = candidate.get("scene_ids")
            if not scene_ids:
                raw_ids = tags.get("scene_ids")
                scene_ids = json.loads(raw_ids) if raw_ids else [tags.get("scene_id", "")]
            result = {
                "path": str(path.resolve()),
                "scene_ids": scene_ids,
                "acquisition_date": candidate.get("acquisition_date") or tags.get("acquisition_date"),
                "source": candidate.get("provenance") or tags.get("source") or tags.get("collection"),
                "bands": bands,
                "crs": dataset.crs.to_string(),
                "resolution": [float(value) for value in dataset.res],
                "dimensions": {"width": dataset.width, "height": dataset.height, "count": dataset.count},
                "bounds": [float(value) for value in dataset.bounds],
                "relative_orbit": candidate.get("relative_orbit"),
            }
            if role.startswith("s2"):
                scl_href = candidate.get("scl_asset_href") or tags.get("scl_asset_href")
                scene_id = result["scene_ids"][0]
                if not scl_href:
                    scenes = search_sentinel2_scenes(
                        start_date=result["acquisition_date"],
                        end_date=result["acquisition_date"],
                        aoi=self.request.aoi_geometry,
                        aoi_crs=self.request.aoi_crs,
                        bands=S2_BANDS,
                        max_results=100,
                    )
                    match = next((scene for scene in scenes if scene["id"] == scene_id), None)
                    scl_asset = match.get("scl_asset") if match else None
                    scl_href = scl_asset.get("href") if isinstance(scl_asset, dict) else None
                if not scl_href:
                    raise ValueError(f"No same-scene SCL asset is available for {role} scene {scene_id}.")
                result["scl"] = {"source_scene_id": scene_id, "asset_href": scl_href} if scl_href else None
            return result
