"""Local-first acquisition manager for disaster-grade inputs."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone, timedelta

UTC = timezone.utc
from pathlib import Path
from typing import Any

import numpy as np

try:
    import rasterio
except ImportError:  # pragma: no cover - optional in lightweight test environments
    rasterio = None

from pyproj import Transformer
from shapely.geometry import mapping, shape
from shapely.ops import transform as transform_geometry

from src.acquisition.event_time import eligible
from src.acquisition.catalog import LocalAcquisitionCatalog
from src.acquisition.local_discovery import LocalImageryDiscovery
from src.acquisition.providers.cdse_nrt import (
    download_cdse_s2,
    search_cdse_s2_scenes,
)
from src.acquisition.providers.sentinel1_gee import download_sentinel1, get_s1_collection
from src.acquisition.providers.sentinel2_stac import (
    download_sentinel2,
    inspect_s2_aoi_scl_coverage,
    search_sentinel2_scenes,
)
from src.acquisition.scene_selector import SceneSelector
from src.constants import S1_BANDS, S2_BANDS
from src.utils.gee import init_gee

ROLE_ORDER = ("s1_pre", "s1_post", "s2_pre", "s2_post")
SCL_MASK_CLASSES = [0, 1, 3, 7, 8, 9, 10, 11]
SCL_RETAINED_CLASSES = [2, 4, 5, 6]


def _parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        try:
            day = date.fromisoformat(text[:10])
            return datetime(day.year, day.month, day.day, tzinfo=UTC)
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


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
        self._db_path = Path(db_path) if db_path is not None else (Path.cwd() / "outputs" / "acquisition_catalog.db")
        self._catalog: LocalAcquisitionCatalog | None = None
        self.discovery = LocalImageryDiscovery(search_roots=self.local_roots)
        self.selector = SceneSelector()
        self._gee_initialized = False
        self.rejected_local_paths = set()
        self.rejected_scene_ids = set()
        self.rejections = []
        self._cached = {}

    @property
    def catalog(self) -> LocalAcquisitionCatalog:
        if self._catalog is None:
            self._catalog = LocalAcquisitionCatalog(self._db_path)
        return self._catalog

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
        sensor_mode = getattr(self.request, "sensor_mode", "paired")
        selection_policy = getattr(self.request, "selection_policy", "midpoint")
        decision: dict[str, Any] = {
            "missing": [],
            "reused": [],
            "unsuitable": [],
            "replacement_required": [],
            "sensor_mode": sensor_mode,
            "active_sensor_mode": sensor_mode,
            "degraded_from": None,
            "degradation_reason": None,
            "selection_policy": selection_policy,
            "active_roles": list(self.request.required_inputs),
            "roles": {},
        }
        for role in self.request.required_inputs:
            candidates = [c for c in discovery.get(role, [])
                          if Path(c["path"]).resolve() not in self.rejected_local_paths and eligible(self.request, role, c)]
            if role.startswith("s2") and getattr(self.request, "min_aoi_valid_percent", None):
                candidates = [c for c in candidates if c.get("suitable") and self._clear_local(c)]
            if getattr(self.request, "event_time_utc", None) and candidates:
                candidates.sort(key=lambda c: c.get("acquisition_datetime_utc", ""), reverse=True)
                self._cached[role] = next((c for c in candidates if self._assess_candidate(c, role)["suitable"]), None)
            if role.endswith("post") and selection_policy == "latest_valid":
                candidates = []  # Recheck the live catalogue even when a prior run is cached.
            if not candidates:
                decision["missing"].append(role)
                decision["roles"][role] = {
                    "status": "missing",
                    "path": None,
                    "candidate": None,
                    "reason": "no local candidate in the requested date window",
                }
                continue
            ranked = self.selector.select(
                candidates,
                reference_date=self._preferred_reference_date(role),
                policy=selection_policy,
            )
            chosen = next((item for item in ranked if self._assess_candidate(item, role)["suitable"]), ranked[0])
            suitability = self._assess_candidate(chosen, role)
            freshness = self._compute_freshness(chosen, role, datetime.now(UTC))
            if getattr(self.request, "strict_freshness", False) and freshness["stale_against_max_post_age"]:
                suitability = {"suitable": False, "reason": "Cached scene exceeds the requested maximum age"}
            if suitability["suitable"]:
                decision["reused"].append(
                    {"role": role, "path": chosen["path"], "reason": suitability["reason"], "scene_ids": chosen["scene_ids"]}
                )
                decision["roles"][role] = {
                    "status": "available",
                    "selection": {"scene_id": chosen["scene_ids"][0], "freshness": freshness,
                                  "aoi_scl_coverage": chosen.get("aoi_scl_coverage"),
                                  "acquisition_datetime_utc": chosen.get("acquisition_datetime_utc")},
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
        if role.startswith("s1") and candidate.get("metadata", {}).get("tags", {}).get("provider") == "cdse":
            return {"suitable": False, "reason": "CDSE GRD is not calibrated GEE backscatter"}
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

    def _compute_freshness(self, scene: dict[str, Any], role: str, retrieved_at: datetime) -> dict[str, Any]:
        acquired_dt = _parse_utc(scene.get("acquisition_datetime_utc") or scene.get("acquisition_date"))
        indexed_dt = _parse_utc(scene.get("catalog_created_utc") or scene.get("catalog_updated_utc"))
        event_dt = _parse_utc(getattr(self.request, "event_time_utc", None))

        image_age_hours = None
        if acquired_dt is not None:
            image_age_hours = round((retrieved_at - acquired_dt).total_seconds() / 3600.0, 3)

        provider_lag_hours = None
        if acquired_dt is not None and indexed_dt is not None:
            provider_lag_hours = round((indexed_dt - acquired_dt).total_seconds() / 3600.0, 3)

        hours_after_event = None
        if acquired_dt is not None and event_dt is not None:
            hours_after_event = round((acquired_dt - event_dt).total_seconds() / 3600.0, 3)

        max_post_age_hours = getattr(self.request, "max_post_age_hours", None)
        stale_post = bool(
            role.endswith("post")
            and max_post_age_hours is not None
            and image_age_hours is not None
            and image_age_hours > float(max_post_age_hours)
        )
        return {
            "acquisition_datetime_utc": scene.get("acquisition_datetime_utc"),
            "catalog_created_utc": scene.get("catalog_created_utc"),
            "catalog_updated_utc": scene.get("catalog_updated_utc"),
            "retrieved_at_utc": retrieved_at.isoformat().replace("+00:00", "Z"),
            "image_age_hours": image_age_hours,
            "provider_lag_hours": provider_lag_hours,
            "hours_after_event": hours_after_event,
            "stale_against_max_post_age": stale_post,
        }

    def _clear_local(self, candidate):
        # A tile-wide cloud percentage cannot establish visibility in a small crop.
        href = candidate.get("scl_asset_href")
        if not href:
            return False
        try:
            stats = self._scl_stats(href)
        except (OSError, ValueError, RuntimeError):
            return False
        candidate["aoi_scl_coverage"] = stats
        candidate["quality_score"] = stats["aoi_valid_percent"]
        return stats["aoi_valid_percent"] >= self.request.min_aoi_valid_percent

    def _scl_stats(self, href):
        from hashlib import sha256
        from shapely.geometry import shape
        geometry = self.request.aoi_geometry
        key = sha256(f"{href}|{self.request.aoi_crs}|{shape(geometry).wkb_hex}".encode()).hexdigest()
        cache = getattr(self, "scl_cache", None)
        if cache:
            path = cache / (key + ".json")
            try:
                stats = json.loads(path.read_text())
                if 0 <= stats["aoi_valid_percent"] <= 100:
                    return stats
            except (OSError, ValueError, KeyError, TypeError):
                pass
        stats = inspect_s2_aoi_scl_coverage(href, geometry, aoi_crs=self.request.aoi_crs)
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(stats))
        return stats

    def _screen_s2_aoi_scl(self, scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        min_valid = getattr(self.request, "min_aoi_valid_percent", None)
        if self.request.aoi_geometry is None:
            return scenes
        screened: list[dict[str, Any]] = []
        for scene in scenes:
            scene_id = scene.get("id")
            if scene_id in self.rejected_scene_ids:
                continue
            scl_href = (scene.get("scl_asset") or {}).get("href")
            if not scl_href:
                self.rejections.append({"id": scene_id, "reason": "Missing same-scene SCL"})
                continue
            try:
                scl_stats = self._scl_stats(scl_href)
            except (OSError, ValueError) as exc:
                self.rejections.append({"id": scene_id, "reason": f"SCL unavailable ({type(exc).__name__})"})
                continue
            scene["aoi_scl_coverage"] = scl_stats
            aoi_valid = float(scl_stats.get("aoi_valid_percent", 0.0))
            scene["quality_score"] = aoi_valid
            scene["aoi_clear_fraction"] = round(aoi_valid / 100.0, 6)
            if aoi_valid <= 0 or (min_valid is not None and aoi_valid < float(min_valid)):
                self.rejections.append({"id": scene_id, "reason": f"Insufficient valid AOI pixels ({aoi_valid}%)"})
                continue
            screened.append(scene)
        return screened

    def _rank_s2_candidates(
        self,
        scenes: list[dict[str, Any]],
        *,
        reference: str,
        selection_policy: str,
    ) -> list[dict[str, Any]]:
        ranked = self.selector.select(
            self._screen_s2_aoi_scl(scenes),
            reference_date=reference,
            policy=selection_policy,
        )
        diagnostics = [
            {
                "scene_id": scene.get("id"),
                "acquisition_date": scene.get("acquisition_date"),
                "cloud_cover": scene.get("cloud_coverage"),
                "aoi_clear_fraction": scene.get("aoi_clear_fraction"),
                "aoi_scl_coverage": scene.get("aoi_scl_coverage"),
                "rank": scene.get("rank"),
            }
            for scene in ranked
        ]
        for scene in ranked:
            scene["selection_candidates"] = diagnostics
        return ranked

    def fetch_remote_missing(self, decision: dict[str, Any]) -> dict[str, Any]:
        """Acquire missing or unsuitable roles independently and retain selected-scene provenance."""
        sensor_mode = getattr(self.request, "sensor_mode", "paired")
        selection_policy = getattr(self.request, "selection_policy", "midpoint")
        strict_freshness = bool(getattr(self.request, "strict_freshness", False))
        self.optical_retry_available = False
        role_errors: dict[str, str] = {}

        for role in self.request.required_inputs:
            state = decision["roles"].get(role)
            if state is None or state.get("status") == "available":
                continue
            if state.get("status") not in {"missing", "unsuitable"}:
                continue
            if self.request.aoi_geometry is None:
                reason = "remote acquisition requires an AOI geometry; location-only geocoding is not configured"
                state.update(status="failed", path=None, reason=reason)
                role_errors[role] = reason
                if sensor_mode != "auto_best_available":
                    raise RuntimeError(f"Remote acquisition failed for {role}: {reason}")
                continue

            start_day, end_day = self.request.pre_window if role.endswith("pre") else self.request.post_window
            reference = self._preferred_reference_date(role)
            output_dir = Path(self.request.event_workspace) / "acquisition"
            policy = "clearest_then_latest" if role == "s2_pre" and selection_policy == "latest_valid" else selection_policy
            s1_provider = getattr(self.request, "s1_provider", "gee")
            s2_provider = getattr(self.request, "s2_provider", "earth-search")
            try:
                if role.startswith("s1"):
                    scene, output, freshness = self._acquire_s1_remote(
                        role=role,
                        start_day=start_day,
                        end_day=end_day,
                        reference=reference,
                        output_dir=output_dir,
                        selection_policy=selection_policy,
                        strict_freshness=strict_freshness,
                        s1_provider=s1_provider,
                    )
                else:
                    self.rejections = []
                    state["rejected_scenes"] = self.rejections
                    for extension in (0, 7, 14):
                        start, end = date.fromisoformat(start_day), date.fromisoformat(end_day)
                        if role.endswith("pre"):
                            start -= timedelta(days=extension)
                        else:
                            end = min(date.today(), end + timedelta(days=extension))
                        try:
                            scene, output, freshness = self._acquire_s2_remote(
                                role=role, start_day=start.isoformat(), end_day=end.isoformat(),
                                reference=reference, output_dir=output_dir, selection_policy=policy,
                                strict_freshness=strict_freshness, s2_provider=s2_provider,
                            )
                            if extension:
                                state.setdefault("warnings", []).append(
                                    f"{role} used an extended search window ({start} to {end})."
                                )
                                state["extended_window"] = [start.isoformat(), end.isoformat()]
                            break
                        except FileNotFoundError:
                            if extension == 14 or (role.endswith("post") and end >= date.today()):
                                raise

                candidate = self._inspect_acquired(output, role, scene)
                suitability = self._assess_candidate(candidate, role)
                if not suitability["suitable"]:
                    raise ValueError(f"Downloaded {role} raster failed validation: {suitability['reason']}")
                if freshness["stale_against_max_post_age"]:
                    state.setdefault("warnings", []).append(
                        f"{role} image age ({freshness['image_age_hours']}h) exceeds max_post_age_hours ({self.request.max_post_age_hours}h)."
                    )
                state.update(
                    {
                        "status": "downloaded",
                        "path": str(output),
                        "candidate": candidate,
                        "reason": f"Selected within requested dates using selection_policy={policy!r}.",
                        "selection": {
                            "scene_id": scene["id"],
                            "acquisition_date": scene["acquisition_date"],
                            "acquisition_datetime_utc": scene.get("acquisition_datetime_utc"),
                            "requested_date_range": [start_day, end_day],
                            "selection_policy": policy,
                            "cloud_cover": scene.get("cloud_coverage"),
                            "aoi_scl_coverage": scene.get("aoi_scl_coverage"),
                            "aoi_clear_fraction": scene.get("aoi_clear_fraction"),
                            "candidate_scenes": scene.get("selection_candidates", []),
                            "cloud_cover_filter_applied": not policy.startswith("clearest_then_"),
                            "relative_orbit": scene.get("relative_orbit"),
                            "orbit_direction": scene.get("orbit_direction"),
                            "freshness": freshness,
                            "provider_metadata": scene,
                        },
                    }
                )
            except Exception as exc:
                cached = self._cached.get(role)
                if cached and not strict_freshness:
                    state.update(status="available", path=cached["path"], candidate=cached,
                                 warnings=[f"{role} used verified local imagery after online lookup failed."])
                    continue
                reason = str(exc)
                if getattr(self.request, "event_time_utc", None):
                    reason = ("No usable scene with verified timing and coverage" if isinstance(exc, FileNotFoundError)
                              else f"Provider or raster check failed ({type(exc).__name__})")
                if role.startswith("s1") and "not initialized" in reason.lower():
                    reason = (
                        "Earth Engine is not initialized. Provide earth_engine_project in DisasterRequest "
                        "or initialize it with src.utils.gee.init_gee(project); original provider error: "
                        f"{reason}"
                    )
                state.update(status="failed", path=None, reason=reason)
                role_errors[role] = reason
                if sensor_mode == "paired" and role.startswith("s1"):
                    # Finish checking both optical dates before offering a separate preview.
                    continue
                if sensor_mode != "auto_best_available":
                    raise RuntimeError(f"Remote acquisition failed for {role}: {reason}") from exc

        if sensor_mode == "paired" and role_errors:
            self.optical_retry_available = all(
                decision["roles"].get(role, {}).get("status") in ("available", "downloaded")
                for role in ("s2_pre", "s2_post")
            )
            if self.optical_retry_available:
                role = next(iter(role_errors))
                raise RuntimeError(f"Remote acquisition failed for {role}: {role_errors[role]}. Both optical images are ready for an experimental preview.")
            raise RuntimeError("Remote acquisition failed for " + ", ".join(role_errors))

        if sensor_mode == "auto_best_available":
            decision = self._resolve_auto_sensor_mode(decision, role_errors)

        return decision

    def _acquire_s1_remote(
        self,
        *,
        role: str,
        start_day: str,
        end_day: str,
        reference: str,
        output_dir: Path,
        selection_policy: str,
        strict_freshness: bool,
        s1_provider: str,
    ) -> tuple[dict[str, Any], Path, dict[str, Any]]:
        if s1_provider == "cdse":
            raise ValueError("CDSE GRD is for monitoring only. Model inference requires calibrated Sentinel-1 dB inputs.")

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
        scenes = [scene for scene in scenes if scene.get("id") and scene.get("acquisition_date")]
        scenes = [scene for scene in scenes if self._scene_covers_request(scene) and eligible(self.request, role, scene)]
        for scene in scenes:
            scene["coverage"] = 1.0
            scene["quality_score"] = 0.0
        scenes = self.selector.select(scenes, reference_date=reference, policy=selection_policy)
        if not scenes:
            raise FileNotFoundError(f"No Sentinel-1 scene found in {start_day}..{end_day} for the requested AOI/orbit.")
        scene = scenes[0]
        freshness = self._compute_freshness(scene, role, datetime.now(UTC))
        if strict_freshness and freshness["stale_against_max_post_age"]:
            raise ValueError(
                f"Latest {role} scene {scene['id']} age ({freshness['image_age_hours']}h) exceeds "
                f"max_post_age_hours ({self.request.max_post_age_hours}h)."
            )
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
            acquisition_datetime_utc=scene.get("acquisition_datetime_utc"),
        )
        return scene, output, freshness

    def _acquire_s2_remote(
        self,
        *,
        role: str,
        start_day: str,
        end_day: str,
        reference: str,
        output_dir: Path,
        selection_policy: str,
        strict_freshness: bool,
        s2_provider: str,
    ) -> tuple[dict[str, Any], Path, dict[str, Any]]:
        sort_dir = "desc" if selection_policy == "latest_valid" else "asc"
        cloud_cover_filter = None if selection_policy.startswith("clearest_then_") else self.request.max_cloud_cover
        if s2_provider in {"cdse", "auto"}:
            try:
                cdse_scenes = search_cdse_s2_scenes(
                    start_date=start_day,
                    end_date=end_day,
                    aoi=self.request.aoi_geometry,
                    aoi_crs=self.request.aoi_crs,
                    bands=S2_BANDS,
                    max_results=50,
                    cloud_cover_max=cloud_cover_filter,
                    sort_direction=sort_dir,
                )
                cdse_scenes = [s for s in cdse_scenes if eligible(self.request, role, s)]
                for scene_record in cdse_scenes:
                    scene_record["coverage"] = scene_record.get("aoi_coverage_percent", 0.0) / 100.0
                cdse_scenes = self._rank_s2_candidates(
                    cdse_scenes,
                    reference=reference,
                    selection_policy=selection_policy,
                )
                if cdse_scenes:
                    scene = cdse_scenes[0]
                    freshness = self._compute_freshness(scene, role, datetime.now(UTC))
                    if strict_freshness and freshness["stale_against_max_post_age"]:
                        raise ValueError(
                            f"Latest {role} scene {scene['id']} age ({freshness['image_age_hours']}h) exceeds "
                            f"max_post_age_hours ({self.request.max_post_age_hours}h)."
                        )
                    output = download_cdse_s2(
                        out_folder=output_dir,
                        scene=scene,
                        aoi=self.request.aoi_geometry,
                        aoi_crs=self.request.aoi_crs,
                        bands=S2_BANDS,
                        crs=self.request.crs,
                    )
                    return scene, output, freshness
                if s2_provider == "cdse":
                    raise FileNotFoundError(
                        f"No CDSE Sentinel-2 scene met criteria in {start_day}..{end_day}."
                    )
            except Exception:
                if s2_provider == "cdse":
                    raise

        scenes = search_sentinel2_scenes(
            start_date=start_day,
            end_date=end_day,
            aoi=self.request.aoi_geometry,
            aoi_crs=self.request.aoi_crs,
            bands=S2_BANDS,
            max_results=100,
            cloud_cover_max=cloud_cover_filter,
            sort_direction=sort_dir,
        )
        scenes = [s for s in scenes if eligible(self.request, role, s)]
        if not scenes:
            raise FileNotFoundError(
                f"No Sentinel-2 scene with all requested bands and <= {self.request.max_cloud_cover}% cloud cover "
                f"found in {start_day}..{end_day}."
            )
        for scene_record in scenes:
            scene_record["coverage"] = scene_record.get("aoi_coverage_percent", 0.0) / 100.0
        scenes = self._rank_s2_candidates(
            scenes,
            reference=reference,
            selection_policy=selection_policy,
        )
        if not scenes:
            if self.request.min_aoi_valid_percent is not None:
                raise FileNotFoundError(
                    f"No Sentinel-2 scene met min_aoi_valid_percent>={self.request.min_aoi_valid_percent}% "
                    f"over the AOI in {start_day}..{end_day}."
                )
            raise FileNotFoundError(f"No Sentinel-2 scene with same-scene SCL coverage is available in {start_day}..{end_day}.")
        scene = scenes[0]
        freshness = self._compute_freshness(scene, role, datetime.now(UTC))
        if strict_freshness and freshness["stale_against_max_post_age"]:
            raise ValueError(
                f"Latest {role} scene {scene['id']} age ({freshness['image_age_hours']}h) exceeds "
                f"max_post_age_hours ({self.request.max_post_age_hours}h)."
            )
        output = download_sentinel2(
            out_folder=output_dir,
            date=scene["acquisition_date"],
            start_date=start_day,
            end_date=end_day,
            scene_id=scene["id"],
            scene=scene,
            aoi=self.request.aoi_geometry,
            aoi_crs=self.request.aoi_crs,
            bands=S2_BANDS,
            force_recreate=False,
            max_cloud_cover=cloud_cover_filter,
        )
        return scene, output, freshness

    @staticmethod
    def _resolve_auto_sensor_mode(decision: dict[str, Any], role_errors: dict[str, str]) -> dict[str, Any]:
        roles = decision["roles"]
        s1_ready = all(roles.get(r, {}).get("status") in {"available", "downloaded"} for r in ("s1_pre", "s1_post"))
        s2_ready = all(roles.get(r, {}).get("status") in {"available", "downloaded"} for r in ("s2_pre", "s2_post"))

        if s1_ready and s2_ready:
            decision["active_sensor_mode"] = "paired"
            decision["active_roles"] = ["s1_pre", "s1_post", "s2_pre", "s2_post"]
            return decision

        if s2_ready:
            decision["active_sensor_mode"] = "optical_pair"
            decision["degraded_from"] = "paired"
            decision["degradation_reason"] = (
                "Sentinel-1 pre/post pair unavailable; degraded explicitly to optical_pair (Sentinel-2 pre/post). "
                + "; ".join(f"{r}: {err}" for r, err in role_errors.items() if r.startswith("s1"))
            )
            decision["active_roles"] = ["s2_pre", "s2_post"]
            return decision

        if s1_ready:
            decision["active_sensor_mode"] = "sar_pair"
            decision["degraded_from"] = "paired"
            decision["degradation_reason"] = (
                "Sentinel-2 pre/post pair unavailable; degraded explicitly to sar_pair (Sentinel-1 pre/post). "
                + "; ".join(f"{r}: {err}" for r, err in role_errors.items() if r.startswith("s2"))
            )
            decision["active_roles"] = ["s1_pre", "s1_post"]
            return decision

        details = "; ".join(f"{r}: {err}" for r, err in role_errors.items()) or "neither complete S1 nor S2 pre/post pair available"
        raise RuntimeError(f"Insufficient satellite data for paired or single-sensor pair acquisition: {details}")

    @staticmethod
    def _inspect_acquired(path: str | Path, role: str, scene: dict[str, Any]) -> dict[str, Any]:
        if rasterio is None:
            raise RuntimeError("rasterio is required to inspect acquired rasters.")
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
                "acquisition_datetime_utc": scene.get("acquisition_datetime_utc") or tags.get("acquisition_datetime_utc"),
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

    def _scene_covers_request(self, scene: dict[str, Any]) -> bool:
        geometry = scene.get("geometry")
        if not isinstance(geometry, dict) or self.request.aoi_geometry is None:
            return False
        scene_geometry = shape(geometry)
        transformer = Transformer.from_crs(self.request.aoi_crs, "EPSG:4326", always_xy=True)
        request_geometry = transform_geometry(transformer.transform, self.request.aoi_geometry)
        return scene_geometry.is_valid and scene_geometry.covers(request_geometry)

    def write_acquisition_manifest(self, decision: dict[str, Any], path: str | Path | None = None) -> Path:
        """Write one provenance manifest after all active role acquisitions validate."""
        manifest_path = Path(path) if path is not None else Path(self.request.event_workspace) / "acquisition_manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        active_sensor_mode = decision.get("active_sensor_mode") or getattr(self.request, "sensor_mode", "paired")
        active_roles = tuple(decision.get("active_roles") or self.request.required_inputs)

        inputs: dict[str, Any] = {}
        for role in active_roles:
            state = decision["roles"].get(role, {})
            candidate = state.get("candidate")
            if state.get("status") not in {"available", "downloaded"} or not candidate:
                raise ValueError(f"Cannot create acquisition manifest: {role} is not available.")
            record = self._manifest_input(role, candidate, selection=state.get("selection"))
            if state.get("extended_window"):
                record["extended_window"] = state["extended_window"]
            if not eligible(self.request, role, record):
                raise ValueError(f"{role} has no verified capture time on the required side of the disaster.")
            inputs[role] = record

        if active_sensor_mode == "paired":
            for role in set(ROLE_ORDER) - set(inputs):
                raise ValueError(f"Unified preprocessing requires all four model inputs; {role} was not requested.")
        if self.request.aoi_geometry is None:
            raise ValueError("An AOI geometry is required to create a preprocessing acquisition manifest.")

        has_s2 = any(role.startswith("s2") for role in inputs)
        payload = {
            "reference": self.request.location or self.request.disaster_type or "disaster request",
            "sensor_mode": active_sensor_mode,
            "requested_sensor_mode": getattr(self.request, "sensor_mode", "paired"),
            "degraded_from": decision.get("degraded_from"),
            "degradation_reason": decision.get("degradation_reason"),
            "selection_policy": decision.get("selection_policy") or getattr(self.request, "selection_policy", "midpoint"),
            "area": {
                "crs": self.request.aoi_crs,
                "bounds": [float(value) for value in self.request.aoi_geometry.bounds],
                "geometry": mapping(self.request.aoi_geometry),
            },
            "request": self.request.to_dict(),
            "inputs": inputs,
            "scl_policy": (
                {
                    "mask_source": "SCL asset from the exact Sentinel-2 STAC scene",
                    "mask_classes": SCL_MASK_CLASSES,
                    "retained_classes": SCL_RETAINED_CLASSES,
                }
                if has_s2
                else None
            ),
        }
        serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        if manifest_path.exists():
            if manifest_path.read_text(encoding="utf-8") != serialized:
                raise FileExistsError(f"Refusing to overwrite an existing acquisition manifest: {manifest_path}")
        else:
            manifest_path.write_text(serialized, encoding="utf-8")
        return manifest_path.resolve()

    def _manifest_input(
        self,
        role: str,
        candidate: dict[str, Any],
        *,
        selection: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if rasterio is None:
            raise RuntimeError("rasterio is required to read acquired rasters for manifest creation.")
        path = Path(candidate["path"])
        with rasterio.open(path) as dataset:
            tags = dataset.tags()
            bands = S1_BANDS if role.startswith("s1") else S2_BANDS
            scene_ids = candidate.get("scene_ids")
            if not scene_ids:
                raw_ids = tags.get("scene_ids")
                scene_ids = json.loads(raw_ids) if raw_ids else [tags.get("scene_id", "")]
            result: dict[str, Any] = {
                "path": str(path.resolve()),
                "scene_ids": scene_ids,
                "acquisition_date": candidate.get("acquisition_date") or tags.get("acquisition_date"),
                "acquisition_datetime_utc": candidate.get("acquisition_datetime_utc") or tags.get("acquisition_datetime_utc") or None,
                "source": tags.get("provider") or tags.get("source") or tags.get("collection") or candidate.get("provenance"),
                "bands": bands,
                "crs": dataset.crs.to_string(),
                "resolution": [float(value) for value in dataset.res],
                "dimensions": {"width": dataset.width, "height": dataset.height, "count": dataset.count},
                "bounds": [float(value) for value in dataset.bounds],
                "relative_orbit": candidate.get("relative_orbit"),
            }
            if selection and selection.get("freshness"):
                result["freshness"] = selection["freshness"]
            if selection and selection.get("aoi_scl_coverage"):
                result["aoi_scl_coverage"] = selection["aoi_scl_coverage"]
            if selection and selection.get("candidate_scenes"):
                result["candidate_scenes"] = selection["candidate_scenes"]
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
