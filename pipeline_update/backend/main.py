import logging
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.gis.raster_parser import classify_building_footprints, parse_damage_geotiff
from app.routing.router import DisasterRouter
from app.routing.spatial_integration import apply_risk_aware_penalties
from app.routers.api import router as api_router, init_state

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Disaster Management Production Backend")

# Enable CORS for frontend/Flutter integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def load_system():
    stage = "initializing"
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        tif_path = os.path.join(base_dir, "data", "damage_map.tif")
        buildings_path = os.path.join(base_dir, "data", "overture_buildings.geojson")
        temp_dir = os.environ.get("DISASTER_TMP_DIR")
        if temp_dir:
            Path(temp_dir).mkdir(parents=True, exist_ok=True)
            tempfile.tempdir = temp_dir
            logger.info("Using disaster processing temp directory: %s", temp_dir)
        
        stage = "parsing damage raster"
        logger.info("Parsing ML output...")
        damage_gdf = parse_damage_geotiff(tif_path)
        buildings_gdf = None
        if os.path.exists(buildings_path):
            buildings_gdf = classify_building_footprints(buildings_path, damage_gdf)
        else:
            logger.warning("Building footprints not found: %s", buildings_path)

        map_bounds = damage_gdf.total_bounds 
        map_center = [(map_bounds[1] + map_bounds[3]) / 2, (map_bounds[0] + map_bounds[2]) / 2]
            
        stage = "loading OSM roads and critical infrastructure"
        logger.info("Initializing disaster router for raster bounds %s...", map_bounds)
        router = DisasterRouter(
            bounds=tuple(map_bounds),
            cache_dir=os.environ.get(
                "OSMNX_CACHE_DIR",
                os.path.join(base_dir, "cache", "osmnx"),
            ),
            cache_ttl_hours=float(os.environ.get("OSMNX_CACHE_TTL_HOURS", "24")),
        )
        logger.info(
            "OSM road graph source: %s; critical infrastructure source: %s",
            router.graph_source,
            router.infrastructure_source,
        )
        
        stage = "applying road damage risk"
        affected_count = apply_risk_aware_penalties(router, damage_gdf)
        logger.info("Evaluated %s affected road segments in the OSM road graph.", affected_count)
        
        # Inject instances into API state
        init_state(
            router,
            damage_gdf,
            map_center,
            buildings_gdf,
            router.critical_infrastructure,
        )
        
        logger.info("Disaster analytics backend initialized successfully.")
    except Exception as error:
        logger.exception("Backend startup failed while %s.", stage)
        raise RuntimeError(f"Backend startup failed while {stage}: {error}") from error

# Include all decentralized API endpoints
app.include_router(api_router)