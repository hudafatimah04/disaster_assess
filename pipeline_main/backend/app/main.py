"""ASGI entrypoint for the Main assessment API."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.routers.api import ReloadDamageMapRequest, reload_damage_map, router


@asynccontextmanager
async def lifespan(app: FastAPI):
    initial_raster = os.environ.get("INITIAL_DAMAGE_RASTER")
    if initial_raster:
        reload_damage_map(ReloadDamageMapRequest(tif_path=initial_raster))
    yield


app = FastAPI(title="Disaster Assessment API", lifespan=lifespan)
app.include_router(router)


@app.get("/health")
def health_check():
    return {"status": "ok"}
