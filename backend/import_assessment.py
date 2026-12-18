"""Publish damage polygons from an xBD-S12 GeoTIFF for the shared map."""
import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geotiff", type=Path)
    parser.add_argument("--severity-geojson", type=Path)
    args = parser.parse_args()
    try:
        import rasterio
        from rasterio.features import shapes
        from rasterio.warp import transform_bounds, transform_geom
    except ImportError as error:
        parser.exit(1, f"Install rasterio in the Python environment running this command: {error}\n")

    damage_classes = {1: "intact", 2: "damaged", 3: "major-damage", 4: "destroyed"}
    features = []
    with rasterio.open(args.geotiff) as source:
        if source.tags().get("experimental_sar_placeholder") == "true":
            parser.error("Open experimental results as saved previews in the assessment interface.")
        if source.crs is None:
            parser.error("The GeoTIFF must contain a coordinate reference system.")
        band = source.read(1, masked=True)
        data = band.data
        found = set(band.compressed().tolist()) - {0, 99}
        if found - damage_classes.keys():
            parser.error(f"Unexpected damage classes: {sorted(found - damage_classes.keys())}.")
        mask = (~band.mask) & (data != 0) & (data != 99)
        for geometry, value in shapes(data.astype("uint8"), mask=mask, transform=source.transform):
            features.append({"type": "Feature", "geometry": transform_geom(source.crs, "EPSG:4326", geometry),
                             "properties": {"kind": "building", "damage": damage_classes[int(value)],
                                            "source": "AI damage raster", "footprint": False}})
        bounds = transform_bounds(source.crs, "EPSG:4326", *source.bounds)

    if args.severity_geojson:
        supplied = json.loads(args.severity_geojson.read_text(encoding="utf-8"))
        for feature in supplied["features"]:
            properties = feature["properties"]
            if "severity_zone" in properties:
                properties.update(kind="zone", zone=properties["severity_zone"], score=properties.get("severity_score"),
                                  facility=", ".join(properties.get("critical_facilities_intersected", [])) or None)
            elif "scatter_radius_m" in properties:
                properties["kind"] = "debris"
            else:
                continue
            features.append(feature)

    output = Path(__file__).with_name("assessment.geojson")
    pending = output.with_suffix(".tmp")
    payload = {"type": "FeatureCollection", "features": features,
               "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "source": args.geotiff.name, "bbox": bounds}
    if not all(map(math.isfinite, bounds)):
        parser.error("Invalid geographic bounds.")
    pending.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    os.replace(pending, output)
    print(f"Published {len(features)} features to {output}")


if __name__ == "__main__":
    main()
