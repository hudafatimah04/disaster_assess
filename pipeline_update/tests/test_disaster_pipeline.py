import json

import numpy as np
import rasterio
from affine import Affine
from shapely.geometry import box

from src.acquisition.manager import AcquisitionManager
from src.application.disaster_request import DisasterRequest
from src.constants import S1_BANDS, S2_BANDS


def _write_candidate(path, bands, acquired, *, bad_order=False):
    count = len(bands)
    data = np.arange(count * 4 * 4, dtype=np.float32).reshape(count, 4, 4) + 1
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=count,
        dtype="float32",
        crs="EPSG:32646",
        transform=Affine(10, 0, 262140, 0, -10, 2897798),
        nodata=-9999,
    ) as output:
        output.write(data)
        descriptions = list(reversed(bands)) if bad_order else bands
        for index, name in enumerate(descriptions, start=1):
            output.set_band_description(index, name)
        if bands == S1_BANDS:
            output.update_tags(
                acquisition_date=acquired,
                scene_ids=json.dumps([f"S1-{acquired}"]),
                relative_orbit="114",
                source="synthetic",
            )
        else:
            output.update_tags(acquisition_date=acquired, scene_id=f"S2-{acquired}", source="synthetic")


def test_local_discovery_checks_each_role_against_date_aoi_and_band_order(tmp_path):
    bounds = [262140.0, 2897758.0, 262180.0, 2897798.0]
    request = DisasterRequest(
        location="test event",
        pre_date_range=("2024-05-25", "2024-05-29"),
        post_date_range=("2024-07-14", "2024-07-16"),
        aoi=box(*bounds),
        aoi_crs="EPSG:32646",
        local_data_dirs=(tmp_path,),
        relative_orbit=114,
        output_dir=tmp_path / "assessment",
    )
    _write_candidate(tmp_path / "s1_pre_2024-05-29.tif", S1_BANDS, "2024-05-29")
    _write_candidate(tmp_path / "s1_post_2024-07-16.tif", S1_BANDS, "2024-07-16")
    _write_candidate(tmp_path / "s2_pre_2024-05-25.tif", S2_BANDS, "2024-05-25")
    _write_candidate(tmp_path / "s2_post_2024-07-14.tif", S2_BANDS, "2024-07-14", bad_order=True)

    manager = AcquisitionManager(request, db_path=tmp_path / "catalog.db")
    discovered = manager.discover_local_inputs()
    decision = manager.decide_required_inputs(discovered)

    assert [decision["roles"][role]["status"] for role in ("s1_pre", "s1_post", "s2_pre", "s2_post")] == [
        "available",
        "available",
        "available",
        "unsuitable",
    ]
    assert decision["roles"]["s2_post"]["candidate"]["aoi_covered"] is True
    assert "band order mismatch" in decision["roles"]["s2_post"]["reason"]
    assert decision["replacement_required"] == ["s2_post"]
