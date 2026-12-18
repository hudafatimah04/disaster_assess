import json

import pytest

from src.application.cli import load_disaster_request, main


def _write_config(path, **updates):
    configuration = {
        "event_name": "Test flood",
        "disaster_type": "flood",
        "pre_date_range": ["2024-05-01", "2024-05-31"],
        "post_date_range": ["2024-07-01", "2024-07-31"],
        "aoi": {"bbox": [90.0, 26.0, 90.1, 26.1]},
        "aoi_crs": "EPSG:4326",
        "relative_orbit": 114,
        "local_data_dirs": ["data/satellite"],
        "preferred_model": "xbd-s12",
        "output_dir": "outputs/test-flood",
    }
    configuration.update(updates)
    path.write_text(json.dumps(configuration), encoding="utf-8")
    return path


def test_load_disaster_request_maps_event_name_and_validates_fields(tmp_path):
    config_path = _write_config(tmp_path / "request.json")

    request = load_disaster_request(config_path)

    assert request.location == "Test flood"
    assert request.disaster_type == "flood"
    assert request.pre_window == ("2024-05-01", "2024-05-31")
    assert request.post_window == ("2024-07-01", "2024-07-31")
    assert request.relative_orbit == 114
    assert request.preferred_model == "xbd-s12"


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"pre_date_range": ["2024-05-01"]}, "'pre_date_range' must be a JSON array"),
        ({"relative_orbit": "114"}, "'relative_orbit' must be an integer"),
        ({"unexpected": True}, "Unknown configuration field"),
    ],
)
def test_load_disaster_request_reports_invalid_configuration(tmp_path, updates, message):
    config_path = _write_config(tmp_path / "request.json", **updates)

    with pytest.raises(ValueError, match=message):
        load_disaster_request(config_path)


def test_dry_run_reports_stages_without_writing_outputs(tmp_path, capsys):
    config_path = _write_config(tmp_path / "request.json", output_dir=str(tmp_path / "assessment"))

    exit_code = main(["--config", str(config_path), "--dry-run"])

    result = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert result["status"] == "dry_run"
    assert result["inference_executed"] is False
    assert result["outputs_written"] is False
    assert result["stages"]["discovery"]["status"] == "not_run"
    assert result["stages"]["acquisition"]["status"] == "not_run"
    assert result["stages"]["preprocessing"]["status"] == "not_run"
    assert result["stages"]["inference"]["status"] == "not_run"
    assert not (tmp_path / "assessment").exists()
