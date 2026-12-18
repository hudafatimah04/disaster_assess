#!/usr/bin/env python3
"""Build a local, self-contained HTML comparison dashboard for validation outputs."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "outputs" / "xbd_s12_validation"
COLORS = {0: "#eacfb8", 1: "#3976af", 2: "#c73a31"}
LABELS = {0: "Background", 1: "Intact", 2: "Damaged"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "index.html")
    return parser.parse_args()


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def _ensure_localization_png(patch_dir: Path) -> None:
    png_path = patch_dir / "localization_mask.png"
    if png_path.exists():
        return
    mask_path = patch_dir / "localization_mask.tif"
    if not mask_path.is_file():
        raise FileNotFoundError(f"Missing localization output for dashboard: {mask_path}")
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot as plt

    with rasterio.open(mask_path) as source:
        mask = source.read(1)
    rgb = np.empty((*mask.shape, 3), dtype=np.uint8)
    rgb[mask == 0] = tuple(bytes.fromhex(COLORS[0].lstrip("#")))
    rgb[mask == 1] = tuple(bytes.fromhex(COLORS[1].lstrip("#")))
    rgb[mask == 99] = (0, 0, 0)
    fig, axis = plt.subplots(figsize=(6, 6), constrained_layout=True)
    axis.imshow(rgb, interpolation="nearest")
    axis.set_title("Localization mask (threshold 0.5)")
    axis.axis("off")
    fig.savefig(png_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _load_patch(patch_dir: Path, dashboard_dir: Path) -> dict:
    summary_path = patch_dir / "run_summary.json"
    provenance_path = patch_dir / "acquisition_metadata.json"
    damage_png = patch_dir / "damage_map.png"
    mask_tif = patch_dir / "localization_mask.tif"
    probability_tif = patch_dir / "localization_probability.tif"
    required = (summary_path, provenance_path, damage_png, mask_tif, probability_tif)
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot add {patch_dir.name} to dashboard; missing: {', '.join(map(str, missing))}")
    _ensure_localization_png(patch_dir)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    return {
        "uid": patch_dir.name,
        "patch_dir": patch_dir,
        "summary": summary,
        "provenance": provenance,
        "damage_png": damage_png.relative_to(dashboard_dir).as_posix(),
        "mask_png": (patch_dir / "localization_mask.png").relative_to(dashboard_dir).as_posix(),
        "files": {
            "damage_map.tif": (patch_dir / "damage_map.tif").relative_to(dashboard_dir).as_posix(),
            "localization_mask.tif": mask_tif.relative_to(dashboard_dir).as_posix(),
            "localization_probability.tif": probability_tif.relative_to(dashboard_dir).as_posix(),
            "run_summary.json": summary_path.relative_to(dashboard_dir).as_posix(),
            "acquisition_metadata.json": provenance_path.relative_to(dashboard_dir).as_posix(),
            "execution.log": (patch_dir / "execution.log").relative_to(dashboard_dir).as_posix(),
            "README.md": (patch_dir / "README.md").relative_to(dashboard_dir).as_posix(),
        },
    }


def _date(patch: dict, role: str) -> str:
    return patch["provenance"]["sources"][role]["acquisition_date"][:10]


def _class_count(patch: dict, class_id: int) -> int:
    return patch["summary"]["output"]["class_counts"].get(str(class_id), {}).get("pixels", 0)


def _localization_runtime(patch: dict) -> float:
    localization = patch["summary"]["localization"]
    return float(localization.get("runtime_seconds", localization.get("probability_pass_runtime_seconds_including_model_load", 0.0)))


def _comparison_rows(patches: list[dict]) -> str:
    rows = []
    for patch in patches:
        localization = patch["summary"]["localization"]
        rows.append(
            "<tr>"
            f"<td><a href='#{_escape(patch['uid'])}'>{_escape(patch['uid'])}</a></td>"
            f"<td>{_escape(patch['provenance']['disaster'])}</td>"
            f"<td>{_class_count(patch, 0):,}</td><td>{_class_count(patch, 1):,}</td>"
            f"<td>{_class_count(patch, 2):,}</td>"
            f"<td>{localization['building_percent']:.2f}%</td>"
            f"<td>{localization['maximum_probability']:.4f}</td>"
            f"<td>{patch['summary']['runtime_seconds_model_load_and_inference']:.2f}s</td>"
            "</tr>"
        )
    return "\n".join(rows)


def _patch_card(patch: dict) -> str:
    summary = patch["summary"]
    provenance = patch["provenance"]
    counts = provenance["building_counts"]
    loc = summary["localization"]
    class_rows = "".join(
        f"<tr><td><span class='swatch' style='background:{COLORS[class_id]}'></span>{LABELS[class_id]}</td>"
        f"<td>{_class_count(patch, class_id):,}</td></tr>"
        for class_id in COLORS
    )
    links = " · ".join(
        f"<a href='{_escape(href)}'>{_escape(label)}</a>" for label, href in patch["files"].items()
    )
    return f"""
    <article class="patch" id="{_escape(patch['uid'])}">
      <header>
        <div><h2>{_escape(provenance['disaster'])}</h2><code>{_escape(patch['uid'])}</code></div>
        <span class="split">{_escape(provenance['event_split'])} split · tier {_escape(provenance['xbd_tier'])}</span>
      </header>
      <p class="annotations"><strong>Metadata annotations (not pixel ground truth):</strong>
        {counts['N_total']} total: {counts['N_intact']} intact · {counts['N_minor']} minor ·
        {counts['N_major']} major · {counts['N_destroyed']} destroyed · {counts['N_unclassified']} unclassified</p>
      <p class="acquisitions"><strong>S1:</strong> {_date(patch, 's1_pre')} → {_date(patch, 's1_post')}
        &nbsp; <strong>S2:</strong> {_date(patch, 's2_pre')} → {_date(patch, 's2_post')}</p>
      <div class="images">
        <figure><img src="{_escape(patch['damage_png'])}" alt="{_escape(patch['uid'])} damage prediction">
          <figcaption>Damage prediction</figcaption></figure>
        <figure><img src="{_escape(patch['mask_png'])}" alt="{_escape(patch['uid'])} localization mask">
          <figcaption>Localization mask (p &gt; 0.5)</figcaption></figure>
      </div>
      <div class="stats">
        <table><thead><tr><th>Predicted class</th><th>Pixels</th></tr></thead><tbody>{class_rows}</tbody></table>
        <dl>
          <dt>Localized pixels</dt><dd>{loc['building_pixels']:,} ({loc['building_percent']:.2f}%)</dd>
          <dt>Probability max / mean</dt><dd>{loc['maximum_probability']:.5f} / {loc['mean_probability']:.5f}</dd>
          <dt>Model time</dt><dd>
            {summary['runtime_seconds_model_load_and_inference']:.2f}s (damage) +
            {_localization_runtime(patch):.2f}s (probability)
          </dd>
        </dl>
      </div>
      <p class="links">{links}</p>
    </article>
    """


def build_dashboard(output_path: Path) -> None:
    dashboard_dir = output_path.parent.resolve()
    patch_dirs = sorted(
        path for path in OUTPUT_ROOT.iterdir() if path.is_dir() and (path / "run_summary.json").is_file()
    )
    if not patch_dirs:
        raise FileNotFoundError(f"No completed validation outputs found in {OUTPUT_ROOT}")
    patches = [_load_patch(path, dashboard_dir) for path in patch_dirs]
    cards = "\n".join(_patch_card(patch) for patch in patches)
    table_rows = _comparison_rows(patches)
    legend = " ".join(
        f"<span class='legend-item'><span class='swatch' style='background:{color}'></span>{LABELS[class_id]}</span>"
        for class_id, color in COLORS.items()
    )
    html_content = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>xBD-S12 validation dashboard</title>
<style>
:root {{ color-scheme: light; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #17212b; background: #f3f6f8; }}
body {{ max-width: 1440px; margin: 0 auto; padding: 28px; }}
h1 {{ margin-bottom: .35rem; }} .note {{ border-left: 5px solid #d99020; background: #fff7e6; padding: 14px 18px; }}
.legend {{ display:flex; gap:20px; margin:18px 0; }} .legend-item {{ display:inline-flex; align-items:center; gap:7px; }}
.swatch {{ display:inline-block; width:15px; height:15px; border-radius:2px; vertical-align:middle; margin-right:6px; }}
.table-wrap {{ overflow-x:auto; background:white; border-radius:10px; padding:14px; }} table {{ border-collapse:collapse; width:100%; }}
th,td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #e3e8ec; }} th {{ background:#edf2f5; }}
.patch {{ background:white; border:1px solid #dce3e8; border-radius:12px; padding:20px; margin:20px 0; box-shadow:0 2px 8px #1f344008; }}
.patch header {{ display:flex; justify-content:space-between; align-items:center; gap:12px; }} h2 {{ margin:0 0 3px; }}
.split {{ color:#4b6170; background:#edf2f5; border-radius:20px; padding:6px 12px; white-space:nowrap; }}
.images {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px; }} figure {{ margin:0; text-align:center; }}
figure img {{ width:100%; max-height:520px; object-fit:contain; background:#f6f7f8; border:1px solid #e4e9ec; }}
figcaption {{ margin:8px; font-weight:600; }} .stats {{ display:grid; grid-template-columns: minmax(260px,1fr) 2fr; gap:24px; align-items:start; }}
dl {{ display:grid; grid-template-columns:max-content 1fr; gap:8px 14px; }} dt {{ font-weight:600; }} dd {{ margin:0; }}
.links {{ border-top:1px solid #e3e8ec; padding-top:12px; }} a {{ color:#075aa6; }}
@media(max-width:760px) {{
  body {{ padding:14px; }} .images,.stats {{ grid-template-columns:1fr; }}
  .patch header {{ align-items:flex-start; flex-direction:column; }}
}}
</style>
</head>
<body>
<h1>xBD-S12 held-out validation</h1>
<p>{len(patches)} patches · processed Sentinel-1/Sentinel-2 inputs · six pretrained checkpoints per patch</p>
<div class="note"><strong>Important:</strong> All displayed class areas are model predictions.
Metadata building counts are object-level annotations, not aligned pixel masks.
No accuracy, precision, recall, F1, IoU, or confusion matrix is measured until original xBD masks
are available and aligned.</div>
<div class="legend">{legend}</div>
<h2>Across-patch comparison</h2>
<div class="table-wrap"><table><thead><tr>
<th>Patch</th><th>Event</th><th>Background px</th><th>Intact px</th><th>Damaged px</th>
<th>Localized</th><th>Max p</th><th>Damage inference</th></tr></thead>
<tbody>{table_rows}</tbody></table></div>
<h2>Patch inspection</h2>
{cards}
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite dashboard: {output_path}")
    output_path.write_text(html_content, encoding="utf-8")
    print(f"Dashboard written: {output_path.resolve()} ({len(patches)} patches)")


def main() -> int:
    args = parse_args()
    build_dashboard(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
