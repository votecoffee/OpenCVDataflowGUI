"""Build the fitted table reference and coverage footprints from T-LESS frame 13."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from opencv_dataflow.cloud_io import read_cloud, write_cloud
from opencv_dataflow.pointclouds import PointCloud

CASE = Path(__file__).resolve().parents[1] / "height_map_raster"
SHAPE = (110, 126)
ORIGIN_MM = (-108.0, -140.0)
PITCH_MM = 1.25
TABLE_PATCHES = ((8, 24, 18, 68), (90, 110, 18, 68))
FOOTPRINTS = {
    "tless_supported": (46, 71, 26, 42),
    "tless_extended": (46, 71, 26, 65),
}


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assets = CASE / "assets"
    source = assets / "tless13.ply"
    measured = read_cloud(source).points.astype(np.float64)
    col, row = ((measured[:, :2] - ORIGIN_MM) / PITCH_MM).T
    selected = np.zeros(len(measured), dtype=bool)
    for x0, x1, y0, y1 in TABLE_PATCHES:
        selected |= (x0 <= col) & (col < x1) & (y0 <= row) & (row < y1)
    samples = measured[selected]
    design = np.column_stack((samples[:, :2], np.ones(len(samples))))
    coefficients = np.linalg.lstsq(design, samples[:, 2], rcond=None)[0]
    residuals = samples[:, 2] - design @ coefficients

    y, x = np.indices(SHAPE, dtype=np.float64)
    u = ORIGIN_MM[0] + x.ravel() * PITCH_MM
    v = ORIGIN_MM[1] + y.ravel() * PITCH_MM
    a, b, c = coefficients
    xyz = np.column_stack((u, v, a * u + b * v + c))
    output = assets / "tless_table_datum.ply"
    with TemporaryDirectory(prefix=".tless-datum-", dir=assets) as directory:
        staged = Path(directory) / output.name
        write_cloud(staged, PointCloud(xyz, "mm", "camera"), binary=True)
        staged.replace(output)
    generated = [output]
    for name, (x0, x1, y0, y1) in FOOTPRINTS.items():
        mask = np.zeros(SHAPE, np.uint8)
        mask[y0:y1, x0:x1] = 255
        output = assets / f"{name}.png"
        output.write_bytes(cv2.imencode(".png", mask)[1].tobytes())
        generated.append(output)

    provenance = {
        "source": str(source.relative_to(CASE).as_posix()),
        "grid": {"shape": SHAPE, "origin_mm": ORIGIN_MM, "pitch_mm": PITCH_MM},
        "pixel_bounds": "Half-open [column start, column end, row start, row end]",
        "table_patches": TABLE_PATCHES,
        "table_fit_points": len(samples),
        "table_camera_z_mm": {
            "x_coeff": a, "y_coeff": b, "intercept_mm": c,
            "residual_rms_mm": float(np.sqrt(np.mean(residuals**2))),
        },
        "footprints": FOOTPRINTS,
        "files_sha256": {
            item.relative_to(CASE).as_posix(): _digest(item) for item in [source, *generated]
        },
    }
    (CASE / "tless_volume_provenance.json").write_text(
        json.dumps(provenance, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
