"""Verify GeoTIFF target grids, masks and projected output through saved graphs."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.geotiff import ReadGeoTiff, SaveGeoTiff
from opencv_dataflow.payloads import metadata
from opencv_dataflow.raster_reprojection import ReprojectGeoTiff

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/applications/raster_grid_reprojection"


def test_reference_grid_preserves_samples_and_each_band_mask():
    pytest.importorskip("rasterio")
    path = ROOT / "examples/Optional packages/Rasterio/geotiff_window/assets/rotated_grid.tif"
    parameters = {"path": str(path), "bands": [1, 2, 3]}
    full = ReadGeoTiff(parameters=parameters).execute({})
    crop = ReadGeoTiff(parameters={**parameters, "window": [11, 11, 30, 24]}).execute({})
    reproject = ReprojectGeoTiff(parameters={"grid_mode": "reference"})
    aligned = reproject.execute({
        "image": full.outputs["image"], "mask": full.outputs["band_masks"],
        "target": crop.outputs["image"],
    })
    assert aligned is not None, reproject.error
    image, masks = aligned.outputs["image"], aligned.outputs["band_masks"]
    expected_mask = crop.outputs["band_masks"]
    np.testing.assert_array_equal(masks, expected_mask)
    good = expected_mask != 0
    np.testing.assert_array_equal(image[good], crop.outputs["image"][good])
    np.testing.assert_array_equal(image[expected_mask == 0], 0)
    assert metadata(image)["spatial"] == metadata(crop.outputs["image"])["spatial"]
    np.testing.assert_allclose(
        aligned.outputs["info"]["transform"], crop.outputs["info"]["transform"],
    )
    assert image.dtype == np.uint16


@pytest.mark.local_examples
def test_real_reprojection_replays_relocated_and_round_trips(tmp_path):
    rio = pytest.importorskip("rasterio")
    case = tmp_path / "relocated"
    shutil.copytree(EXAMPLE, case)
    provenance = json.loads((case / "provenance.json").read_text(encoding="utf-8"))
    source = case / provenance["crop_file"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == provenance["crop_sha256"]

    copies = tmp_path / "copies"
    copies.mkdir()
    with ProjectSession.open(case / "project.json") as session:
        passing_copy = copies / "saved_utm.json"
        session.save(passing_copy)
    roots = set()
    for project, expected_fraction, passed in (
        (passing_copy, 1, True), (case / "partial_coverage.json", 0.672, False),
    ):
        with ProjectSession.open(project) as session:
            graph = session.graph
            assert validate_graph(graph)["valid"]
            graph.run()
            block = graph.blocks["align"]
            result = block.last_result
            assert result is not None, block.error
            info = result.outputs["info"]
            assert info["crs"] == "EPSG:32610"
            assert info["transform"] == [10, 0, 534500, 0, -10, 4198360]
            assert info["valid_fraction"] == pytest.approx(expected_fraction, abs=0.003)
            assert result.passed is passed is graph.blocks["judge"].last_result.passed
            assert graph.blocks["review"].state == "pass"
            roots.add(info["root_id"])
            image, mask = result.outputs["image"], result.outputs["mask"]
            assert image.dtype == np.float32 and image.shape == mask.shape == (192, 192)
            assert 780 < image.max() < 790
            assert result.payloads["image"]["ticket"]["value"].startswith(source.name)
            if not passed:
                assert [reason["code"] for reason in result.fail_reasons] == ["raster_coverage"]
                np.testing.assert_array_equal(image[mask == 0], 0)
                path = tmp_path / "tested_utm.tif"
                writer = SaveGeoTiff(parameters={"path": str(path)})
                saved = writer.execute({"image": image, "mask": mask})
                assert saved is not None, writer.error
                with rio.open(path) as written:
                    assert written.crs.to_epsg() == 32610
                    with rio.open(source) as original:
                        assert written.units == original.units
                    assert list(written.transform)[:6] == info["transform"]
                    np.testing.assert_array_equal(written.read(1), image)
                    np.testing.assert_array_equal(written.read_masks(1), mask)
    assert len(roots) == 1


def test_rejects_wrong_mask_and_declares_no_overlap():
    pytest.importorskip("rasterio")
    path = EXAMPLE / "assets/usgs_3dep_mount_tam.tif"
    read = ReadGeoTiff(parameters={"path": str(path)})
    source = read.execute({})
    other = ReadGeoTiff(parameters={"path": str(path), "window": [1, 1, 192, 192]}).execute({})
    reproject = ReprojectGeoTiff(parameters={
        "target_size": [12, 12], "target_transform": [10, 0, 500000, 0, -10, 4000000],
    })
    image = source.outputs["image"]
    assert reproject.execute({"image": image, "mask": other.outputs["mask"]}) is None
    assert "source image grid" in reproject.error
    result = reproject.execute({"image": source.outputs["image"], "mask": source.outputs["mask"]})
    assert result is not None, reproject.error
    assert not result.passed and result.outputs["info"]["valid_fraction"] == 0
    assert not result.outputs["mask"].any()
