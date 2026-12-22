"""Verify raster samples, validity and georeferencing through saved graphs."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.geotiff import ReadGeoTiff, SaveGeoTiff
from opencv_dataflow.parameter_validation import ValidationError
from opencv_dataflow.processing import Resize

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/Optional packages/Rasterio/geotiff_window"


def test_window_graph_exports_selected_bands_with_rotated_affine(tmp_path):
    rio = pytest.importorskip("rasterio")
    destination = tmp_path / "crop.tif"
    graph = Graph.load(EXAMPLE / "project.json", builtin_registry())
    try:
        graph.blocks["writer"].parameters["path"] = str(destination)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks()), {
            block.id: block.error for block in graph.processing_blocks()
        }
        read = graph.blocks["source"].last_result
        final_window = rio.windows.Window(11, 11, 30, 24)
        with (
            rio.open(EXAMPLE / "assets/rotated_grid.tif") as source,
            rio.open(destination) as saved,
        ):
            np.testing.assert_array_equal(saved.read(), source.read(window=final_window))
            np.testing.assert_array_equal(
                saved.read_masks(), source.read_masks(window=final_window)
            )
            assert saved.transform == source.window_transform(final_window)
            assert saved.crs.to_epsg() == source.crs.to_epsg() == 32617
            assert saved.colorinterp == source.colorinterp
            assert saved.nodatavals == (0.0, 0.0, 0.0)
            assert (saved.width, saved.height) == (30, 24)
            assert (
                read.outputs["info"]["transform"]
                == list(source.window_transform(rio.windows.Window(6, 7, 44, 32)))[:6]
            )
        band_masks = read.outputs["band_masks"]
        assert not np.array_equal(band_masks[..., 0], band_masks[..., 1])
        np.testing.assert_array_equal(read.outputs["mask"] != 0, np.all(band_masks != 0, axis=2))
        assert read.payloads["image"]["ticket"]["value"] == "rotated_grid.tif#6,7,44,32"
        written_info = graph.blocks["writer"].last_result.outputs["info"]
        assert written_info["crs"] == "EPSG:32617"
        assert written_info["gdal_version"] == rio.__gdal_version__
        original = destination.read_bytes()
        writer = graph.blocks["writer"]
        with pytest.raises(FileExistsError):
            writer.process(writer.last_inputs)
        assert destination.read_bytes() == original
    finally:
        graph.close()


@pytest.mark.parametrize("internal_mask", [True, False])
def test_dataset_mask_and_nan_nodata_are_independent(tmp_path, internal_mask):
    rio = pytest.importorskip("rasterio")
    original = tmp_path / "original.tif"
    values = np.arange(48, dtype=np.float32).reshape(6, 8)
    values[1, 1] = np.nan
    valid = np.ones((6, 8), np.uint8) * 255
    valid[2, 3] = 0
    transform = rio.Affine(0.2, 0.01, 15, 0.02, -0.3, 47)
    with (
        rio.Env(GDAL_TIFF_INTERNAL_MASK=internal_mask),
        rio.open(
            original,
            "w",
            driver="GTiff",
            width=8,
            height=6,
            count=1,
            dtype="float32",
            nodata=np.nan,
            transform=transform,
            crs="EPSG:4326",
        ) as source,
    ):
        source.write(values, 1)
        source.write_mask(valid)
    assert Path(str(original) + ".msk").exists() == (not internal_mask)
    read = ReadGeoTiff(parameters={"path": str(original)}).execute({})
    destination = tmp_path / "replay.tif"
    writer = SaveGeoTiff(parameters={"path": str(destination)})
    with pytest.raises(ValidationError, match="Wire the source validity"):
        writer.process({"image": read.outputs["image"]})
    writer.process({"image": read.outputs["image"], "mask": read.outputs["mask"]})
    with rio.open(destination) as result:
        assert len(result.files) == 1
        assert np.isnan(result.nodata)
        assert result.crs.to_epsg() == 4326
        assert result.transform == transform
        np.testing.assert_array_equal(result.read(1), values)
        np.testing.assert_array_equal(result.read_masks(1), valid)


def test_incompatible_mask_encoding_never_publishes_a_file(tmp_path):
    rio = pytest.importorskip("rasterio")
    original = EXAMPLE / "assets/rotated_grid.tif"
    read = ReadGeoTiff(
        parameters={
            "path": str(original),
            "bands": [3, 1, 2],
        }
    ).execute({})
    with rio.open(original) as raster:
        np.testing.assert_array_equal(read.outputs["image"][..., 0], raster.read(3))
    masks = read.outputs["band_masks"].copy()
    masks[0, 0, 0] = 0
    destination = tmp_path / "bad-mask.tif"
    writer = SaveGeoTiff(parameters={"path": str(destination)})
    with pytest.raises(ValidationError, match="Band masks"):
        writer.process({"image": read.outputs["image"], "mask": masks})
    assert list(tmp_path.iterdir()) == []
    companion = destination.with_suffix(".tfw")
    companion.write_text("existing companion", encoding="utf-8")
    with pytest.raises(FileExistsError, match="raster companions"):
        writer.process({"image": read.outputs["image"]})
    assert companion.read_text(encoding="utf-8") == "existing companion"
    assert not destination.exists()


def test_resize_converts_center_mapping_back_to_geotiff_corners(tmp_path):
    rio = pytest.importorskip("rasterio")
    read = ReadGeoTiff(
        parameters={"path": str(EXAMPLE / "assets/rotated_grid.tif"), "window": [6, 7, 16, 12]}
    ).execute({})
    settings = {"width": 32, "height": 12, "interpolation": "nearest"}
    image = Resize(parameters=settings).execute({"image": read.outputs["image"]}).outputs["image"]
    mask = Resize(parameters=settings).execute({"image": read.outputs["mask"]}).outputs["image"]
    path = tmp_path / "resized.tif"
    SaveGeoTiff(parameters={"path": str(path)}).process({"image": image, "mask": mask})
    window_transform = rio.Affine(*read.outputs["info"]["transform"])
    with rio.open(path) as result:
        assert result.transform == window_transform @ rio.Affine.scale(0.5, 1)
        np.testing.assert_array_equal(result.read(1), np.asarray(image))
        np.testing.assert_array_equal(result.read_masks(1), np.asarray(mask))
