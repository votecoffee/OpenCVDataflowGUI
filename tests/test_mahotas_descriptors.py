"""Qualify native descriptor ordering, selection, and saved graph wiring."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.mahotas_descriptors import (
    ThresholdAdjacency,
    VolumeThresholdAdjacency,
    ZernikeMoments,
)
from opencv_dataflow.parameter_validation import ValidationError
from opencv_dataflow.simpleitk_image import MedicalImage

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/custom tools/mahotas_descriptors"


def test_saved_chart_distinguishes_texture_and_preserves_quarter_turn_shape():
    pytest.importorskip("mahotas")
    graph = Graph.load(EXAMPLE / "mahotas_descriptors.json", builtin_registry())
    try:
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks()), {
            block.id: block.error for block in graph.processing_blocks()
        }
        shape, turned, stripes, checks = (
            graph.blocks[name].last_result for name in ("shape", "turned", "stripes", "checks")
        )
        assert len(shape.outputs["vector"]) == 25
        np.testing.assert_allclose(shape.outputs["vector"], turned.outputs["vector"], atol=1e-12)
        assert shape.outputs["report"]["feature_names"][-1] == "zernike_n8_m8"
        assert shape.outputs["report"]["foreground_count"] == turned.outputs["report"][
            "disk_sample_count"
        ]
        assert stripes.outputs["report"]["threshold"] == checks.outputs["report"]["threshold"]
        assert stripes.outputs["report"]["window_origin_xyz"] == [16, 120]
        texture_delta = np.subtract(stripes.outputs["vector"], checks.outputs["vector"])
        assert np.linalg.norm(texture_delta) > 0.1
        for descriptor in (shape, turned, stripes, checks):
            assert descriptor.payloads["vector"]["ticket"]["value"] == "shape_texture_chart.png"
            assert descriptor.drawings
    finally:
        graph.close()


def test_zernike_manual_disk_with_intensity_weights_and_nonsolid_mask():
    mh = pytest.importorskip("mahotas")
    image = np.zeros((32, 48), np.uint16)
    image[8:26, 15:40] = np.arange(450, dtype=np.uint16).reshape(18, 25)
    mask = np.ones_like(image, np.uint8)
    mask[14:19, 18:30] = 0
    params = {
        "weighting": "intensity", "minimum_intensity": 120, "center_mode": "manual",
        "center_x": 21.5, "center_y": 17.25, "radius_mode": "manual", "radius": 10, "degree": 7,
    }
    tool = ZernikeMoments(parameters=params)
    outputs = tool.process({"image": image, "mask": mask}).outputs
    weights = np.where((mask != 0) & (image > 120), image, 0)
    expected = mh.features.zernike_moments(weights, 10, degree=7, cm=(17.25, 21.5))
    np.testing.assert_allclose(outputs["vector"], expected, atol=1e-12)
    report = outputs["report"]
    assert report["center_xy"] == [21.5, 17.25]
    assert 0 < report["disk_sample_count"] < report["foreground_count"]
    with pytest.raises(ValidationError, match="positive foreground"):
        tool.process({"image": image, "mask": np.zeros_like(mask)})


def test_pftas_2d_crop_matches_native_and_rejects_mask_holes():
    mh = pytest.importorskip("mahotas")
    image = np.arange(30 * 46, dtype=np.uint16).reshape(30, 46) * 12
    mask = np.zeros_like(image, np.uint8)
    mask[4:25, 5:31] = 1
    tool = ThresholdAdjacency(parameters={"threshold_mode": "fixed", "threshold": 10_000})
    outputs = tool.process({"image": image, "mask": mask}).outputs
    native = mh.features.pftas(image[4:25, 5:31].copy(), T=10_000)
    np.testing.assert_array_equal(outputs["vector"], native)
    assert len(outputs["vector"]) == 54
    assert outputs["report"]["feature_names"][27] == "inverse_mean_band_neighbors_0"
    assert outputs["report"]["window_size_xyz"] == [26, 21]
    mask[4, 5] = 0
    with pytest.raises(ValidationError, match="fill a rectangle"):
        tool.process({"image": image, "mask": mask})
    with pytest.raises(ValidationError, match="at most 255"):
        tool.process({"image": np.zeros_like(mask)})


def test_pftas_3d_matches_native_on_cuboid_and_keeps_xyz_geometry():
    mh = pytest.importorskip("mahotas")
    sitk = pytest.importorskip("SimpleITK")
    values = np.arange(10 * 12 * 16, dtype=np.uint16).reshape((10, 12, 16))
    image = sitk.GetImageFromArray(values)
    image.SetOrigin((10.0, 2.5, -1.0))
    image.SetSpacing((0.35, 0.35, 1.0))
    selected = np.zeros_like(values, np.uint8)
    selected[1:8, 4:11, 3:14] = 1
    mask = sitk.GetImageFromArray(selected)
    mask.CopyInformation(image)
    tool = VolumeThresholdAdjacency()
    outputs = tool.process({"image": MedicalImage(image), "mask": MedicalImage(mask)}).outputs
    crop = values[1:8, 4:11, 3:14].copy()
    np.testing.assert_array_equal(outputs["vector"], mh.features.pftas(crop))
    assert len(outputs["vector"]) == 162
    report = outputs["report"]
    assert report["threshold"] == mh.otsu(crop)
    assert report["window_origin_xyz"] == [3, 4, 1]
    assert report["window_size_xyz"] == [11, 7, 7]
    assert report["source_geometry"]["spacing_xyz"] == [0.35, 0.35, 1.0]
    mask.SetOrigin((0.0, 0.0, 0.0))
    with pytest.raises(ValidationError, match="same|share"):
        tool.process({"image": MedicalImage(image), "mask": MedicalImage(mask)})
