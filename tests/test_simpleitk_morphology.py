"""Check calibrated footprints, native component labels and the MRI example."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import metadata
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry

sitk = pytest.importorskip("SimpleITK")


def block(kind, **parameters):
    return builtin_registry().create(f"sitk.{kind}", parameters=parameters)


def test_physical_ball_respects_anisotropic_voxels_and_restricts_writes():
    values = np.zeros((5, 9, 9), np.uint16)
    values[2, 4, 4] = 3
    values[2, 1, 1] = 8
    native = sitk.GetImageFromArray(values)
    native.SetSpacing((1, 2, 4))
    native.SetOrigin((13, 5, -7))
    native.SetMetaData("review", "anisotropic fixture")
    image = MedicalImage(native)
    operator = block(
        "morphology",
        operation="dilate",
        radius_units="physical",
        radius_xyz=[2.1],
        foreground="value",
        foreground_value=3,
    )
    result = operator.execute({"image": image})
    assert operator.state == "pass", operator.error
    out = result.outputs["image"].image
    assert same_geometry(out, native) and out.GetPixelID() == sitk.sitkUInt8
    assert out.GetMetaData("review") == "anisotropic fixture"
    assert result.outputs["info"]["effective_voxel_extent_xyz"] == [2, 1, 0]
    expected = np.zeros(values.shape, np.uint8)
    expected[2, 4, 2:7] = 1
    expected[2, (3, 5), 4] = 1
    np.testing.assert_array_equal(sitk.GetArrayFromImage(out), expected)

    select = np.zeros(values.shape, np.uint8)
    select[2, 4, 2] = 1
    mask = sitk.GetImageFromArray(select)
    mask.CopyInformation(native)
    out = operator.execute({"image": image, "mask": MedicalImage(mask)}).outputs["image"].image
    expected = (values == 3).astype(np.uint8)
    expected[2, 4, 2] = 1
    np.testing.assert_array_equal(sitk.GetArrayFromImage(out), expected)


def test_native_voxel_grayscale_dilation_extends_edge_samples_and_preserves_depth():
    values = np.array([[9, 1, 2], [4, 5, 6], [2, 3, 1000]], np.int16)
    image = MedicalImage(sitk.GetImageFromArray(values))
    operator = block(
        "morphology", mode="grayscale", operation="dilate", radius_xyz=[1, 1], kernel_shape="box"
    )
    result = operator.execute({"image": image})
    assert operator.state == "pass", operator.error
    output = result.outputs["image"].image
    assert output.GetPixelID() == sitk.sitkInt16
    padded = np.pad(values, 1, mode="edge")
    expected = np.lib.stride_tricks.sliding_window_view(padded, (3, 3)).max(axis=(2, 3))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(output), expected)


def test_physical_grayscale_uses_the_ellipsoid_and_retains_signed_samples():
    values = np.full((3, 5, 7), -50, np.int16)
    values[1, 2, 3] = 1200
    native = sitk.GetImageFromArray(values)
    native.SetSpacing((1.0, 2.0, 4.0))
    morph = block(
        "morphology",
        mode="grayscale",
        operation="dilate",
        radius_units="physical",
        radius_xyz=[2.1, 2.1, 2.1],
    )
    result = morph.execute({"image": MedicalImage(native)})
    assert morph.state == "pass", morph.error
    expected = values.copy()
    expected[1, 2, 1:6] = 1200
    expected[1, (1, 3), 3] = 1200
    out = result.outputs["image"].image
    assert out.GetPixelID() == sitk.sitkInt16
    np.testing.assert_array_equal(sitk.GetArrayFromImage(out), expected)


@pytest.mark.parametrize("units", ["voxel", "physical"])
def test_binary_edges_are_zero_extended_through_compound_operation(units):
    image = MedicalImage(sitk.GetImageFromArray(np.ones((3, 3), np.uint8)))
    params = {"radius_units": units, "kernel_shape": "box"}
    eroded = block("morphology", operation="erode", **params).execute({"image": image})
    expected = np.zeros((3, 3), np.uint8)
    expected[1, 1] = 1
    np.testing.assert_array_equal(sitk.GetArrayFromImage(eroded.outputs["image"].image), expected)
    closed = block("morphology", operation="close", **params).execute({"image": image})
    assert np.all(sitk.GetArrayFromImage(closed.outputs["image"].image) == 1)


def test_native_connected_components_relabel_by_size_or_scan_and_remove_small():
    values = np.zeros((4, 8, 8), np.uint8)
    values[0, 0, 0] = 1
    values[1, 1, 1] = 1
    values[2, 4:6, 5:7] = 1
    image = MedicalImage(sitk.GetImageFromArray(values))
    face = block("connected_components").execute({"image": image}).outputs
    assert face["count"] == 3
    assert face["info"]["samples_by_label"] == [4, 1, 1]
    assert sitk.GetArrayFromImage(face["labels"].image)[2, 4, 5] == 1
    full = (
        block("connected_components", connectivity="full", ordering="scan")
        .execute({"image": image})
        .outputs
    )
    assert full["count"] == 2
    assert full["info"]["samples_by_label"] == [2, 4]
    assert sitk.GetArrayFromImage(full["labels"].image)[1, 1, 1] == 1
    selected = (
        block("connected_components", connectivity="full", minimum_samples=3)
        .execute({"image": image})
        .outputs
    )
    assert selected["count"] == selected["info"]["removed_count"] == 1
    assert selected["info"]["samples_by_label"] == [4]


def test_invalid_radius_stays_contained_and_no_output_is_emitted():
    image = MedicalImage(sitk.Image(6, 5, 7, sitk.sitkUInt8))
    for radius, units, message in (
        ([1, 2], "voxel", "match the image dimension"),
        ([1.5], "voxel", "whole numbers"),
        ([1000], "physical", "not exceed 64 voxels"),
    ):
        operator = block("morphology", radius_xyz=radius, radius_units=units)
        assert operator.execute({"image": image}) is None
        assert message in operator.error
        assert not operator.current_emissions


def test_saved_notebook_cleanup_matches_native_closing_and_overlays(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    path = root / "morphology_notebook/mri_morphology_cleanup.json"
    saved = tmp_path / path.name
    registry = builtin_registry()
    graph = Graph.load(path, registry)
    try:
        graph.save(saved)
    finally:
        graph.close()

    data = root / "vector_region_growing_notebook/data"
    t1 = sitk.ReadImage(str(data / "atlas_t1_crop.mha"))
    atlas = sitk.ReadImage(str(data / "atlas_labels_crop.mha"))
    truth = sitk.GetArrayViewFromImage(atlas) == 43
    initial = sitk.ConfidenceConnected(
        sitk.Cast(t1, sitk.sitkFloat64), [(24, 26, 20)], 0, 2.0, 1, 43
    )
    closed = sitk.BinaryMorphologicalClosing(
        initial, [1, 1, 1], sitk.sitkBall, foregroundValue=43, safeBorder=True
    )
    labels = sitk.RelabelComponent(sitk.ConnectedComponent(closed == 43))

    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        graph.run()
        errors = {b.name: b.error for b in graph.processing_blocks() if b.state != "pass"}
        assert not errors
        compare = graph.blocks["comparison"].last_result.outputs["image"]
        baseline = graph.blocks["mri_view"].last_result.outputs["image"]
        overrides = [entry for entry in graph.filmstrip.snapshot() if entry["override"] is not None]
        assert len(overrides) == 1 and compare.shape == (53, 101)
        assert metadata(compare)["ticket"] == overrides[0]["ticket"]
        assert overrides[0]["state"] == "pass"
        results = (
            ("grow", "before_dice", initial, 3242, 3181, 0),
            ("close", "after_dice", closed, 3743, 3670, 52),
        )
        assert truth.sum() == 7145
        for block_id, metric_id, native, voxels, overlap, offset in results:
            result = graph.blocks[block_id].last_result
            actual = result.outputs["image"].image
            assert same_geometry(actual, t1, tolerance=0.0)
            assert result.payloads["image"]["ticket"] == overrides[0]["ticket"]
            expected = sitk.GetArrayViewFromImage(native)
            np.testing.assert_array_equal(sitk.GetArrayViewFromImage(actual), expected)
            mask = expected == 43
            assert mask.sum() == voxels and (mask & truth).sum() == overlap
            observed = graph.blocks[metric_id].last_result.outputs["metrics"]
            assert observed["dice"] == pytest.approx(2 * overlap / (voxels + truth.sum()))
            panel = compare[:, offset : offset + 49]
            np.testing.assert_array_equal(panel[~mask[20]], baseline[~mask[20]])
            assert np.any(panel[mask[20]] > baseline[mask[20]])
        result = graph.blocks["components"].last_result.outputs
        assert result["count"] == 1
        assert result["info"]["samples_by_label"] == [3743]
        np.testing.assert_array_equal(
            sitk.GetArrayViewFromImage(result["labels"].image), sitk.GetArrayViewFromImage(labels)
        )
    finally:
        graph.close()
