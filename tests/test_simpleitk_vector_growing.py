"""Verify registered medical channels, covariance checks, and a saved atlas replay."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.payloads import metadata
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def test_compose_checks_tickets_grid_scalar_channels_and_precision():
    registry = builtin_registry()
    first = sitk.GetImageFromArray(np.arange(20, dtype=np.uint8).reshape(4, 5))
    first.SetSpacing((0.7, 1.5))
    first.SetMetaData("fixture", "first")
    second = sitk.Cast(first, sitk.sitkFloat32) * 1.5
    clock = TicketClock()
    inputs = {
        "first": ValuePacket(MedicalImage(first), {"ticket": clock.issue("t1", "fixed", "pair")}),
        "second": ValuePacket(
            MedicalImage(second), {"ticket": clock.issue("t2", "fixed", "other")}
        ),
    }
    strict = registry.create("sitk.compose_channels")
    assert strict.execute(inputs) is None
    assert "different tickets" in strict.error
    assert not strict.current_emissions
    compose = registry.create(
        "sitk.compose_channels", parameters={"input_alignment": "physical_grid"}
    )
    result = compose.execute(inputs)
    assert compose.state == "pass", compose.error
    out = result.outputs["image"].image
    assert same_geometry(first, out, tolerance=0)
    assert out.GetMetaData("fixture") == "first"
    assert result.payloads["image"]["ticket"]["value"] == "pair"
    expected = np.stack(
        [sitk.GetArrayViewFromImage(first), sitk.GetArrayViewFromImage(second)], axis=-1
    )
    np.testing.assert_array_equal(sitk.GetArrayViewFromImage(out), expected)

    precision_loss = sitk.GetImageFromArray(np.full((4, 5), 2**53 + 1, dtype=np.uint64))
    precision_loss.CopyInformation(first)
    plain = {"first": MedicalImage(first)}
    assert compose.execute({**plain, "second": MedicalImage(precision_loss)}) is None
    assert "±2^53" in compose.error
    assert compose.execute({**plain, "second": MedicalImage(out)}) is None
    assert "scalar medical image" in compose.error
    second.SetOrigin((0.1, 0.0))
    assert compose.execute({**plain, "second": MedicalImage(second)}) is None
    assert "exact reference grid" in compose.error


@pytest.mark.parametrize("mode", ["duplicate", "volume_nan", "small_variation", "scalar"])
def test_invalid_vector_input_fails_without_emitting(mode):
    yy, xx = np.indices((11, 11), dtype=np.float64)
    if mode == "duplicate":
        native = sitk.GetImageFromArray(np.stack((xx, 3 * xx + 10), axis=-1), isVector=True)
    elif mode == "scalar":
        native = sitk.GetImageFromArray(xx)
    else:
        data = np.stack((xx, yy * 1e-5), axis=-1)
        if mode == "volume_nan":
            data[-1, -1, 0] = np.nan
        native = sitk.GetImageFromArray(data, isVector=True)
    expected = {
        "duplicate": "Initial covariance",
        "volume_nan": "finite intensity samples",
        "small_variation": "Initial covariance",
        "scalar": "at least two vector channels",
    }
    tool = builtin_registry().create("sitk.vector_confidence", parameters={"seeds_xyz": [[5, 5]]})
    assert tool.execute({"image": MedicalImage(native)}) is None
    assert expected[mode] in tool.error
    assert not tool.current_emissions


def test_saved_multichannel_atlas_matches_native_masks_covariance_and_filmstrip(tmp_path):
    root = (
        Path(__file__).resolve().parents[1]
        / "examples/SimpleITK Tools/vector_region_growing_notebook"
    )
    registry = builtin_registry()
    path = root / "mri_vector_region_growing.json"
    saved = tmp_path / path.name
    graph = Graph.load(path, registry)
    try:
        graph.save(saved)
    finally:
        graph.close()

    t1, t2, labels = [
        sitk.ReadImage(str(root / "data" / name))
        for name in ("atlas_t1_crop.mha", "atlas_t2_crop.mha", "atlas_labels_crop.mha")
    ]
    assert same_geometry(t1, t2, tolerance=0) and same_geometry(t1, labels, tolerance=0)
    truth = sitk.GetArrayViewFromImage(labels) == 43
    assert truth.sum() == 7145
    seed = t1.TransformPhysicalPointToIndex((-5.625, -8.625, 13.125))
    assert seed == (24, 26, 20)
    vector = sitk.Compose(sitk.Cast(t1, sitk.sitkFloat64), sitk.Cast(t2, sitk.sitkFloat64))

    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        graph.run()
        errors = {
            block.name: block.error for block in graph.processing_blocks() if block.state != "pass"
        }
        assert not errors
        comparison = graph.blocks["comparison"].last_result.outputs["image"]
        baseline = graph.blocks["t1_view"].last_result.outputs["image"]
        assert comparison.shape == (53, 101)
        rows = [entry for entry in graph.filmstrip.snapshot() if entry["override"] is not None]
        assert len(rows) == 1 and rows[0]["state"] == "pass"
        assert metadata(comparison)["ticket"] == rows[0]["ticket"]

        cases = (("initial", 0, 2575, 2545, 0), ("updated", 2, 3973, 3880, 52))
        for name, iterations, count, intersection, offset in cases:
            native = sitk.VectorConfidenceConnectedImageFilter()
            native.SetSeedList([seed])
            native.SetNumberOfIterations(iterations)
            native.SetMultiplier(4)
            native.SetReplaceValue(43)
            native_labels = native.Execute(vector)
            mask = sitk.GetArrayViewFromImage(native_labels) == 43
            result = graph.blocks[name].last_result
            assert result.payloads["image"]["ticket"] == rows[0]["ticket"]
            actual = result.outputs["image"].image
            assert same_geometry(actual, t1, tolerance=0)
            np.testing.assert_array_equal(
                sitk.GetArrayViewFromImage(actual), sitk.GetArrayViewFromImage(native_labels)
            )
            info = result.outputs["info"]
            assert info["seed_indices_xyz"] == [[24, 26, 20]]
            np.testing.assert_allclose(info["fit_mean"], native.GetMean())
            np.testing.assert_allclose(
                info["fit_covariance"], np.asarray(native.GetCovariance()).reshape((2, 2))
            )
            assert result.outputs["count"] == count
            assert np.count_nonzero(mask & truth) == intersection
            metrics = graph.blocks[name + "_overlap"].last_result.outputs["metrics"]
            assert metrics["dice"] == pytest.approx(2 * intersection / (count + truth.sum()))
            panel = comparison[:, offset : offset + 49]
            np.testing.assert_array_equal(panel[~mask[20]], baseline[~mask[20]])
            assert np.any(panel[mask[20]] > baseline[mask[20]])
    finally:
        graph.close()
