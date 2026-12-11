"""Check native STAPLE estimates, input contracts and the MRI consensus project."""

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


def test_staple_requires_valid_label_votes_prior_and_alignment():
    registry = builtin_registry()
    tool = registry.create("sitk.staple")
    first = sitk.Image(7, 9, sitk.sitkUInt16)
    other = sitk.Image(first)
    empty = {"labels": MedicalImage(first), "labels_b": MedicalImage(other)}
    assert tool.execute(empty) is None
    assert "foreground and background" in tool.error
    assert not tool.current_emissions
    first[2:6, 2:7] = 7
    other[1:7, 2:7] = 7
    clock = TicketClock()
    inputs = {
        "labels": ValuePacket(MedicalImage(first), {"ticket": clock.issue("a", "fixed", "one")}),
        "labels_b": ValuePacket(MedicalImage(other), {"ticket": clock.issue("b", "fixed", "two")}),
    }
    assert tool.execute(inputs) is None
    assert "different tickets" in tool.error
    assert not tool.current_emissions

    tool = registry.create(
        "sitk.staple",
        parameters={
            "input_alignment": "physical_grid",
            "foreground_value": 7,
            "confidence_weight": 4.0,
        },
    )
    assert tool.execute(inputs) is None
    assert "scaled foreground prior" in tool.error
    assert not tool.current_emissions
    tool.parameters["confidence_weight"] = 1.0
    result = tool.execute(inputs)
    assert tool.state == "pass", tool.error
    assert result.payloads["probability"]["ticket"]["value"] == "one"
    assert same_geometry(result.outputs["probability"].image, first, tolerance=0)
    other.SetSpacing((1.0, 1.5))
    assert tool.execute({"labels": MedicalImage(first), "labels_b": MedicalImage(other)}) is None
    assert "exact label grid" in tool.error
    assert not tool.current_emissions


def test_saved_consensus_matches_native_staple_and_majority_after_relocation(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    path = root / "segmentation_consensus_notebook/mri_segmentation_consensus.json"
    saved = tmp_path / path.name
    registry = builtin_registry()
    graph = Graph.load(path, registry)
    try:
        graph.save(saved)
    finally:
        graph.close()

    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        graph.run()
        errors = {
            node.name: node.error for node in graph.processing_blocks() if node.state != "pass"
        }
        assert not errors
        inputs = [
            graph.blocks[name].last_result.outputs["image"].image
            for name in ("threshold", "confidence", "contour")
        ]
        native = sitk.STAPLEImageFilter()
        native.SetMaximumIterations(100)
        probability = native.Execute(inputs)
        posterior = sitk.GetArrayViewFromImage(probability)
        staple = graph.blocks["staple"].last_result.outputs
        np.testing.assert_allclose(
            sitk.GetArrayViewFromImage(staple["probability"].image),
            posterior,
            rtol=1e-12,
            atol=1e-12,
        )
        truth = sitk.GetArrayViewFromImage(graph.blocks["truth"].last_result.outputs["image"].image)
        truth = truth == 1
        candidates = np.stack([sitk.GetArrayViewFromImage(image) == 1 for image in inputs])
        majority = candidates.sum(axis=0) >= 2
        assert int(majority.sum()) == 2014
        assert staple["count"] == 1545
        assert np.count_nonzero(majority != (posterior > 0.95)) == 469
        for row, name, sens, spec in zip(
            staple["info"]["estimates"],
            ("labels", "labels_b", "labels_c"),
            native.GetSensitivity(),
            native.GetSpecificity(),
            strict=True,
        ):
            assert row["port"] == name
            assert row["sensitivity"] == pytest.approx(sens)
            assert row["specificity"] == pytest.approx(spec)
        assert staple["info"]["iterations"] == native.GetElapsedIterations()

        comparison = graph.blocks["comparison"].last_result.outputs["image"]
        baseline = graph.blocks["mri_view"].last_result.outputs["image"]
        entries = [entry for entry in graph.filmstrip.snapshot() if entry["override"] is not None]
        assert len(entries) == 1 and entries[0]["state"] == "pass"
        assert metadata(comparison)["ticket"] == entries[0]["ticket"]
        assert comparison.shape == (51, 73)
        for name, expected, offset in (("majority", majority, 0), ("staple", posterior > 0.95, 38)):
            observed = graph.blocks[name].last_result.outputs["image"].image
            assert same_geometry(observed, inputs[0], tolerance=0)
            np.testing.assert_array_equal(sitk.GetArrayViewFromImage(observed), expected)
            dice = graph.blocks[name + "_dice"].last_result.outputs["metrics"]["dice"]
            assert dice == pytest.approx(
                2 * (expected & truth).sum() / (expected.sum() + truth.sum())
            )
            panel = comparison[:, offset : offset + 35]
            np.testing.assert_array_equal(panel[~expected[11]], baseline[~expected[11]])
            assert np.any(panel[expected[11]] > baseline[expected[11]])
    finally:
        graph.close()
