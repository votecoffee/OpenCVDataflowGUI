"""Verify native medical registration schedules, diagnostics and saved behavior."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow import simpleitk_registration
from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry

sitk = pytest.importorskip("SimpleITK")


def _analytic_pair():
    y, x = np.indices((40, 52))
    values = 25 * np.exp(-((y - 17) ** 2 + (x - 20) ** 2) / 15) + 45 * np.exp(
        -((y - 30) ** 2 + (x - 39) ** 2) / 17
    )
    fixed = sitk.GetImageFromArray(values.astype(np.float32))
    fixed.SetSpacing((1.25, 0.8))
    moved = sitk.Resample(fixed, fixed, sitk.TranslationTransform(2, (5.25, 2.8)), sitk.sitkLinear)
    return {"fixed": MedicalImage(fixed), "moving": MedicalImage(moved)}


def test_seeded_sampling_uses_each_levels_fraction_and_full_output_grid():
    inputs = _analytic_pair()
    parameters = {
        "shrink_factors": [4, 2, 1],
        "smoothing_sigmas": [2, 1, 0],
        "smoothing_sigma_units": "voxels",
        "sampling": "random",
        "sampling_seed": 73,
        "sampling_fractions_per_level": [1.0, 0.8, 0.6],
    }
    registry = builtin_registry()
    outputs = []
    for _ in range(2):
        block = registry.create("sitk.register_translation", parameters=parameters)
        result = block.execute(inputs)
        assert block.state == "pass", block.error
        outputs.append(result.outputs)
    np.testing.assert_allclose(outputs[0]["offset_xyz"], outputs[1]["offset_xyz"], atol=1e-6)
    np.testing.assert_allclose(outputs[0]["offset_xyz"], [-5.25, -2.8], atol=0.08)
    info = outputs[0]["info"]
    assert info["smoothing_sigma_units"] == "voxels"
    assert info["sampling_fraction"] == 0.6
    assert info["sampling_seed"] == 73
    assert same_geometry(outputs[0]["image"].image, inputs["fixed"].image, tolerance=0)
    assert [level["sampling_fraction"] for level in info["levels"]] == [1, 0.8, 0.6]
    assert [level["planned_samples"] for level in info["levels"]] == [130, 416, 1248]
    for level in info["levels"]:
        assert 0 < level["metric_valid_points"] <= level["planned_samples"]
        assert level["metric_value"] <= level["initial_metric"]
        assert level["iterations"] > 0 and level["stop_condition"]


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        ({"shrink_factors": [2, 1]}, "one smoothing sigma per shrink factor"),
        ({"shrink_factors": [1, 2], "smoothing_sigmas": [0, 0]}, "coarse-to-fine order"),
        ({"shrink_factors": [40, 1], "smoothing_sigmas": [1, 0]}, "coarsest level"),
        (
            {
                "shrink_factors": [4, 1],
                "smoothing_sigmas": [1, 0],
                "sampling": "random",
                "sampling_fractions_per_level": [0.001, 0.5],
            },
            "fewer than one nominal voxel at level 1",
        ),
    ],
)
def test_invalid_registration_schedule_fails_before_emitting(parameters, message):
    block = builtin_registry().create("sitk.register_translation", parameters=parameters)
    assert block.execute(_analytic_pair()) is None
    assert message in block.error
    assert not block.current_emissions


def test_registration_budget_counts_all_levels(monkeypatch):
    monkeypatch.setattr(simpleitk_registration, "_MAX_SAMPLE_ITERATIONS", 2200)
    registry = builtin_registry()
    inputs = _analytic_pair()
    single = registry.create("sitk.register_translation", parameters={"iterations": 1})
    assert single.execute(inputs) is not None
    multi = registry.create(
        "sitk.register_translation",
        parameters={"iterations": 1, "shrink_factors": [2, 1], "smoothing_sigmas": [0, 0]},
    )
    assert multi.execute(inputs) is None
    assert "work budget exceeded" in multi.error
    assert not multi.current_emissions


def test_saved_multiresolution_mri_recovers_large_shift_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    saved = tmp_path / "multiresolution-registration.json"
    original = Graph.load(root / "multiresolution_registration/hippocampus_001.json", registry)
    try:
        original.save(saved)
    finally:
        original.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        expected = [-9, 7, -5]
        register = graph.blocks["register"]
        fit = register.last_result.outputs
        assert np.linalg.norm(np.subtract(fit["offset_xyz"], expected)) < 0.005
        info = fit["info"]
        levels = info["levels"]
        assert [level["fixed_size_xyz"] for level in levels] == [
            [8, 12, 8],
            [17, 25, 17],
            [35, 51, 35],
        ]
        assert info["iterations"] == sum(level["iterations"] for level in levels)
        assert info["initial_metric"] == levels[0]["initial_metric"]
        assert info["metric_value"] == levels[-1]["metric_value"]
        assert graph.blocks["after"].last_result.outputs["metrics"]["dice"] > 0.97

        register.parameters.update(shrink_factors=[1], smoothing_sigmas=[0.0])
        graph.run()
        baseline = register.last_result.outputs
        assert len(baseline["info"]["levels"]) == 1
        assert np.linalg.norm(np.subtract(baseline["offset_xyz"], expected)) > 8.0
        assert graph.blocks["after"].last_result.outputs["metrics"]["dice"] < 0.05
    finally:
        graph.close()
