"""Measure registration recovery independently of the fitted metric."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

pytest.importorskip("SimpleITK")

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools/proteas_benchmark"


@pytest.mark.parametrize(
    ("name", "maximum_error", "minimum_dice"),
    [("multimodal", 1.5, 0.65), ("longitudinal", 1.0, 0.85)],
)
def test_proteas_replays_known_shift_against_original_mask(
    tmp_path, name, maximum_error, minimum_dice
):
    registry = builtin_registry()
    project = tmp_path / f"{name}.json"
    graph = Graph.load(_EXAMPLE / f"{name}.json", registry)
    try:
        graph.save(project)
    finally:
        graph.close()

    graph = Graph.load(project, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        registration = graph.blocks["register"]
        assert set(registration.last_inputs) == {"fixed", "moving"}
        fit = registration.last_result.outputs["offset_xyz"]
        expected = [-4.0, 3.0, -2.0]
        assert np.linalg.norm(np.subtract(fit, expected)) < maximum_error
        before, after = (
            graph.blocks[block_id].last_result.outputs["metrics"]
            for block_id in ("before", "after")
        )
        assert before["label"] == after["label"] == 2
        assert after["dice"] >= minimum_dice and after["dice"] - before["dice"] > 0.3
        assert after["reference_voxels"] == before["reference_voxels"]
        if name == "longitudinal":
            comparison = graph.blocks["reference_change"].last_result.outputs["metrics"]
            assert comparison["dice"] == pytest.approx(0.07554718757354671)
            assert comparison["reference_voxels"] > after["reference_voxels"]
    finally:
        graph.close()
