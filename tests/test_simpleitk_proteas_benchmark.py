"""Check PROTEAS registration against the injected shift and held-out labels."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import metadata
from opencv_dataflow.simpleitk_image import same_geometry

sitk = pytest.importorskip("SimpleITK")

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
        graph.set_run_profile("balanced")
        graph.filmstrip_enabled = True
        graph.run()
        assert not {
            block.id: block.error for block in graph.processing_blocks() if block.state != "pass"
        }

        def outputs(block_id):
            return graph.blocks[block_id].last_result.outputs

        inputs = {
            edge.input: edge.source for edge in graph.connections if edge.target == "register"
        }
        assert inputs == {"fixed": "fixed", "moving": "shift_intensity"}
        fit = outputs("register")["offset_xyz"]
        assert outputs("register")["info"]["execution_mode"] == "isolated"
        injected = np.asarray(graph.blocks["shift_intensity"].parameters["output_to_input"])
        assert injected[:3, 3].tolist() == [4.0, -3.0, 2.0]
        assert np.linalg.norm(np.add(fit, injected[:3, 3])) < maximum_error

        truth = outputs("truth")["image"].image
        shifted = outputs("shift_labels")["image"].image
        recovered = outputs("recover_labels")["image"].image
        assert same_geometry(recovered, truth, tolerance=0)
        independently_recovered = sitk.Resample(
            shifted, truth, sitk.TranslationTransform(3, fit), sitk.sitkNearestNeighbor
        )
        np.testing.assert_array_equal(
            sitk.GetArrayViewFromImage(recovered),
            sitk.GetArrayViewFromImage(independently_recovered),
        )
        reference = sitk.GetArrayViewFromImage(truth) == 2
        before, after = (outputs(key)["metrics"] for key in ("before", "after"))
        for result, candidate in ((before, shifted), (after, recovered)):
            mask = sitk.GetArrayViewFromImage(candidate) == 2
            dice = 2 * np.count_nonzero(reference & mask) / (reference.sum() + mask.sum())
            assert result["label"] == 2 and result["reference_voxels"] == reference.sum()
            assert result["dice"] == pytest.approx(dice)
        assert after["dice"] >= minimum_dice and after["dice"] - before["dice"] > 0.3

        if name == "longitudinal":
            comparison = outputs("reference_change")["metrics"]
            assert comparison["dice"] == pytest.approx(0.07554718757354671)
            assert comparison["reference_voxels"] > after["reference_voxels"]

        panel = outputs("comparison")["image"]
        assert panel.shape == (84, 196, 3)
        for start, key in ((0, "moving_view"), (100, "aligned_view")):
            np.testing.assert_array_equal(panel[:, start : start + 96], outputs(key)["preview"])
            assert outputs(key)["mask"].any()
        rows = [row for row in graph.filmstrip.snapshot() if row["override"] is not None]
        assert len(rows) == 1 and rows[0]["state"] == "pass"
        assert rows[0]["ticket"] == metadata(panel)["ticket"]

        gate = graph.blocks["after"]
        gate.parameters["minimum_dice"] = 1.0
        rejected = gate.execute(
            {"image": outputs("recover_labels")["image"], "reference": outputs("truth")["image"]}
        )
        assert gate.state == "fail" and rejected.fail_reasons[0]["code"] == "label_dice"
        assert rejected.outputs["metrics"]["dice"] == pytest.approx(after["dice"])
    finally:
        graph.close()
