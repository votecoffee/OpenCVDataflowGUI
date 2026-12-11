"""Verify points and landmark overlays in the saved composite MRI example."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import metadata
from opencv_dataflow.plugin_dialog import PluginDialogContext

sitk = pytest.importorskip("SimpleITK")

_EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "examples/SimpleITK Tools/composite_transform_notebook/mri_landmark_replay.json"
)


def test_mri_landmark_replay_maps_and_projects_the_saved_points(tmp_path, app):
    registry = builtin_registry()
    saved = tmp_path / "review.json"
    original = Graph.load(_EXAMPLE, registry)
    try:
        original.save(saved)
    finally:
        original.close()

    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.filmstrip_enabled = True
        graph.set_run_profile("balanced")
        graph.run()
        assert not {
            block.id: block.error for block in graph.processing_blocks() if block.state != "pass"
        }

        def outputs(key):
            return graph.blocks[key].last_result.outputs

        fixed = outputs("fixed")["image"].image
        moving = outputs("global_image")["image"].image
        indices = graph.blocks["fixed_points"].parameters["rows"]
        points = np.array([fixed.TransformIndexToPhysicalPoint(row) for row in indices])
        np.testing.assert_array_equal(outputs("fixed_points")["coordinates"]["points_xyz"], points)
        truth = outputs("truth")["image"].image
        assert all(truth[tuple(row)] == 1 for row in indices)

        spline_record, shift_record = outputs("load_chain")["record"]["stages"]
        spline = sitk.BSplineTransformInitializer(fixed, [3, 3, 3], 3)
        spline.SetParameters(spline_record["spline"]["coefficients"])
        shift = sitk.TranslationTransform(3, [row[-1] for row in shift_record["matrix"][:3]])
        expected = np.array([shift.TransformPoint(spline.TransformPoint(row)) for row in points])
        mapper = graph.blocks["mapping"]
        mapped = mapper.last_result.outputs["points"]
        np.testing.assert_allclose(mapped["points_xyz"], expected, rtol=0, atol=1e-10)
        assert mapper.last_result.outputs["inside"] == [True] * 4
        assert mapped["frame_id"] == "moving-mri"
        np.testing.assert_allclose(
            outputs("moving_indices")["coordinates"]["points_xyz"],
            [moving.TransformPhysicalPointToContinuousIndex(row) for row in expected],
            rtol=0,
            atol=1e-10,
        )

        panel = outputs("comparison")["image"]
        assert panel.shape == (51, 73, 3)
        for key, world, start in (("fixed_view", points, 0), ("moving_view", expected, 38)):
            result = graph.blocks[key].last_result
            plane = result.outputs["plane"]
            assert plane["landmarks"]["input_count"] == 4
            assert plane["landmarks"]["visible_count"] == 3
            markers = result.drawings["Physical landmarks"]
            assert len(markers.objects) == 3 and markers.from_output
            # The test grid points toward negative physical X/Y as pixel indices increase.
            origin = np.array(plane["origin_xyz"])
            np.testing.assert_allclose(
                [marker.points[0] for marker in markers.objects],
                origin[:2] - world[:3, :2],
                atol=1e-10,
            )
            overlay = outputs(key + "_overlay")["image"]
            np.testing.assert_array_equal(panel[:, start : start + 35], overlay)
            for marker in markers.objects:
                x, y = (round(n) for n in marker.points[0])
                assert overlay[y, x].tolist() == [255, 230, 80]

        rows = [row for row in graph.filmstrip.snapshot() if row["override"] is not None]
        assert len(rows) == 1 and rows[0]["ticket"] == metadata(panel)["ticket"]
        assert rows[0]["state"] == "pass"

        graph.set_run_profile("debug")
        graph.run()
        block = graph.blocks["moving_view"]
        context = PluginDialogContext(graph, block)
        try:
            dialog = block.create_plugin_review_dialog(None, context)
            try:
                view = dialog.views["xy"]
                marker = block.last_result.drawings["Physical landmarks"].objects[0]
                x, y = (round(n) for n in marker.points[0])
                color = view.image.toImage().pixelColor(x, y)
                assert (color.red(), color.green(), color.blue()) == (80, 230, 255)
                assert len(dialog.views) == 3
            finally:
                dialog.close()
        finally:
            context._close()

        mapper.parameters["direction"] = "moving_to_fixed"
        assert mapper.execute({**mapper.last_inputs, "points": mapped}) is None
        assert "affine-only record" in mapper.error
    finally:
        graph.close()
