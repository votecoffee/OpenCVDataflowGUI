"""Verify medical point mapping and landmark review through normal graph entry points."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.plugin_dialog import PluginDialogContext
from opencv_dataflow.simpleitk_image import MedicalImage, geometry
from opencv_dataflow.simpleitk_transforms import transform_record
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")

_EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "examples/SimpleITK Tools/composite_transform/landmark_review.json"
)


def test_affine_point_mapping_checks_images_frames_and_tickets_in_both_directions():
    fixed = sitk.Image([21, 24], sitk.sitkUInt8)
    fixed.SetDirection((0, -1, 1, 0))
    fixed.SetOrigin((12.0, 0.0))
    fixed.SetSpacing((0.8, 1.2))
    moving = sitk.Image([26, 20], sitk.sitkUInt8)
    moving.SetOrigin((1.0, -1.0))
    moving.SetSpacing((0.5, 1.3))
    record = transform_record(
        [[1, 0.2, 2], [-0.1, 1, -1], [0, 0, 1]],
        geometry(fixed),
        geometry(moving),
        {
            "block_type": "fixture",
            "backend": "SimpleITK",
            "backend_version": "fixture",
            "settings": {},
            "diagnostics": {},
        },
        None,
    )
    clock = TicketClock()
    fixed_ticket = clock.issue("fixed", "fixed", "fixed")
    moving_ticket = clock.issue("moving", "fixed", "moving")
    inputs = {
        "fixed": ValuePacket(MedicalImage(fixed), {"ticket": fixed_ticket}),
        "moving": ValuePacket(MedicalImage(moving), {"ticket": moving_ticket}),
        "record": record,
    }
    registry = builtin_registry()
    mapper = registry.create(
        "sitk.map_points",
        parameters={"rows": [[4, 5]], "fixed_frame_id": "F", "moving_frame_id": "M"},
    )
    result = mapper.execute(inputs)
    assert mapper.state == "pass", mapper.error
    mapped = result.outputs["points"]
    assert mapped["frame_id"] == "M"
    assert result.payloads["points"]["ticket"] == moving_ticket
    np.testing.assert_allclose(mapped["points_xyz"], [[7.0, 3.6]], atol=1e-12)
    assert mapper.execute({**inputs, "points": mapped}) is None
    assert "different physical frames" in mapper.error

    mapper.parameters["direction"] = "moving_to_fixed"
    inverse = mapper.execute({**inputs, "points": ValuePacket(mapped, {"ticket": moving_ticket})})
    assert mapper.state == "pass", mapper.error
    assert inverse.outputs["points"]["frame_id"] == "F"
    assert inverse.payloads["points"]["ticket"] == fixed_ticket
    np.testing.assert_allclose(inverse.outputs["points"]["points_xyz"], [[4.0, 5.0]], atol=1e-12)
    assert (
        mapper.execute({**inputs, "points": ValuePacket(mapped, {"ticket": fixed_ticket})}) is None
    )
    assert "different tickets" in mapper.error
    assert mapper.execute({**inputs, "fixed": MedicalImage(moving), "points": mapped}) is None
    assert "fixed grid differs" in mapper.error

    outside = mapper.execute({**inputs, "points": [[-20, 2]]})
    assert mapper.state == "fail"
    assert outside.outputs["inside"] == [False]
    assert outside.fail_reasons[0]["code"] == "outside_medical_grid"
    assert outside.outputs["points"]["points_xyz"][0][0] < 0


def test_saved_composite_maps_mri_landmarks_and_projects_only_points_near_each_plane(tmp_path):
    registry = builtin_registry()
    project = tmp_path / "landmarks.json"
    original = Graph.load(_EXAMPLE, registry)
    try:
        original.save(project)
    finally:
        original.close()
    graph = Graph.load(project, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.set_run_profile("debug")
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        mapper = graph.blocks["mapping"]
        result = mapper.last_result
        mapped = result.outputs["points"]
        np.testing.assert_allclose(
            mapped["points_xyz"][0], [-18.48326844, -30.41791535, 14.10984916], atol=1e-6
        )
        assert result.outputs["inside"] == [True] * 4
        for block_id in ("aligned_view", "moving_view"):
            view = graph.blocks[block_id].last_result
            assert view.outputs["plane"]["landmarks"]["visible_count"] == 3
            markers = view.drawings["Physical landmarks"]
            assert markers.from_output and markers.source == "preview"
            assert len(markers.objects) == 3
            assert not np.array_equal(view.outputs["preview"], view.graphics["Physical landmarks"])
        mapper.parameters["direction"] = "moving_to_fixed"
        assert mapper.execute({**mapper.last_inputs, "points": mapped}) is None
        assert "affine-only record" in mapper.error
    finally:
        graph.close()


def test_linked_review_popout_draws_landmarks_from_the_completed_snapshot(app):
    graph = Graph.load(_EXAMPLE, builtin_registry())
    context = None
    try:
        graph.set_run_profile("debug")
        graph.run()
        block = graph.blocks["moving_view"]
        context = PluginDialogContext(graph, block)
        dialog = block.create_plugin_review_dialog(None, context)
        try:
            view = dialog.views["xy"]
            marker = block.last_result.drawings["Physical landmarks"].objects[0]
            x, y = (round(n) for n in marker.points[0])
            color = view.image.toImage().pixelColor(x, y)
            assert (color.red(), color.green(), color.blue()) == (80, 230, 255)
        finally:
            dialog.close()
    finally:
        if context is not None:
            context._close()
        graph.close()
