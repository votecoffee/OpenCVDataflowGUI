"""Check native spacing, speed barriers and the saved MRI graph."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def march(**parameters):
    return builtin_registry().create("sitk.fast_marching", parameters=parameters)


def test_calibrated_3d_arrivals_and_stop_boundary():
    native = sitk.GetImageFromArray(np.ones((7, 7, 7), np.float32))
    native.SetSpacing((2.0, 3.0, 5.0))
    native.SetOrigin((8, 9, 10))
    native.SetDirection((0.0, -1.0, 0, 1, 0, 0, 0, 0, 1))
    native.SetMetaData("sample_origin", "test acquisition")
    source = MedicalImage(native)
    mapper = builtin_registry().create("sitk.index_to_physical", parameters={"rows": [[3, 3, 3]]})
    seed = mapper.execute({"image": source}).outputs["coordinates"]
    tool = march(stop_time=6, normalization_factor=2)
    result = tool.execute({"speed": source, "seeds": seed})
    assert tool.state == "pass", tool.error
    labels, arrival = (result.outputs[name].image for name in ("image", "arrival"))
    assert labels.GetPixelID() == sitk.sitkUInt8
    assert arrival.GetPixelID() == sitk.sitkFloat64
    for image in (labels, arrival):
        assert same_geometry(native, image, tolerance=0)
        assert image.GetMetaData("sample_origin") == "test acquisition"
    assert result.outputs["count"] == 5
    assert result.outputs["info"]["seed_indices_xyz"] == [[3, 3, 3]]
    assert arrival[3, 3, 3] == 0
    assert arrival[4, 3, 3] == 4
    assert arrival[3, 4, 3] == 6
    assert arrival[3, 3, 4] == -1
    assert arrival[5, 3, 3] == -1
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(labels), sitk.GetArrayFromImage(arrival) >= 0
    )


@pytest.mark.parametrize("use_mask", [False, True])
def test_barrier_blocks_propagation_and_mask_can_have_its_own_ticket(use_mask):
    domain = np.ones((5, 7), np.uint8)
    domain[:, 3] = 0
    source = MedicalImage(sitk.GetImageFromArray(np.ones_like(domain) if use_mask else domain))
    inputs = {"speed": source}
    if use_mask:
        clock = TicketClock()
        inputs = {
            "speed": ValuePacket(source, {"ticket": clock.issue("source", "fixed", "speed")}),
            "mask": ValuePacket(
                MedicalImage(sitk.GetImageFromArray(domain)),
                {"ticket": clock.issue("domain", "fixed", "reference")},
            ),
        }
        strict = march(seeds_xyz=[[1, 1]])
        assert strict.execute(inputs) is None
        assert "different tickets" in strict.error
    tool = march(stop_time=100, seeds_xyz=[[1, 1]], input_alignment="physical_grid")
    result = tool.execute(inputs)
    assert tool.state == "pass", tool.error
    assert result.outputs["count"] == 15
    arrivals = sitk.GetArrayFromImage(result.outputs["arrival"].image)
    assert np.all(arrivals[:, :3] >= 0)
    assert np.all(arrivals[:, 3:] == -1)


@pytest.mark.parametrize(
    "speed,expected",
    [(float("nan"), "finite and nonnegative"), (-1.0, "finite and nonnegative"), (0, "zero speed")],
)
def test_invalid_sample_or_seed_emits_nothing(speed, expected):
    samples = np.ones((4, 4), np.float64)
    samples[1, 1] = speed
    tool = march(seeds_xyz=[[1, 1]])
    assert tool.execute({"speed": MedicalImage(sitk.GetImageFromArray(samples))}) is None
    assert expected in tool.error
    assert not tool.current_emissions


def test_saved_mri_uses_same_named_frame_for_speed_and_review_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    copy = tmp_path / "mri-fast-marching.json"
    graph = Graph.load(root / "fast_marching/hippocampus_001.json", registry)
    try:
        graph.save(copy)
    finally:
        graph.close()
    graph = Graph.load(copy, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        result = graph.blocks["front"].last_result
        assert result.outputs["count"] == 142
        assert result.outputs["arrival"].image[18, 37, 11] == 0
        assert result.payloads["arrival"]["ticket"]["value"] == "hippocampus_001"
        review = graph.blocks["review"].last_result
        assert review.outputs["plane"]["center_xyz"] == [-19, -38, 12]
        assert review.outputs["mask"][48, 48] == 255
    finally:
        graph.close()
