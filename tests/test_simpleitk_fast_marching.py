"""Check native spacing, speed barriers and the saved MRI graph."""

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import ValuePacket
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
    seed = {
        "model": "simpleitk_coordinates_v1",
        "space": "physical",
        "frame_id": f"medical:{source.identity}",
        "points_xyz": [list(native.TransformIndexToPhysicalPoint((3, 3, 3)))],
    }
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


@pytest.mark.parametrize("mapping", ["sigmoid", "reciprocal"])
def test_edge_speed_matches_the_declared_mapping_and_native_grid(mapping):
    x, y = np.meshgrid(np.arange(16), np.arange(12))
    native = sitk.GetImageFromArray((x**2 + y).astype(np.float32))
    native.SetSpacing((1.3, 2.1))
    native.SetOrigin((7.5, -11.0))
    block = builtin_registry().create(
        "sitk.edge_speed",
        parameters={"gradient_sigma": 0, "mapping": mapping, "gradient_scale": 2, "midpoint": 5},
    )
    result = block.execute({"image": MedicalImage(native)})
    assert result is not None, block.error
    gradient = sitk.GradientMagnitude(sitk.Cast(native, sitk.sitkFloat64))
    values = sitk.GetArrayViewFromImage(gradient).astype(np.float64)
    if mapping == "sigmoid":
        expected = 1.0 / (1.0 + np.exp((values - 5.0) / 2.0))
    else:
        expected = 1.0 / (1.0 + values / 2.0)
    output = result.outputs["image"].image
    assert same_geometry(output, native, tolerance=0)
    np.testing.assert_allclose(sitk.GetArrayViewFromImage(output), expected, rtol=1e-6)
    np.testing.assert_array_equal(
        sitk.GetArrayViewFromImage(result.outputs["gradient"].image),
        sitk.GetArrayViewFromImage(gradient),
    )


def test_fast_marching_rejects_seed_documents_bound_to_another_frame():
    native = sitk.GetImageFromArray(np.ones((5, 6), np.float32))
    tool = march()
    seed = {"model": "simpleitk_coordinates_v1", "space": "physical",
            "frame_id": "different-frame", "points_xyz": [[2, 2]]}
    assert tool.execute({"speed": MedicalImage(native), "seeds": seed}) is None
    assert "different physical frames" in tool.error
