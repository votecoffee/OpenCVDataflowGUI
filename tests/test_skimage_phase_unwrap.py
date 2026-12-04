"""Exercise wrapped radians, masked support, periodic connectivity and physical grids."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.simpleitk_image import MedicalImage
from opencv_dataflow.tickets import TicketClock

restoration = pytest.importorskip("skimage.restoration")
PROJECT = (
    Path(__file__).resolve().parents[1] / "examples/skimage tools/phase_unwrap/phase_unwrap.json"
)
TAU = 2 * np.pi


def _block(suffix="", **parameters):
    return builtin_registry().create("skimage.unwrap_phase" + suffix, parameters=parameters)


def _wrap(phase):
    return (phase + np.pi) % TAU - np.pi


def _assert_relative(actual, truth, tolerance):
    delta = actual - truth
    cycles = round(float(np.median(delta)) / TAU)
    np.testing.assert_allclose(delta, cycles * TAU, atol=tolerance, rtol=0)


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_example_recovers_radians_and_keeps_source_ticket_grid_and_shadow(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        source = graph.blocks["wrapped"].last_result
        result = graph.blocks["unwrap"].last_result
        y, x = np.mgrid[:72, :112]
        valid = (x - 57) ** 2 + (y - 35) ** 2 > 12**2
        truth = -7 + 0.31 * x + 0.08 * y + 0.6 * np.sin(y / 12)
        output = result.outputs["unwrapped_phase"]
        np.testing.assert_array_equal(result.outputs["valid_mask"], 255 * valid)
        assert output.dtype == np.float64
        assert np.isnan(output[~valid]).all()
        _assert_relative(output[valid], truth[valid], 1.3e-7)
        for port in ("unwrapped_phase", "valid_mask"):
            for key in ("spatial", "ticket"):
                assert result.payloads[port][key] == source.payloads["image"][key]
        assert bool(result.graphics) == (profile == "debug")
    finally:
        graph.close()


def test_x_wrap_joins_masked_components_across_opposite_faces():
    x = np.r_[np.arange(9), np.arange(-9, 0)]
    truth = np.tile(3.18 + x * 0.22, (9, 1))
    phase = _wrap(truth)
    mask = np.full(phase.shape, 255, np.uint8)
    mask[:, 5:13] = 0
    valid = mask != 0
    inputs = {"wrapped_phase": phase, "mask": mask}
    separate = _block().execute(inputs).outputs["unwrapped_phase"]
    assert np.max(np.abs(separate[:, 0] - separate[:, -1])) > 6
    periodic = _block(wrap_x=True)
    result = periodic.execute(inputs)
    native = restoration.unwrap_phase(
        np.ma.array(np.where(valid, phase, 0), mask=~valid), wrap_around=(False, True)
    )
    actual = result.outputs["unwrapped_phase"]
    np.testing.assert_array_equal(actual, native.filled(np.nan))
    np.testing.assert_array_equal(periodic.execute(inputs).outputs["unwrapped_phase"], actual)
    _assert_relative(actual[valid], truth[valid], 1e-12)
    assert result.outputs["info"]["wrap_axes"] == ["x"]


def test_volume_matches_native_z_axis_and_preserves_anisotropic_rotated_grid():
    sitk = pytest.importorskip("SimpleITK")
    z, y, x = np.mgrid[:13, :15, :21]
    truth = 0.64 * x + 0.25 * y + 1.2 * np.sin(TAU * z / 13)
    phase = _wrap(truth)
    phase[4, 4, 3] = np.inf
    mask = np.ones(phase.shape, np.uint8)
    mask[5:9, 7:9, 3:6] = 0
    valid = (mask != 0) & np.isfinite(phase)
    source = sitk.GetImageFromArray(phase)
    source.SetSpacing((0.4, 0.8, 1.5))
    source.SetOrigin((8, 12, -9))
    source.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    selection = sitk.GetImageFromArray(mask)
    selection.CopyInformation(source)

    block = _block("_volume", wrap_z=True)
    wrapped = MedicalImage(source)
    result = block.execute({"wrapped_phase": wrapped, "mask": MedicalImage(selection)})
    assert result and result.passed, block.error
    expected = restoration.unwrap_phase(
        np.ma.array(np.where(valid, phase, 0), mask=~valid), wrap_around=(True, False, False)
    )
    unwrapped = result.outputs["unwrapped_phase"].image
    validity = result.outputs["valid_mask"].image
    for value in (unwrapped, validity):
        assert value.IsSameImageGeometryAs(source)
    actual = sitk.GetArrayFromImage(unwrapped)
    np.testing.assert_array_equal(actual, expected.filled(np.nan))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(validity), valid * 255)
    _assert_relative(actual[valid], truth[valid], 1e-12)

    selection.SetOrigin((8, 13, -9))
    assert block.execute({"wrapped_phase": wrapped, "mask": MedicalImage(selection)}) is None
    assert "same physical grid" in block.error


def test_invalid_inputs_and_empty_selection_follow_block_failure_contracts():
    phase = np.zeros((4, 5), np.float32)
    block = _block()
    assert block.execute({"wrapped_phase": phase + 4}) is None
    assert "within [-π, π]" in block.error
    assert block.execute({"wrapped_phase": phase.astype(np.uint16)}) is None
    assert block.execute({"wrapped_phase": phase[:1]}) is None
    empty = block.execute({"wrapped_phase": phase, "mask": np.zeros_like(phase, dtype=np.uint8)})
    assert empty is not None and not empty.passed
    assert empty.fail_reasons[0]["code"] == "phase_unwrap_no_phase_support"
    assert np.isnan(empty.outputs["unwrapped_phase"]).all()
    assert not empty.outputs["valid_mask"].any()

    mask = np.full(phase.shape, 255, np.uint8)
    a = frame([5, 4], "a")
    b = frame([5, 4], "b")
    source = ValuePacket(phase, {"spatial": a})
    selection = ValuePacket(mask, {"spatial": b})
    assert block.execute({"wrapped_phase": source, "mask": selection}) is None
    assert "coordinate frame differs" in block.error
    aligned_grid = _block(mask_alignment="pixel_grid")
    assert aligned_grid.execute({"wrapped_phase": source, "mask": selection}).passed
    clock = TicketClock()
    source = ValuePacket(phase, {"spatial": a, "ticket": clock.issue("left")})
    selection = ValuePacket(mask, {"spatial": a, "ticket": clock.issue("right")})
    assert block.execute({"wrapped_phase": source, "mask": selection}) is None
    assert "same ticket" in block.error
