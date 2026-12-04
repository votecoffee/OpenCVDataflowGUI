"""Native flow direction, frame binding, and calibrated volume components."""

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.simpleitk_image import MedicalImage
from opencv_dataflow.tickets import TicketClock

registration = pytest.importorskip("skimage.registration")
PROJECT = (
    Path(__file__).resolve().parents[1]
    / "examples/skimage tools/dense_optical_flow/dense_optical_flow.json"
)


def tool(kind, **parameters):
    return builtin_registry().create(f"skimage.{kind}", parameters=parameters)


@pytest.mark.parametrize("method", ["tvl1", "ilk"])
def test_native_vectors_match_with_output_selection_and_endpoint_binding(method):
    data = gaussian_filter(np.random.default_rng(64).random((48, 61)), 0.9)
    pixels = np.rint(data * 65535).astype(np.uint16)
    moved = np.roll(pixels, (1, -2), axis=(0, 1))
    mask = np.zeros(pixels.shape, dtype=np.uint8)
    mask[5:-5, 5:-5] = 255
    ref_frame, mov_frame = frame([61, 48], "ref"), frame([61, 48], "mov")
    ticket = TicketClock().issue("fixture")
    ref = ValuePacket(pixels, {"spatial": ref_frame, "ticket": ticket})
    mov = ValuePacket(moved, {"spatial": mov_frame})
    options = (
        {"num_iter": 7, "attachment": 12, "tightness": 0.25, "tol": 1e-5}
        if method == "tvl1"
        else {"radius": 5, "gaussian": True}
    )
    block = tool(f"optical_flow_{method}", num_warp=4, prefilter=True, **options)
    actual = block.execute({"reference": ref, "moving": mov, "mask": mask})
    assert actual is not None, block.error
    expected = getattr(registration, f"optical_flow_{method}")(
        pixels,
        moved,
        num_warp=4,
        prefilter=True,
        **options,
    )
    selected = mask != 0
    flow = actual.outputs["flow"].vectors
    np.testing.assert_array_equal(flow[selected], np.moveaxis(expected[::-1], 0, -1)[selected])
    assert np.isnan(flow[~selected]).all()
    assert actual.payloads["flow"]["ticket"] == ticket
    assert actual.payloads["flow"]["spatial"] == ref_frame
    assert actual.outputs["info"]["moving_spatial"] == mov_frame
    warped = builtin_registry().create("cv.warp_flow")
    field = ValuePacket(actual.outputs["flow"], actual.payloads["flow"])
    assert warped.execute({"image": mov, "target": ref, "flow": field}).passed
    unrelated = ValuePacket(moved + 1, {"spatial": mov_frame})
    assert warped.execute({"image": unrelated, "target": ref, "flow": field}) is None
    assert "content/type/encoding does not match" in warped.error
    warped.parameters["direction"] = "source_to_target"
    assert warped.execute({"image": mov, "target": ref, "flow": field}) is None
    assert "direction contradicts" in warped.error


@pytest.mark.parametrize("method", ["tvl1", "ilk"])
def test_volume_field_matches_native_and_rotates_physical_vectors(method):
    sitk = pytest.importorskip("SimpleITK")
    samples = gaussian_filter(np.random.default_rng(63).random((17, 21, 24)), 1.0)
    moved = shift(samples, (0.75, -0.5, 1), order=1, mode="reflect")
    reference, moving = (sitk.GetImageFromArray(a) for a in (samples, moved))
    reference.SetSpacing((0.4, 0.8, 1.5))
    reference.SetOrigin((8, 12, -9))
    reference.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    moving.CopyInformation(reference)
    options = {"num_iter": 5} if method == "tvl1" else {"radius": 3}
    block = tool("optical_flow_volume", method=method, num_warp=3, precision="float64", **options)
    inputs = {"reference": MedicalImage(reference), "moving": MedicalImage(moving)}
    result = block.execute(inputs)
    assert result is not None, block.error
    native = getattr(registration, f"optical_flow_{method}")(
        samples,
        moved,
        num_warp=3,
        dtype=np.float64,
        **options,
    )
    xyz = np.moveaxis(native[::-1], 0, -1)
    expected = np.stack((-0.8 * xyz[..., 1], 0.4 * xyz[..., 0], 1.5 * xyz[..., 2]), axis=-1)
    flow = result.outputs["flow"].image
    assert flow.GetDirection() == reference.GetDirection()
    assert flow.GetOrigin() == reference.GetOrigin()
    assert flow.GetSpacing() == reference.GetSpacing()
    np.testing.assert_allclose(sitk.GetArrayFromImage(flow), expected)
    moving.SetSpacing((1, 1, 1))
    assert block.execute({"reference": inputs["reference"], "moving": MedicalImage(moving)}) is None
    assert "same physical grid" in block.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_flow_example_recovers_known_displacement(profile):
    graph = Graph.load(PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks()), [
            (block.id, block.error) for block in graph.processing_blocks()
        ]
        interior = np.s_[21:-21, 21:-21]
        reference = graph.blocks["reference"].last_result.outputs["image"].astype(np.float64)
        moving = graph.blocks["moving"].last_result.outputs["image"]
        original_error = np.mean(np.abs(reference - moving)[interior])
        for method in ("tvl1", "ilk"):
            vectors = graph.blocks[method].last_result.outputs["flow"].vectors[interior]
            endpoint_error = np.linalg.norm(vectors - [2.25, -1.75], axis=-1).mean()
            assert endpoint_error < 0.09
            moved = graph.blocks[method + "_warp"].last_result.outputs["image"]
            assert np.mean(np.abs(reference - moved)[interior]) < 0.25 * original_error
    finally:
        graph.close()
