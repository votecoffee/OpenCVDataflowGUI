"""Native phase registration, mask support, and saved geometry replay."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.ndimage import fourier_shift

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

registration = pytest.importorskip("skimage.registration")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples/skimage tools"


def tool(**parameters):
    return builtin_registry().create("skimage.phase_cross_correlation", parameters=parameters)


@pytest.mark.parametrize(("mode", "native"), [("phase", "phase"), ("none", None)])
def test_subpixel_shift_and_diagnostics_match_native_in_xy_order(mode, native):
    a = np.random.default_rng(62).normal(10, 2, (63, 81))
    b = np.fft.ifftn(fourier_shift(np.fft.fftn(a), (2.35, -4.70))).real
    reference_frame, moving_frame = frame([81, 63], "reference"), frame([81, 63], "moving")
    ticket = TicketClock().issue("fixture")
    block = tool(normalization=mode, upsample_factor=20)
    result = block.execute(
        {
            "reference": ValuePacket(a, {"spatial": reference_frame}),
            "moving": ValuePacket(b, {"spatial": moving_frame, "ticket": ticket}),
        }
    )
    assert result is not None and result.passed, block.error
    shift, error, phase = registration.phase_cross_correlation(
        a,
        b,
        upsample_factor=20,
        normalization=native,
    )
    transform = result.outputs["alignment_transform"]
    np.testing.assert_allclose(shift, [-2.35, 4.70], atol=1e-12)
    np.testing.assert_allclose(np.asarray(transform["source_to_target"])[:2, 2], shift[::-1])
    assert result.outputs["error"] == pytest.approx(error)
    assert result.outputs["phase_difference"] == pytest.approx(phase)
    assert transform["source_spatial"] == moving_frame
    assert transform["target_spatial"] == reference_frame
    assert result.payloads["alignment_transform"]["ticket"] == ticket


def test_masked_unequal_grids_translate_pixel_origins():
    a = np.random.default_rng(62).normal(10, 2, (77, 91))
    moving = a[9:65, 11:70].copy()
    mask = np.ones(a.shape, dtype=np.uint8) * 255
    mask[:3] = 0
    block = tool()
    result = block.execute({"reference": a, "moving": moving, "reference_mask": mask})
    assert result is not None and result.passed, block.error
    assert result.outputs["shift"]["x"] == pytest.approx(11)
    assert result.outputs["shift"]["y"] == pytest.approx(9)
    assert result.outputs["error"] is result.outputs["phase_difference"] is NO_VALUE
    assert result.outputs["status"] == "masked"
    mask[:] = 0
    empty = block.execute({"reference": a, "moving": moving, "reference_mask": mask})
    assert empty is not None and not empty.passed
    assert empty.outputs["alignment_transform"] is NO_VALUE
    assert empty.outputs["status"] == "phase_insufficient_texture"


def test_spatial_disambiguation_recovers_shift_beyond_half_the_width():
    a = np.zeros((61, 83), dtype=np.float64)
    patch = np.random.default_rng(10).random((29, 20))
    a[14:43, 5:25] = patch
    b = np.zeros_like(a)
    b[14:43, 56:76] = patch
    block = tool(upsample_factor=1, disambiguate=True, normalization="none")
    result = block.execute({"reference": a, "moving": b})
    assert result is not None and result.passed, block.error
    assert result.outputs["shift"]["x"] == -51
    assert result.outputs["shift"]["y"] == 0


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_translation_example_applies_both_transforms(profile):
    path = EXAMPLES / "phase_cross_correlation/phase_cross_correlation.json"
    graph = Graph.load(path, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks()), [
            (block.id, block.error) for block in graph.processing_blocks()
        ]
        ref = graph.blocks["reference"].last_result.outputs["image"].astype(float)
        for key, x, y in (("subpixel", 4.70, -2.35), ("masked", -14, 9)):
            shift = graph.blocks[key].last_result.outputs["shift"]
            np.testing.assert_allclose([shift["x"], shift["y"]], [x, y], atol=0.051)
        a = graph.blocks["masked_warp"].last_result.outputs["image"]
        np.testing.assert_array_equal(a[18:95, 6:85], ref[18:95, 6:85])
        before = graph.blocks["fractional"].last_result.outputs["image"]
        after = graph.blocks["subpixel_warp"].last_result.outputs["image"]
        assert np.linalg.norm(after - ref) < 0.4 * np.linalg.norm(before - ref)
    finally:
        graph.close()


def test_scikit_image_logpolar_example_recovers_the_known_similarity():
    graph = Graph.load(
        EXAMPLES / "logpolar_similarity/logpolar_similarity.json", builtin_registry()
    )
    try:
        graph.run()
        block = graph.blocks["register"]
        result = block.last_result
        assert result is not None and result.passed, block.error
        assert result.outputs["info"]["polar_backend"] == "scikit-image"
        assert result.outputs["angle"] == pytest.approx(-145, abs=0.3)
        assert result.outputs["scale"] == pytest.approx(1 / 0.93, abs=0.003)
        forward = np.vstack((cv2.getRotationMatrix2D((95.5, 95.5), 145, 0.93), [0, 0, 1]))
        forward[:2, 2] += [-3, 6]
        actual = np.asarray(result.outputs["transform"]["source_to_target"])
        points = np.array([[51, 65, 1], [125, 66, 1], [76, 132, 1]])
        residual = (actual @ forward @ points.T).T - points
        assert np.max(np.linalg.norm(residual[:, :2], axis=1)) < 0.3
    finally:
        graph.close()
