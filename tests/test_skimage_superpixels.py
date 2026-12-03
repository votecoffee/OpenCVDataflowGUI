"""Native parity, work limits, and saved 2D/3D SLIC examples."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

segmentation = pytest.importorskip("skimage.segmentation")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
IMAGE = EXAMPLES / "skimage tools/slic_superpixels/slic_superpixels.json"
VOLUME = EXAMPLES / "SimpleITK Tools/slic_volume/slic_volume.json"


def block(kind="slic", **parameters):
    return builtin_registry().create(f"skimage.{kind}", parameters=parameters)


@pytest.mark.parametrize("start,space", [(0, "auto"), (1, "rgb")])
def test_masked_bgra_slic_matches_native_and_preserves_zero(start, space):
    y, x = np.indices((25, 37))
    rgb = np.stack((x * 1500, y * 1950, (x + y) * 920), axis=-1).astype(np.uint16)
    bgra = ImageArray(np.dstack((rgb[..., ::-1], np.full(x.shape, 315, np.uint16))), "bgra")
    mask = (x > 4) & (x < 32) & (y > 3) & (y < 21)
    tool = block(
        n_segments=11,
        start_label=start,
        algorithm="slico",
        compactness=1.2,
        color_space=space,
        sigma_mode="per_axis",
        sigma_y=0.6,
        sigma_x=0.2,
        spacing_y=1.6,
        spacing_x=0.9,
        boundary_mode="inner",
        min_size_factor=0.35,
    )
    result = tool.execute({"image": bgra, "mask": mask.astype(np.uint8)})
    assert result is not None, tool.error
    outputs = result.outputs
    expected = segmentation.slic(
        rgb,
        n_segments=11,
        start_label=start,
        slic_zero=True,
        compactness=1.2,
        convert2lab=space == "auto",
        sigma=(0.6, 0.2),
        spacing=(1.6, 0.9),
        mask=mask,
        channel_axis=-1,
        min_size_factor=0.35,
    )
    expected_edges = segmentation.find_boundaries(expected, mode="inner", background=start - 1)
    np.testing.assert_array_equal(outputs["labels"], expected)
    np.testing.assert_array_equal(
        outputs["boundaries"], (expected_edges & mask).astype(np.uint8) * 255
    )
    np.testing.assert_array_equal(outputs["image"], bgra)
    assert outputs["image"].color_format == "bgra"
    assert outputs["count"] == len(np.unique(expected[mask]))
    assert np.all(outputs["preview"][~mask] == 0)
    assert np.all(np.any(outputs["preview"][expected == start] != 0, axis=-1))


def test_one_masked_seed_and_disconnected_components():
    image = np.zeros((12, 13), np.uint8)
    mask = np.zeros_like(image)
    mask[2, 3] = mask[7, 9] = 255
    for connectivity, count in ((True, 2), (False, 1)):
        tool = block(n_segments=1, enforce_connectivity=connectivity, start_label=0)
        result = tool.execute({"image": image, "mask": mask})
        assert result is not None, tool.error
        assert result.outputs["count"] == count
        np.testing.assert_array_equal(result.outputs["labels"] >= 0, mask != 0)


@pytest.mark.parametrize("masked", [False, True])
def test_full_grid_matches_native_with_or_without_a_wired_mask(masked):
    y, x = np.indices((20, 24))
    image = np.where(x > 12, 30 + 0.2 * y, 70 + 0.2 * x).astype(np.float32)
    tool = block(n_segments=8, compactness=0.4)
    inputs = {"image": image}
    native_mask = np.ones(image.shape, dtype=bool) if masked else None
    if masked:
        inputs["mask"] = native_mask.astype(np.uint8)
    result = tool.execute(inputs)
    assert result is not None, tool.error
    expected = segmentation.slic(
        image, n_segments=8, compactness=0.4, mask=native_mask, channel_axis=None
    )
    np.testing.assert_array_equal(result.outputs["labels"], expected)


def test_masked_nonfinite_exclusion_is_limited_to_unsmoothed_images():
    image = np.arange(200, dtype=np.float64).reshape(10, 20)
    mask = np.zeros_like(image, dtype=np.uint8)
    mask[2:8, 5:16] = 1
    image[mask == 0] = np.nan
    tool = block(n_segments=5)
    result = tool.execute({"image": image, "mask": mask})
    assert result is not None, tool.error
    np.testing.assert_array_equal(result.outputs["labels"] > 0, mask > 0)
    smooth = block(n_segments=5, sigma=1)
    assert smooth.execute({"image": image, "mask": mask}) is None
    assert "finite" in smooth.error


def test_mask_provenance_and_work_limits_are_contained():
    clock = TicketClock()
    tagged_frame = frame([12, 10], "camera")
    image = np.zeros((10, 12), np.uint8)
    first = ValuePacket(image, {"spatial": tagged_frame, "ticket": clock.issue("camera")})
    roi = image.copy()
    roi[2:9, 3:10] = 1
    second = ValuePacket(roi, {"spatial": tagged_frame, "ticket": clock.issue("mask")})
    normal = block(n_segments=4)
    assert normal.execute({"image": first, "mask": second}) is None
    assert "different ticket" in normal.error
    aligned = block(n_segments=4, mask_alignment="pixel_grid")
    result = aligned.execute({"image": first, "mask": second})
    assert result is not None, aligned.error
    assert result.payloads["labels"]["spatial"] == tagged_frame
    assert result.payloads["labels"]["ticket"] == first.payload["ticket"]
    assert normal.execute({"image": image, "mask": np.zeros_like(image)}) is None
    assert "no samples" in normal.error
    large = np.ones((70, 80), np.uint8)
    large_roi = large.copy()
    large_roi[0] = 0
    bounded = block(n_segments=3000)
    assert bounded.execute({"image": large, "mask": large_roi}) is None
    assert "masked SLIC" in bounded.error
    extreme = block(sigma=1, spacing_x=0.001)
    assert extreme.execute({"image": image}) is None
    assert "smoothing work limit" in extreme.error


def test_volume_uses_zyx_spacing_and_keeps_physical_grid():
    sitk = pytest.importorskip("SimpleITK")
    z, y, x = np.indices((10, 14, 19))
    samples = np.where(x >= 10, 0.5, 0.2) + 0.02 * y + 0.014 * z
    inside = (x > 2) & (y > 2) & (z > 1) & (z < 8)
    native = sitk.GetImageFromArray(samples)
    native.SetSpacing((0.45, 1.2, 2.7))
    native.SetOrigin((3.0, 4.0, -12.0))
    native.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    seed = sitk.GetImageFromArray(inside.astype(np.uint8))
    seed.CopyInformation(native)
    tool = block("slic_volume", n_segments=13, compactness=0.31, sigma=0.2)
    result = tool.execute({"image": MedicalImage(native), "mask": MedicalImage(seed)})
    assert result is not None, tool.error
    expected = segmentation.slic(
        samples,
        n_segments=13,
        compactness=0.31,
        sigma=0.2,
        spacing=(2.7, 1.2, 0.45),
        mask=inside,
        channel_axis=None,
    )
    labels, boundaries = (result.outputs[name].image for name in ("labels", "boundaries"))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(labels), expected)
    assert all(same_geometry(native, output, tolerance=0) for output in (labels, boundaries))
    assert result.outputs["info"]["spacing"] == [2.7, 1.2, 0.45]
    shifted = sitk.Image(seed)
    shifted.SetOrigin((3.01, 4.0, -12.0))
    assert tool.execute({"image": MedicalImage(native), "mask": MedicalImage(shifted)}) is None
    assert "physical grid" in tool.error


def _seam_purity(labels, seam, active):
    ids = labels[active]
    left = np.bincount(ids[~seam[active]], minlength=ids.max() + 1)
    right = np.bincount(ids[seam[active]], minlength=ids.max() + 1)
    return np.maximum(left, right).sum() / ids.size


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_panel_graph_restricts_and_measures_regions(profile):
    graph = Graph.load(IMAGE, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks())
        roi = graph.blocks["roi"].last_result.outputs["mask"] != 0
        result = graph.blocks["slic"].last_result
        labels = result.outputs["labels"]
        np.testing.assert_array_equal(labels > 0, roi)
        seam = np.broadcast_to(np.arange(labels.shape[1]) >= 67, labels.shape)
        assert _seam_purity(labels, seam, roi) > 0.99
        assert graph.blocks["measure"].last_result.outputs["count"] == result.outputs["count"]
        assert bool(result.drawings) == (profile == "debug")
    finally:
        graph.close()


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_volume_labels_preserve_mask_and_grid(profile):
    sitk = pytest.importorskip("SimpleITK")
    graph = Graph.load(VOLUME, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks())
        roi = sitk.GetArrayFromImage(graph.blocks["roi"].last_result.outputs["image"].image) != 0
        original = graph.blocks["image"].last_result.outputs["image"].image
        result = graph.blocks["slic"].last_result
        volume = result.outputs["labels"].image
        labels = sitk.GetArrayFromImage(volume)
        np.testing.assert_array_equal(labels > 0, roi)
        assert same_geometry(original, volume, tolerance=0)
        seam = np.broadcast_to(np.arange(labels.shape[2]) >= 17, labels.shape)
        assert _seam_purity(labels, seam, roi) > 0.99
        np.testing.assert_array_equal(
            graph.blocks["labels"].last_result.outputs["image"], labels[:, 12, :]
        )
    finally:
        graph.close()
