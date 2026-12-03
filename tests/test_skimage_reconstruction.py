"""Native parity, footprint validation, and saved reconstruction graphs."""

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import generate_binary_structure

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

morphology = pytest.importorskip("skimage.morphology")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
IMAGE = EXAMPLES / "skimage tools/morphological_reconstruction/morphological_reconstruction.json"
VOLUME = EXAMPLES / "SimpleITK Tools/reconstruction_volume/reconstruction_volume.json"


def block(volume=False, **parameters):
    type_id = "skimage.reconstruction_volume" if volume else "skimage.reconstruction"
    return builtin_registry().create(type_id, parameters=parameters)


@pytest.mark.parametrize("method", ["dilation", "erosion"])
def test_reconstruction_matches_native_with_rectangular_directed_footprint(method):
    mask = np.full((8, 16), 500, np.uint16)
    mask[2, 2:10] = 65300
    mask[2, 11:15] = 54400
    seed = np.full((8, 16), 500, np.float32)
    seed[2, 2] = 63200.5
    if method == "erosion":
        mask, seed = 65535 - mask, 65535 - seed
    footprint = [[1, 1, 0], [0, 1, 1]]
    tool = block(method=method, shape="custom", custom_kernel=footprint, offset=[0, 1])
    result = tool.execute({"seed": seed, "mask": mask})
    assert result is not None, tool.error
    expected = seed.copy()
    expected[2, 2:10] = seed[2, 2]
    expected[2, 11:15] = mask[2, 11:15]  # The two-pixel hop bridges the one-pixel gap.
    centered = [[0, 0, 1, 1, 0], [0, 0, 0, 1, 1], [0, 0, 0, 0, 0]]
    native = morphology.reconstruction(
        seed.astype(float), mask.astype(float), method=method, footprint=np.asarray(centered)
    )
    np.testing.assert_array_equal(native, expected)
    np.testing.assert_array_equal(result.outputs["image"], expected)
    np.testing.assert_array_equal(
        result.outputs["changed"], (expected != seed).astype(np.uint8) * 255
    )
    assert result.outputs["image"].dtype == np.float32
    assert result.outputs["info"]["offset"] == [0, 1]
    assert result.drawings["changed"].source == "mask"


def test_order_grid_and_parameter_validation():
    seed = np.arange(30, dtype=np.uint16).reshape(5, 6)
    mask = seed // 2
    dilate = block()
    erode = block(method="erosion")
    assert dilate.execute({"seed": seed, "mask": mask}) is None
    assert "seed ≤ mask" in dilate.error
    assert erode.execute({"seed": mask, "mask": seed}) is None
    assert "seed ≥ mask" in erode.error
    assert dilate.execute({"seed": seed, "mask": mask[:, :-1]}) is None
    assert "matching dimensions" in dilate.error
    assert dilate.execute({"seed": seed.astype(float) * np.nan, "mask": mask}) is None
    assert "finite" in dilate.error
    rectangle = block(kernel=4)
    assert rectangle.execute({"seed": mask, "mask": seed}) is None
    assert "explicit offset" in rectangle.error
    limited = block(kernel=31)
    large = np.zeros((410, 410), np.uint8)
    assert limited.execute({"seed": large, "mask": large}) is None
    assert "work limit" in limited.error
    identity = block(kernel=1)
    result = identity.execute({"seed": mask, "mask": seed})
    assert result is not None, identity.error
    np.testing.assert_array_equal(result.outputs["image"], mask)
    assert result.outputs["info"]["changed_samples"] == 0


def test_tagged_mismatch_and_explicit_pixel_alignment():
    clock = TicketClock()
    a = clock.issue("seed")
    b = clock.issue("mask")
    spatial = frame([9, 7], "mask")
    seed = ValuePacket(np.zeros((7, 9), np.uint8), {"spatial": spatial, "ticket": a})
    mask = ValuePacket(np.ones((7, 9), np.uint16), {"spatial": spatial, "ticket": b})
    tool = block()
    assert tool.execute({"seed": seed, "mask": mask}) is None
    assert "different tickets" in tool.error
    seed = ValuePacket(seed.value, {"spatial": frame([9, 7], "seed"), "ticket": a})
    assert tool.execute({"seed": seed, "mask": mask}) is None
    assert "coordinate frame" in tool.error
    aligned = block(alignment="pixel_grid")
    result = aligned.execute({"seed": seed, "mask": mask})
    assert result is not None, aligned.error
    assert result.payloads["image"]["ticket"] == b
    assert result.payloads["image"]["spatial"] == spatial
    assert result.outputs["image"].dtype == np.uint16


@pytest.mark.parametrize("method", ["dilation", "erosion"])
def test_volume_parity_preserves_int32_samples_and_geometry(method):
    sitk = pytest.importorskip("SimpleITK")
    shape = (10, 12, 14)
    mask_array = np.full(shape, -2_000_000_000, np.int32)
    mask_array[2:6, 3:9, 4:10] += 600_000_000
    seed_array = np.full(shape, -2_000_000_000, np.int32)
    seed_array[3, 4, 5] += 587_000_007
    if method == "erosion":
        seed_array, mask_array = -seed_array, -mask_array
    seed = sitk.GetImageFromArray(seed_array)
    mask = sitk.GetImageFromArray(mask_array)
    mask.SetSpacing((0.4, 0.95, 1.3))
    mask.SetOrigin((5.0, -0.5, 9.0))
    mask.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    seed.CopyInformation(mask)
    tool = block(volume=True, method=method, connectivity="18")
    result = tool.execute({"seed": MedicalImage(seed), "mask": MedicalImage(mask)})
    assert result is not None, tool.error
    image, changed = (result.outputs[name].image for name in ("image", "changed"))
    expected = morphology.reconstruction(
        seed_array, mask_array, method=method, footprint=generate_binary_structure(3, 2)
    )
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), expected)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(changed), expected != seed_array)
    assert image.GetPixelID() == sitk.sitkInt32
    assert all(same_geometry(mask, item, tolerance=0) for item in (image, changed))


def test_volume_rejects_shifted_grid_and_lossy_integer_conversion():
    sitk = pytest.importorskip("SimpleITK")
    seed = sitk.GetImageFromArray(np.zeros((6, 7, 8), np.uint64))
    mask = sitk.GetImageFromArray(np.full((6, 7, 8), 2**53 + 1, np.uint64))
    tool = block(volume=True, alignment="physical_grid")
    mask.SetOrigin((1, 0, 0))
    assert tool.execute({"seed": MedicalImage(seed), "mask": MedicalImage(mask)}) is None
    assert "physical grid" in tool.error
    seed.CopyInformation(mask)
    assert tool.execute({"seed": MedicalImage(seed), "mask": MedicalImage(mask)}) is None
    assert "±2^53" in tool.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_image_graph_preserves_plate_boundaries(profile):
    graph = Graph.load(IMAGE, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks())
        plate = graph.blocks["image"].last_result.outputs["image"]
        for key, patch, value in (
            ("open", np.s_[9:12, 79:82], 4000),
            ("close", np.s_[44:47, 64:67], 38000),
        ):
            expected = plate.copy()
            expected[patch] = value
            result = graph.blocks[key].last_result
            np.testing.assert_array_equal(result.outputs["image"], expected)
            assert plate.dtype == result.outputs["image"].dtype == np.uint16
            assert bool(result.drawings) == (profile == "debug")
    finally:
        graph.close()


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_volume_graph_distinguishes_face_and_corner_connectivity(profile):
    sitk = pytest.importorskip("SimpleITK")
    graph = Graph.load(VOLUME, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks())
        mask = graph.blocks["mask"].last_result.outputs["image"].image
        for key, diagonal_value, count in (("face", 800, 59), ("corner", 29000, 95)):
            result = graph.blocks[key].last_result
            image = result.outputs["image"].image
            assert same_geometry(mask, image, tolerance=0)
            native = sitk.GetArrayFromImage(image)
            assert native[3, 3, 4] == 32000
            assert native[6, 7, 8] == diagonal_value
            assert native[9, 10, 14] == 800
            assert result.outputs["info"]["changed_samples"] == count
    finally:
        graph.close()
