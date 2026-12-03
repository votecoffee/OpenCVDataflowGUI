"""Native parity, concurrent smoothing, and saved examples for morphological contours."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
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
IMAGE = EXAMPLES / "skimage tools/morphological_contours/morphological_contours.json"
VOLUME = EXAMPLES / "SimpleITK Tools/morphological_contour_volume/morphological_contour_volume.json"
CHAN = "morphological_chan_vese"
GEODESIC = "morphological_geodesic_active_contour"


def block(name, **parameters):
    return builtin_registry().create(f"skimage.{name}", parameters=parameters)


def test_region_driven_mask_matches_native_with_color_and_asymmetric_weights():
    y, x = np.indices((23, 31))
    values = np.where((x - 15) ** 2 + (y - 11) ** 2 <= 64, 42800, 6100).astype(np.uint16)
    rgba = np.stack((values, values // 2, values // 3, np.full_like(values, 200)), axis=-1)
    image = ImageArray(rgba, "rgba")
    initial = (x - 15) ** 2 + (y - 11) ** 2 <= 25
    tool = block(CHAN, iterations=6, smoothing=0, lambda1=0.8, lambda2=1.2)
    result = tool.execute({"image": image, "mask": initial.astype(np.uint8) * 255})
    assert result is not None, tool.error
    luminance = np.einsum("ijk,k->ij", rgba[..., :3].astype(float) / 65535, (0.299, 0.587, 0.114))
    expected = segmentation.morphological_chan_vese(
        luminance, 6, initial, smoothing=0, lambda1=0.8, lambda2=1.2
    )
    np.testing.assert_array_equal(result.outputs["mask"], expected.astype(np.uint8) * 255)
    np.testing.assert_array_equal(result.outputs["image"], image)
    assert result.outputs["image"].color_format == "rgba"


@pytest.mark.parametrize("wired", [False, True])
def test_geodesic_indicator_and_auto_threshold_match_native(wired):
    y, x = np.indices((22, 30))
    source = np.where((x - 14) ** 2 + (y - 11) ** 2 < 64, 53000, 7500).astype(np.uint16)
    seed = (x - 14) ** 2 + (y - 11) ** 2 <= 36
    expected_indicator = segmentation.inverse_gaussian_gradient(
        source.astype(float) / 65535, alpha=70, sigma=1.4
    )
    inputs = {"image": source, "mask": seed.astype(np.uint8)}
    if wired:
        # Deliberately change the support so it differs from the built-in edge image.
        expected_indicator = np.sqrt(expected_indicator)
        inputs["edge_indicator"] = expected_indicator
    tool = block(GEODESIC, iterations=7, smoothing=0, alpha=70, sigma=1.4, balloon=0.7)
    result = tool.execute(inputs)
    assert result is not None, tool.error
    expected_mask = segmentation.morphological_geodesic_active_contour(
        expected_indicator, 7, seed, smoothing=0, threshold="auto", balloon=0.7
    )
    np.testing.assert_allclose(result.outputs["edge_indicator"], expected_indicator)
    np.testing.assert_array_equal(result.outputs["mask"], expected_mask.astype(np.uint8) * 255)
    assert result.outputs["info"]["threshold"] == pytest.approx(
        np.percentile(expected_indicator, 40)
    )


def test_parallel_runs_isolate_upstream_smoothing_cycle(monkeypatch):
    native = segmentation.morphological_chan_vese
    namespace = native.__globals__

    def forbidden(_):
        raise AssertionError("The block touched the process-global curvature iterator")

    monkeypatch.setitem(namespace, "_curvop", forbidden)
    rng = np.random.default_rng(4135)
    image = rng.random((25, 28))
    seed = (rng.random(image.shape) > 0.32).astype(np.uint8)

    def run(name):
        tool = block(name, iterations=3, smoothing=1)
        result = tool.execute({"image": image, "mask": seed})
        assert result is not None, tool.error
        return result.outputs["mask"]

    expected = {name: run(name) for name in (CHAN, GEODESIC)}
    names = [CHAN, GEODESIC] * 4
    with ThreadPoolExecutor(max_workers=4) as worker:
        for name, mask in zip(names, worker.map(run, names), strict=True):
            np.testing.assert_array_equal(mask, expected[name])
    assert namespace["_curvop"] is forbidden


def test_invalid_grid_seed_and_work_are_contained():
    clock = TicketClock()
    image = np.zeros((10, 12), np.uint8)
    image_payload = {"spatial": frame([12, 10], "reference"), "ticket": clock.issue("image")}
    tagged = ValuePacket(image, image_payload)
    other = ValuePacket(np.ones_like(image) * 0.5, {"spatial": frame([12, 10], "other")})
    tool = block(GEODESIC, iterations=2)
    assert tool.execute({"image": tagged, "edge_indicator": other}) is None
    assert "coordinate frame" in tool.error
    assert tool.execute({"image": image, "edge_indicator": np.ones_like(image) * 1.2}) is None
    assert "[0, 1]" in tool.error
    assert tool.execute({"image": image, "mask": np.zeros_like(image)}) is None
    assert "inside and outside" in tool.error
    bounded = block(CHAN, iterations=500, smoothing=8)
    assert bounded.execute({"image": np.zeros((512, 512), np.uint8)}) is None
    assert "work limit" in bounded.error


def test_volume_mask_and_edge_grid_and_ticket_validation():
    sitk = pytest.importorskip("SimpleITK")
    pixels = np.zeros((12, 13, 15), np.uint8)
    seed = pixels.copy()
    seed[3:8, 4:9, 5:10] = 1
    native = sitk.GetImageFromArray(pixels)
    native.SetSpacing((0.7, 0.8, 1.5))
    native.SetOrigin((4.0, -3.0, 19.0))
    initial = sitk.GetImageFromArray(seed)
    initial.CopyInformation(native)
    edge = sitk.GetImageFromArray(pixels.astype(np.float32) + 0.5)
    edge.CopyInformation(native)
    clock = TicketClock()
    first = ValuePacket(MedicalImage(native), {"ticket": clock.issue("camera")})
    other = ValuePacket(MedicalImage(initial), {"ticket": clock.issue("seed")})
    tool = block(CHAN + "_volume", iterations=1)
    assert tool.execute({"image": first, "mask": other}) is None
    assert "different ticket" in tool.error
    shifted = sitk.Image(edge)
    shifted.SetOrigin((4.1, -3.0, 19.0))
    gac = block(GEODESIC + "_volume", iterations=1, seed_alignment="physical_grid")
    assert (
        gac.execute({"image": first, "mask": other, "edge_indicator": MedicalImage(shifted)})
        is None
    )
    assert "physical grid" in gac.error
    result = gac.execute({"image": first, "mask": other, "edge_indicator": MedicalImage(edge)})
    assert result is not None, gac.error
    output = result.outputs["edge_indicator"].image
    assert same_geometry(native, output, tolerance=0)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(output), sitk.GetArrayFromImage(edge))
    assert result.payloads["mask"]["ticket"] == first.payload["ticket"]


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_morphological_examples_match_ground_truth_and_keep_grid(profile):
    graph = Graph.load(IMAGE, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks())
        truth = cv2.imread(str(IMAGE.parent / "assets/truth.png"), cv2.IMREAD_GRAYSCALE) > 0
        for key in ("chan", "geodesic"):
            result = graph.blocks[key].last_result
            mask = result.outputs["mask"] > 0
            assert (mask & truth).sum() / (mask | truth).sum() > 0.995
            assert result.outputs["image"].dtype == np.uint16
            assert bool(result.drawings) == (profile == "debug")
    finally:
        graph.close()


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_calibrated_volume_example_passes_dice_scores(profile):
    pytest.importorskip("SimpleITK")
    graph = Graph.load(VOLUME, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        source = graph.blocks["image"].last_result.outputs["image"].image
        for key, dice in (("chan", 0.985), ("geodesic", 0.96)):
            result = graph.blocks[key].last_result
            assert same_geometry(result.outputs["mask"].image, source, tolerance=0)
            assert graph.blocks[f"{key}_score"].last_result.score > dice
        indicator = graph.blocks["geodesic"].last_result.outputs["edge_indicator"].image
        assert same_geometry(indicator, source, tolerance=0)
    finally:
        graph.close()
