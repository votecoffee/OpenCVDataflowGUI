"""Native, provenance, probability, and saved-graph checks for random walker."""

import importlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock, ticket_key

segmentation = pytest.importorskip("skimage.segmentation")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
IMAGE_PROJECT = EXAMPLES / "skimage tools" / "random_walker" / "random_walker.json"
VOLUME_PROJECT = EXAMPLES / "SimpleITK Tools" / "random_walker_volume" / "random_walker_volume.json"


def tool(**parameters):
    return builtin_registry().create("skimage.random_walker", parameters=parameters)


@pytest.mark.parametrize("mode", ["bf", "cg_j", "cg", "cg_mg"])
def test_sparse_rgb_ids_and_probability_planes_match_native(mode):
    if mode == "cg_mg":
        pytest.importorskip("pyamg")
    y, x = np.indices((13, 17))
    color = np.stack((x * 10, y * 13, x * 5 + y * 4), axis=-1).astype(np.uint8)
    markers = np.zeros((13, 17), np.int32)
    markers[3:7, 3:6] = 21
    markers[8:11, 12:15] = 2**31 - 1
    spatial = frame([17, 13], "camera")
    ticket = TicketClock().issue("camera")
    payload = {"spatial": spatial, "ticket": ticket}
    block = tool(
        mode=mode,
        beta=12,
        tolerance=1e-7,
        spacing_y=1.7,
        channel_axis="last",
        probabilities=True,
    )
    result = block.execute(
        {
            "image": ValuePacket(ImageArray(color, "rgb"), payload),
            "markers": ValuePacket(markers, payload),
        }
    )
    assert result is not None, block.error
    expected = segmentation.random_walker(
        color.astype(float) / 255,
        np.where(markers == 0, 0, np.where(markers == 21, 1, 2)),
        beta=12,
        mode="bf",
        spacing=(1.7, 1),
        channel_axis=-1,
        return_full_prob=True,
    )
    ids = np.array([21, 2**31 - 1])
    np.testing.assert_array_equal(result.outputs["labels"], ids[np.argmax(expected, axis=0)])
    group = result.outputs["probabilities"]
    assert group.labels == ("21", str(2**31 - 1))
    for index, packet in enumerate(group.items):
        assert packet.value.dtype == np.float32
        np.testing.assert_allclose(packet.value, expected[index], atol=2e-4)
        assert packet.payload["class_id"] == ids[index]
        assert packet.payload["spatial"] == spatial
        assert ticket_key(packet.payload["ticket"]) == ticket_key(ticket)


def test_inactive_and_unseeded_regions_stay_inactive_and_isolated_seed_is_retained():
    samples = np.ones((10, 16), np.float32) * 0.5
    markers = np.zeros(samples.shape, np.int16)
    markers[:, 8] = -7
    markers[2, 1] = 2
    markers[7, 6] = 18
    markers[3:6, 11:14] = -2
    markers[4, 12] = 420
    blocked = markers < 0
    samples[blocked] = np.nan
    block = tool(probabilities=True, mode="bf")
    result = block.execute({"image": samples, "markers": markers})
    assert result is not None, block.error
    labels = result.outputs["labels"]
    assert np.all(labels[:, 8] == -1)
    assert labels[4, 12] == 420
    assert labels[0, 12] == -1
    assert (labels[:, :8] > 0).all()
    assert result.outputs["info"]["unreachable_samples"] == 61
    maps = result.outputs["probabilities"]
    assert maps.labels == ("2", "18", "420")
    total = np.sum([np.asarray(packet.value) for packet in maps.items], axis=0)
    np.testing.assert_allclose(total, labels > 0, atol=1e-6)


def test_mask_removes_outside_classes_and_zero_probabilities_is_no_emission():
    samples = np.zeros((12, 14), np.uint16)
    markers = np.zeros(samples.shape, np.int32)
    markers[3, 3], markers[9, 11] = 13, 27
    mask = np.zeros(markers.shape, np.uint8)
    mask[:6] = 255
    block = tool()
    result = block.execute({"image": samples, "markers": markers, "mask": mask})
    assert result is not None, block.error
    np.testing.assert_array_equal(result.outputs["labels"], np.where(mask, 13, -1))
    assert result.outputs["probabilities"] is NO_VALUE


def test_shape_frame_and_ticket_mismatches_are_contained():
    source = np.zeros((8, 10), np.float32)
    seeds = np.ones((8, 10), np.uint8)
    clock = TicketClock()
    ticket = clock.issue("camera")
    spatial = frame([10, 8], "camera")
    payload = {"spatial": spatial, "ticket": ticket}
    image = ValuePacket(source, payload)
    block = tool()
    assert block.execute({"image": image, "markers": seeds[:, :-1]}) is None
    assert "dimensions" in block.error
    markers = ValuePacket(seeds, {**payload, "spatial": frame([10, 8], "other")})
    assert block.execute({"image": image, "markers": markers}) is None
    assert "share a frame" in block.error
    markers = ValuePacket(seeds, {**payload, "ticket": clock.issue("camera")})
    assert block.execute({"image": image, "markers": markers}) is None
    assert "different tickets" in block.error
    assert tool(marker_alignment="pixel_grid").execute({"image": image, "markers": markers})


def test_direct_solver_work_budget_and_missing_pyamg(monkeypatch):
    source = np.zeros((200, 200), np.uint8)
    markers = np.zeros_like(source)
    markers[0, 0], markers[-1, -1] = 2, 45
    block = tool(mode="bf")
    assert block.execute({"image": source, "markers": markers}) is None
    assert "unknown-sample limit" in block.error

    original_import = importlib.import_module

    def unavailable(name, *args, **kwargs):
        if name == "pyamg":
            raise ImportError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("opencv_dataflow.random_walker.importlib.import_module", unavailable)
    markers = np.zeros((9, 9), np.uint8)
    markers[0, 0], markers[-1, -1] = 2, 45
    block = tool(mode="cg_mg")
    assert block.execute({"image": source[:9, :9], "markers": markers}) is None
    assert "Install PyAMG" in block.error


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_2d_example_uses_editable_markers_and_selects_label_probability(profile):
    graph = Graph.load(IMAGE_PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        truth = (
            cv2.imread(str(IMAGE_PROJECT.parent / "assets/truth.png"), cv2.IMREAD_GRAYSCALE) != 0
        )
        predicted = graph.blocks["walk"].last_result.outputs["labels"] == 2
        assert (predicted & truth).sum() / (predicted | truth).sum() > 0.99
        selected = graph.blocks["probability"].last_result
        assert selected.payloads["value"]["class_id"] == 2
        assert selected.outputs["value"][32, 40] == 1
    finally:
        graph.close()


@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_volume_example_preserves_physical_grid_and_scores_known_truth(profile):
    sitk = pytest.importorskip("SimpleITK")
    graph = Graph.load(VOLUME_PROJECT, builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        assert all(b.state == "pass" for b in graph.processing_blocks()), [
            (b.id, b.error) for b in graph.processing_blocks()
        ]
        assert graph.blocks["score"].last_result.outputs["metrics"]["dice"] > 0.99
        data = graph.blocks["walk"].last_result.outputs
        original = graph.blocks["noisy"].last_result.outputs["image"].image
        assert same_geometry(data["labels"].image, original, tolerance=0)
        for item in data["probabilities"].items:
            assert same_geometry(item.value.image, original, tolerance=0)
        prediction = sitk.GetArrayFromImage(data["labels"].image)
        assert np.count_nonzero(prediction == 700) == 824
    finally:
        graph.close()


def test_volume_rejects_shifted_physical_grid():
    sitk = pytest.importorskip("SimpleITK")
    data = sitk.GetImageFromArray(np.zeros((4, 5, 6), np.float32))
    seeds = sitk.GetImageFromArray(np.ones((4, 5, 6), np.uint8))
    seeds.SetOrigin((0.25, 0, 0))
    block = builtin_registry().create(
        "skimage.random_walker_volume", parameters={"marker_alignment": "physical_grid"}
    )
    assert block.execute({"image": MedicalImage(data), "markers": MedicalImage(seeds)}) is None
    assert "physical grid" in block.error
