"""Qualify ScanSegment label conventions, isolation and the saved panel recipe."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow import scan_superpixels
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock
from opencv_dataflow.toolbox import block_entry

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/opencv tools/scan_superpixels"
TYPE = "cv.scan_superpixels"


@pytest.fixture(scope="module")
def registry():
    return builtin_registry()


def panel():
    return cv2.imread(str(EXAMPLE / "assets/panel.png"))


@pytest.mark.parametrize(("merge", "thick"), ((True, False), (False, True)))
def test_lab_worker_matches_native_labels_and_boundaries(registry, merge, thick):
    bgr = panel()
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    original = lab.copy()
    native = cv2.ximgproc.createScanSegment(320, 240, 160, 1, merge)
    native.iterate(lab.copy())
    expected = native.getLabels() + int(merge)
    block = registry.create(TYPE, parameters={"merge_small": merge, "thick_boundaries": thick})
    result = block.execute({"image": ImageArray(lab, "lab")})
    assert result and result.passed, block.error
    np.testing.assert_array_equal(lab, original)
    np.testing.assert_array_equal(result.outputs["labels"], expected)
    np.testing.assert_array_equal(
        result.outputs["boundaries"],
        native.getLabelContourMask(thick_line=thick),
    )
    report = result.outputs["report"]
    assert report["unassigned_pixels"] == int(np.count_nonzero(expected == 0))
    assert report["image_count"] == int(np.unique(expected[expected > 0]).size)
    assert report["native_reported_count"] == native.getNumberOfSuperpixels()
    if not merge:
        assert report["native_reported_count"] == 0 and report["image_count"] > 0


def test_mask_and_region_select_positive_ids_in_the_source_grid(registry):
    bgr = panel()
    source = ImageArray(bgr[..., ::-1].copy(), "rgb")
    spatial = frame([320, 240], "panel-camera")
    ticket = TicketClock("scan").issue("camera", "fixed", "part-89")
    payload = {"spatial": spatial, "ticket": ticket}
    mask = np.zeros((240, 320), np.uint8)
    mask[20:150, 25:173] = 255
    region = {
        "model": "image_region_v1",
        "image_size": [320, 240],
        "shape": "rectangle",
        "rectangle": [30, 27, 102, 150],
        "coordinate_context": spatial,
    }
    selected = np.zeros(mask.shape, bool)
    selected[27:150, 30:132] = True
    block = registry.create(TYPE)
    kwargs = {"image": ValuePacket(source, payload)}
    full = block.execute(kwargs)
    result = block.execute({**kwargs, "mask": ValuePacket(mask, payload), "region": region})
    assert full and result and result.passed, block.error
    for key in ("labels", "boundaries"):
        np.testing.assert_array_equal(result.outputs[key], np.where(selected, full.outputs[key], 0))
        assert result.payloads[key]["spatial"] == spatial
        assert result.payloads[key]["ticket"] == ticket
    report = result.outputs["report"]
    assert report["image_count"] == full.outputs["count"] == 151
    assert report["selected_count"] == result.outputs["count"] < 151
    assert report["selected_pixels"] == selected.sum() and report["unassigned_pixels"] == 0


def test_multiple_slices_keep_boundary_recall_and_host_thread_setting(registry):
    initial_threads = cv2.getNumThreads()
    block = registry.create(TYPE, parameters={"slices": 4})
    result = block.execute({"image": panel()})
    assert result and result.passed, block.error
    assert cv2.getNumThreads() == initial_threads
    recall = registry.create("inspect.compare_edge_maps", parameters={"tolerance_pixels": 2})
    truth = cv2.imread(str(EXAMPLE / "assets/boundary-truth.png"), cv2.IMREAD_GRAYSCALE)
    compared = recall.execute({"image": result.outputs["boundaries"], "reference": truth})
    assert compared and compared.outputs["recall"] >= 0.98
    assert result.outputs["count"] >= 140


def test_unassigned_and_empty_outputs_have_explicit_behavior(registry, monkeypatch):
    mono = np.zeros((24, 28), np.uint8)
    block = registry.create(TYPE, parameters={"target_count": 1})
    result = block.execute({"image": mono})
    assert result and not result.passed
    assert result.outputs["count"] == 0
    assert result.outputs["report"]["unassigned_pixels"] == mono.size
    assert not result.outputs["labels"].any()
    assert result.fail_reasons[0]["code"] == "scansegment_no_assigned_superpixels"

    def unexpected(*args):
        pytest.fail("Empty selection reached the worker")

    monkeypatch.setattr(scan_superpixels, "native_scan", unexpected)
    empty = block.execute({"image": mono, "mask": mono})
    assert empty and empty.passed
    assert empty.outputs["report"]["selected_pixels"] == 0
    assert empty.outputs["report"]["native_ms"] is None


def test_failed_worker_exits_without_emitting_stale_results(registry, monkeypatch, tmp_path):
    worker = tmp_path / "failed_scan.py"
    worker.write_text("raise SystemExit(17)\n", encoding="utf-8")
    block = registry.create(TYPE)
    with monkeypatch.context() as scoped:
        scoped.setattr(scan_superpixels, "WORKER", worker)
        assert block.execute({"image": panel()}) is None
        assert "worker failed (exit 17)" in block.error
        assert block.last_result is None
    assert block.execute({"image": panel()}).passed


@pytest.mark.parametrize(
    ("settings", "shape", "message"),
    (
        ({"slices": 0}, (5, 6), "Slices must"),
        ({"target_count": 40}, (5, 6), "Target count exceeds"),
        ({"target_count": 7, "slices": 16}, (5, 6), "Reduce slices"),
        ({"timeout_seconds": 0}, (24, 32), "Timeout seconds"),
    ),
)
def test_invalid_settings_are_reported(registry, settings, shape, message):
    block = registry.create(TYPE, parameters=settings)
    assert block.execute({"image": np.zeros(shape, np.uint8)}) is None
    assert message in block.error


@pytest.mark.parametrize("profile", ("debug", "lean"))
def test_saved_graph_evaluates_boundary_recall_and_rebuilds_a_label_mask(registry, profile):
    graph = Graph.load(EXAMPLE / "segment_panel.json", registry)
    try:
        graph.set_run_profile(profile)
        graph.set_branch_workers(3)
        graph.run()
        scan = graph.blocks["scan"]
        assert block_entry(scan).path[:2] == ("OpenCV", "Extended Image Processing (ximgproc)")
        out = {key: b.last_result.outputs for key, b in graph.blocks.items() if key != "note"}
        assert out["scan"]["count"] == out["measure"]["count"] == 151
        assert out["agreement"]["recall"] == 1.0
        assert 0 < out["scan"]["report"]["native_ms"]
        ids = [row["id"] for row in out["select"]["collection"]["items"]]
        expected = np.isin(out["scan"]["labels"], ids)
        np.testing.assert_array_equal(out["mask"]["mask"] > 0, expected)
        assert out["mask"]["pixel_count"] == int(expected.sum())
        assert 10_000 < out["mask"]["pixel_count"] < 25_000
        assert (
            graph.blocks["mask"].last_result.payloads["mask"]["spatial"]
            == (scan.last_result.payloads["labels"]["spatial"])
        )
    finally:
        graph.close()
