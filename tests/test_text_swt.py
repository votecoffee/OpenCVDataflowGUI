"""Native SWT coverage, original-grid OCR crops, and isolated failure behavior."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow import text_swt
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray, image_format
from opencv_dataflow.ocr import text_rectangle
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock
from opencv_dataflow.toolbox import block_entry

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/opencv tools/stroke_width_text"
TRUTH = json.loads((EXAMPLE / "truth.json").read_text(encoding="utf-8"))
TYPE = "cv.text_swt"


@pytest.fixture(scope="module")
def registry():
    return builtin_registry()


@pytest.fixture
def plate():
    return cv2.imread(str(EXAMPLE / "plate.png"), cv2.IMREAD_GRAYSCALE)


def region_record(rectangle, shape):
    return {
        "model": "image_region_v1",
        "shape": "rectangle",
        "image_size": [shape[1], shape[0]],
        "rectangle": rectangle,
    }


@pytest.mark.parametrize("profile", ("debug", "lean"))
def test_saved_graphs_recover_both_polarities_and_reject_isolated_strokes(registry, profile):
    for name, groups, components in (
        ("dark_text", 2, 7),
        ("bright_text", 1, 4),
        ("non_text", 0, 0),
    ):
        graph = Graph.load(EXAMPLE / f"{name}.json", registry)
        try:
            graph.set_run_profile(profile)
            graph.run()
            block = graph.blocks["detect"]
            result = block.last_result
            expected = groups > 0
            assert result and result.passed is expected, block.error
            assert graph.blocks["finish"].last_result.final_judgment is expected
            assert result.outputs["count"] == groups
            assert result.outputs["component_count"] == components
            assert bool(result.drawings) == (expected and profile == "debug")
            assert block_entry(block).path[:2] == ("OpenCV", "Scene Text Detection (text)")
            report = result.outputs["report"]
            assert report["working_rectangle"] == TRUTH[name]["working_rectangle"]
            assert report["regions"]["invalid"] == int(name == "dark_text")
            if expected:
                region = result.outputs["regions"]
                target = TRUTH[name]["glyph_bounds"]
                full_box = next(item for item in region["items"] if item["bounds"] == target)
                np.testing.assert_array_equal(
                    cv2.boundingRect(text_rectangle(full_box["corners"])), target
                )
                assert region["context"]["ticket"] == result.payloads["regions"]["ticket"]
            else:
                assert result.fail_reasons[0]["code"] == "text_swt.count"
        finally:
            graph.close()


def test_native_box_parity_and_full_mask_support_preserve_rgb16(registry, plate):
    x, y, width, height = TRUTH["dark_text"]["working_rectangle"]
    crop = plate[y : y + height, x : x + width]
    char_boxes, _, group_boxes = cv2.text.detectTextSWT(
        cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR), True
    )
    mask = np.zeros_like(plate)
    mask[y : y + height, x : x + width] = 255
    mask[95, 72] = 0  # A hole inside the first glyph box and the full line box.
    rgb16 = ImageArray(np.repeat(plate[..., None], 3, axis=2).astype(np.uint16) * 257, "rgb")
    rgb16.flags.writeable = False
    spatial = frame([plate.shape[1], plate.shape[0]], "text-camera")
    ticket = TicketClock("swt").issue("input")
    payload = {"spatial": spatial, "ticket": ticket}
    block = registry.create(TYPE)
    result = block.execute(
        {
            "image": ValuePacket(rgb16, payload),
            "mask": mask,
            "region": region_record(TRUTH["dark_text"]["working_rectangle"], plate.shape),
        }
    )
    assert result and result.passed, block.error
    for key, raw in (("components", char_boxes), ("regions", group_boxes)):
        expected = []
        for left, top, dx, dy in map(lambda row: map(int, row), raw):
            a, b = left + x, top + y
            w, h = dx + 1, dy + 1
            if w > 1 and h > 1 and mask[b : b + h, a : a + w].all():
                expected.append([a, b, w, h])
        received = result.outputs[key]
        assert [row["bounds"] for row in received["items"]] == sorted(
            expected,
            key=lambda box: (box[1], box[0], box[3], box[2]),
        )
        assert received["context"]["spatial"] == spatial
        assert result.payloads[key]["ticket"] == ticket
        assert result.outputs["report"][key]["outside_selection"] > 0
    np.testing.assert_array_equal(result.outputs["image"], rgb16)
    assert image_format(result.outputs["image"]) == "rgb"
    assert result.outputs["image"].dtype == np.uint16


def test_wrong_polarity_loses_the_full_label_and_truncation_fails(registry, plate):
    source = {
        "image": plate,
        "region": region_record(TRUTH["dark_text"]["working_rectangle"], plate.shape),
    }
    inverted = registry.create(TYPE, parameters={"polarity": "light on dark"})
    result = inverted.execute(source)
    assert result, inverted.error
    assert result.outputs["count"] == 1
    assert all(
        row["bounds"] != TRUTH["dark_text"]["glyph_bounds"]
        for row in result.outputs["regions"]["items"]
    )
    limited = registry.create(TYPE, parameters={"maximum_regions": 1})
    result = limited.execute(source)
    assert result and not result.passed, limited.error
    assert result.outputs["count"] == result.outputs["component_count"] == 1
    assert result.fail_reasons[0]["code"] == "text_swt.truncated"


def test_selection_and_work_limits_avoid_native_execution(registry, monkeypatch):
    def unexpected(*args):
        pytest.fail("Invalid or empty selection reached SWT")

    monkeypatch.setattr(text_swt, "native_regions", unexpected)
    detector = registry.create(TYPE, parameters={"minimum_count": 0})
    image = np.zeros((40, 70), np.uint8)
    empty = detector.execute({"image": image, "mask": image})
    assert empty and empty.passed and empty.outputs["count"] == 0
    assert detector.execute({"image": np.zeros((1024, 1200), np.uint8)}) is None
    assert "1,048,576 pixels" in detector.error


def test_native_child_exit_and_timeout_are_contained(registry, monkeypatch, tmp_path):
    program = tmp_path / "swt_probe.py"
    monkeypatch.setattr(text_swt, "WORKER", program)
    image = np.zeros((40, 70), np.uint8)
    program.write_text("raise SystemExit(37)\n", encoding="utf-8")
    detector = registry.create(TYPE)
    assert detector.execute({"image": image}) is None
    assert "Stroke-width worker failed (exit 37)" in detector.error
    program.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    detector = registry.create(TYPE, parameters={"timeout_seconds": 0.5})
    assert detector.execute({"image": image}) is None
    assert "Stroke-width detection timed out" in detector.error
