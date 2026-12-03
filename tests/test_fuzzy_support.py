"""Verify native support masks, bounded partial output, and resumable repairs."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.fuzzy_restoration import FuzzyInpaint, _padding_and_work
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock

EXAMPLE = Path(__file__).parents[1] / "examples/opencv tools/fuzzy_support"


@pytest.fixture
def hole():
    image = cv2.imread(str(EXAMPLE / "assets/damaged.png"), cv2.IMREAD_GRAYSCALE)
    return image, image == 0


@pytest.mark.local_examples
def test_one_step_emits_only_supported_pixels_with_native_mask_and_ticket(hole):
    image, missing = hole
    known = (~missing).astype(np.uint8)
    kernel = cv2.ft.createKernel(cv2.ft.LINEAR, 2, 1)
    undefined, native, coverage = cv2.ft.FT02D_iteration(image, kernel, known, False)
    repaired = missing & (coverage != 0)
    assert undefined == 6 and repaired.sum() == 14
    spatial = frame([96, 72], "ramp")
    ticket = TicketClock("test").issue("camera", "fixed", "damaged.png")
    partial = FuzzyInpaint(
        parameters={"algorithm": "one_step", "incomplete_policy": "emit_partial"}
    )
    result = partial.execute(
        {
            "image": ValuePacket(image, {"spatial": spatial, "ticket": ticket}),
            "mask": ValuePacket(missing.astype(np.uint8), {"spatial": spatial}),
        }
    )
    assert result and not result.passed and not partial.error
    assert result.outputs["complete"] is False
    assert result.fail_reasons[0]["code"] == "fuzzy_support_incomplete"
    np.testing.assert_array_equal(result.outputs["repair_mask"] != 0, repaired)
    np.testing.assert_array_equal(result.outputs["repair_pass"], repaired.astype(np.uint8))
    np.testing.assert_array_equal(result.outputs["support_mask"] != 0, ~missing | repaired)
    np.testing.assert_array_equal(result.outputs["unsupported_mask"] != 0, missing & ~repaired)
    np.testing.assert_array_equal(result.outputs["image"][repaired], np.rint(native[repaired]))
    np.testing.assert_array_equal(result.outputs["image"][~repaired], image[~repaired])
    assert result.outputs["report"]["repaired_pixels"] == 14
    assert result.outputs["report"]["unsupported_pixels"] == 35
    assert result.outputs["report"]["stop_reason"] == "one_step"
    assert result.outputs["report"]["pass_history"][0]["undefined_components"] == undefined
    payload = result.payloads["unsupported_mask"]
    assert payload["spatial"] == spatial and payload["ticket"] == ticket
    assert not payload["outcome"]["passed"]


@pytest.mark.local_examples
@pytest.mark.parametrize(
    ("algorithm", "reason"), [("iterative", "maximum_radius"), ("multi_step", "work_budget")]
)
def test_adaptive_repair_reports_bounded_support(hole, monkeypatch, algorithm, reason):
    image, missing = hole
    maximum = 3
    if reason == "work_budget":
        _, _, work = _padding_and_work(image, 2, 2)
        monkeypatch.setattr("opencv_dataflow.fuzzy_restoration._TAP_BUDGET", work)
    partial = FuzzyInpaint(
        parameters={
            "algorithm": algorithm,
            "maximum_radius": maximum,
            "incomplete_policy": "emit_partial",
        }
    )
    result = partial.execute({"image": image, "mask": missing.astype(np.uint8)})
    assert result and not result.passed, partial.error
    report = result.outputs["report"]
    assert report["stop_reason"] == reason
    if algorithm == "iterative":
        assert [item["retained_repairs"] for item in report["pass_history"]] == [14, 24]
        assert report["repaired_pixels"] == 24 and report["used_radius"] == 3
        steps = result.outputs["repair_pass"]
        assert (steps == 1).sum() == 14 and (steps == 2).sum() == 10
    else:
        assert report["passes"] == 1
        assert report["repaired_pixels"] == 14 and report["used_radius"] == 2


def test_region_limits_writes_without_treating_untargeted_damage_as_known():
    y, x = np.indices((24, 27))
    clean = (0.2 + x / 60 + y / 80).astype(np.float32)
    missing = np.zeros(clean.shape, np.uint8)
    missing[8:12, 7:14] = 255
    region = {
        "model": "image_region_v1",
        "image_size": [27, 24],
        "shape": "rectangle",
        "rectangle": [7, 8, 3, 4],
    }
    targeted = np.zeros(clean.shape, bool)
    targeted[8:12, 7:10] = True
    outputs = []
    for placeholder in (1e30, -1e31):
        image = clean.copy()
        image[missing != 0] = placeholder
        tool = FuzzyInpaint(parameters={"algorithm": "one_step", "radius": 8})
        result = tool.execute({"image": image, "mask": missing, "region": region})
        assert result and result.passed, tool.error
        assert result.outputs["complete"] is True
        assert result.outputs["report"]["unsupported_pixels"] == 16
        np.testing.assert_array_equal(result.outputs["repair_mask"] != 0, targeted)
        np.testing.assert_array_equal(
            result.outputs["unsupported_mask"] != 0, (missing != 0) & ~targeted
        )
        np.testing.assert_array_equal(result.outputs["image"][~targeted], image[~targeted])
        outputs.append(result.outputs["image"][targeted])
    np.testing.assert_array_equal(*outputs)
    assert np.max(np.abs(outputs[0] - clean[targeted])) < 0.12


def test_all_missing_partial_does_not_invoke_native_solver(monkeypatch):
    monkeypatch.setattr(
        cv2.ft, "FT02D_iteration", lambda *_: pytest.fail("No known pixels reached the solver")
    )
    image = np.full((18, 27), 700, np.uint16)
    tool = FuzzyInpaint(parameters={"incomplete_policy": "emit_partial"})
    result = tool.execute({"image": image, "mask": np.ones(image.shape, np.uint8)})
    assert result and not result.passed and not tool.error
    assert result.outputs["report"]["stop_reason"] == "no_known_pixels"
    assert result.outputs["report"]["passes"] == 0
    assert not result.outputs["support_mask"].any()
    assert (result.outputs["unsupported_mask"] == 255).all()
    np.testing.assert_array_equal(result.outputs["image"], image)


@pytest.mark.local_examples
def test_saved_partial_output_can_resume_from_remaining_mask(hole, tmp_path):
    image, missing = hole
    program = Graph.load(EXAMPLE / "fuzzy_support.json", builtin_registry())
    try:
        program.save(tmp_path / "reopened.json")
    finally:
        program.close()
    reopened = Graph.load(tmp_path / "reopened.json", builtin_registry())
    reopened.set_run_profile("lean")
    try:
        reopened.run()
        partial, resumed, full = [
            reopened.blocks[name].last_result for name in ("partial", "resume", "full")
        ]
        assert partial and not partial.passed
        assert resumed and resumed.passed and resumed.outputs["complete"]
        assert full and full.passed and full.outputs["complete"]
        assert resumed.outputs["report"]["requested_pixels"] == 35
        assert resumed.outputs["report"]["repaired_pixels"] == 35
        assert full.outputs["report"]["repaired_pixels"] == 49
        assert not resumed.outputs["unsupported_mask"].any()
        np.testing.assert_array_equal(resumed.outputs["image"], full.outputs["image"])
        np.testing.assert_array_equal(full.outputs["image"][~missing], image[~missing])
        assert np.bincount(full.outputs["repair_pass"][missing]).tolist() == [0, 14, 10, 25]
    finally:
        reopened.close()
