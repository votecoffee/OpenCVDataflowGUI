"""Qualify checksum-bound verification on independent chart captures."""

import copy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.calibration_revisions import REVISION
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE, ValuePacket
from opencv_dataflow.tickets import TicketClock

EXAMPLE = Path(__file__).parents[1] / "examples/opencv tools/verify_color_profile"
PROFILE = {"profile_id": "simulated-camera", "revision": "r1"}


@pytest.mark.local_examples
@pytest.mark.parametrize(("case", "passed"), [("stable", True), ("drift", False)])
def test_independent_capture_reports_patch_exclusions_and_profile_revision(case, passed):
    registry = builtin_registry()
    graph = Graph.load(EXAMPLE / f"verify_{case}.json", registry)
    try:
        graph.run()
        block = graph.blocks["verify"]
        result = block.last_result
        assert result and result.passed is passed, block.error
        report = result.outputs["report"]
        profile = graph.blocks["profile"].last_result.outputs["profile"]
        assert report["profile"] == profile[REVISION]
        assert report["capture_sha256"] != report["fit_capture_sha256"]
        assert report["distinct_recorded_capture"] is True
        assert report["reference"]["sha256"] == profile["reference"]["sha256"]
        assert report["used_patches"] == 20 and report["excluded_patches"] == 4
        rows = {row["patch_id"]: row for row in report["patches"]}
        assert rows["3"]["exclusion"] == "manually_excluded"
        assert rows["19"]["exclusion"] == "input_clipped"
        assert rows["19"]["input_clip_fraction"] > 0.05
        assert "after_delta_e00" not in rows["19"]
        assert report["thresholds"]["maximum_mean_delta_e00"] == 1.0
        assert result.payloads["report"]["ticket"]["value"] == f"{case}.png"
        assert len(result.drawings["Patch verification"].objects) == 24
        image = graph.blocks["capture"].last_result.outputs["image"]
        applied = registry.create("calibration.apply_ccm").execute(
            {"image": image, "model": profile}
        )
        np.testing.assert_array_equal(result.outputs["image"], applied.outputs["image"])
        if passed:
            assert report["mean_before_delta_e00"] == pytest.approx(7.69, abs=0.04)
            assert report["mean_after_delta_e00"] < 0.2
            assert report["max_after_delta_e00"] < 0.7
        else:
            assert report["mean_after_delta_e00"] > 8
            assert {item["code"] for item in result.fail_reasons} == {
                "mean_color_error_above_limit",
                "patch_color_error_above_limit",
            }
    finally:
        graph.close()


@pytest.mark.local_examples
def test_saved_color_revision_round_trip_and_tampering(tmp_path):
    registry = builtin_registry()
    loader = registry.create(
        "input.calibration",
        parameters={
            "path": str(EXAMPLE / "assets/profiles"),
            **PROFILE,
        },
    )
    original = loader.execute({}).outputs["profile"]
    dest = tmp_path / "profiles"
    saver = registry.create("output.calibration", parameters={"path": str(dest), **PROFILE})
    assert saver.execute({"profile": original}).passed
    loader.parameters["path"] = str(dest)
    reloaded = loader.execute({}).outputs["profile"]
    assert reloaded == original
    assert saver.execute({"profile": original}) is None
    path = dest / PROFILE["profile_id"] / "r1.json"
    raw = json.loads(path.read_bytes())
    raw["profile"]["opencv"]["ccm"]["data"][0] += 0.05
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert loader.execute({}) is None
    assert "checksum mismatch" in loader.error
    reloaded["opencv"]["ccm"]["data"][0] += 0.05
    apply = registry.create("calibration.apply_ccm")
    assert apply.execute({"image": np.ones((8, 8, 3), np.uint8), "model": reloaded}) is None
    assert "profile changed" in apply.error


@pytest.mark.local_examples
def test_verification_rejects_training_capture_and_mismatched_charts():
    registry = builtin_registry()
    graph = Graph.load(EXAMPLE / "verify_stable.json", registry)
    try:
        graph.run()
        image = graph.blocks["capture"].last_result.outputs["image"]
        chart = graph.blocks["chart"].last_result.outputs["charts"]
        profile = graph.blocks["profile"].last_result.outputs["profile"]
        ref = graph.blocks["reference"].last_result.outputs["reference"]
        verify = registry.create("calibration.verify_ccm")
        inputs = {"image": image, "charts": chart, "profile": profile, "reference": ref}
        assert (
            verify.execute(
                {**inputs, "profile": {k: v for k, v in profile.items() if k != REVISION}}
            )
            is None
        )
        assert "name and revision" in verify.error
        capture = TicketClock("test").issue("camera", "fixed", "another")
        assert verify.execute({**inputs, "charts": ValuePacket(chart, {"ticket": capture})}) is None
        assert "another capture ticket" in verify.error
        other = cv2.imread(str(EXAMPLE / "assets/drift.png"))
        assert verify.execute({**inputs, "image": other}) is None
        assert "different capture" in verify.error
        train_path = EXAMPLE.parent / "measured_color_reference/assets/camera_chart.png"
        training = cv2.imread(str(train_path))
        detector = registry.create("calibration.detect_color_chart")
        training_charts = detector.execute({"image": training}).outputs["charts"]
        assert verify.execute({**inputs, "image": training, "charts": training_charts}) is None
        assert "same image used to fit" in verify.error

        damaged = copy.deepcopy(ref)
        damaged["patch_ids"][0] = "wrong"
        assert verify.execute({**inputs, "reference": damaged}) is None
        assert "IDs must exactly match" in verify.error
        verify.parameters["exclude_patch_ids"] = list(ref["patch_ids"])
        empty = verify.execute(inputs)
        assert empty and not empty.passed, verify.error
        assert empty.outputs["mean_delta_e00"] is NO_VALUE
        assert empty.outputs["report"]["used_patches"] == 0
        assert empty.fail_reasons[0]["code"] == "too_few_color_verification_patches"
    finally:
        graph.close()
