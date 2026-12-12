"""Qualify native confidence, pinned fixtures, and source-grid OCR region inputs."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow import text_hmm
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.parameter_validation import ValidationError
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.tickets import TicketClock
from opencv_dataflow.toolbox import block_entry

ROOT = Path(__file__).resolve().parents[1] / "examples/opencv tools/native_hmm_ocr"
TRUTH = json.loads((ROOT / "truth.json").read_text(encoding="utf-8"))
TYPE = "cv.recognize_text_hmm"
CASES = (
    ("ambiguous_port", "PORT", "accepted", 0.000154678),
    ("bright_lot", "LOT5", "accepted", 0.0000798074),
    ("outside_lexicon", "zEBRA", "outside_lexicon", 3.49294e-11),
    ("unconstrained_port", "poRT", "accepted", 1.12793e-8),
)


@pytest.fixture(scope="module")
def registry():
    return builtin_registry()


@pytest.mark.parametrize("profile", ("debug", "lean"))
def test_saved_lexicon_and_uniform_runs_keep_scores_and_bounds(registry, profile):
    for name, raw, status, score in CASES:
        graph = Graph.load(ROOT / f"{name}.json", registry)
        try:
            graph.set_run_profile(profile)
            graph.run()
            block = graph.blocks["recognize"]
            result = block.last_result
            assert result, block.error
            expected_pass = status == "accepted"
            assert result.passed is expected_pass
            assert graph.blocks["judgment"].last_result.final_judgment is expected_pass
            (read,) = result.outputs["reads"]
            assert (read["text"], read["status"], read["accepted"]) == (raw, status, expected_pass)
            assert read["confidence"] == pytest.approx(score, rel=2e-5, abs=0)
            assert result.outputs["text"] == (raw if expected_pass else "")
            truth = TRUTH["ambiguous_port" if name == "unconstrained_port" else name]
            assert read["bounds"] == truth["foreground_bounds"] and read["crop"] == truth["crop"]
            report = result.outputs["report"]
            assert report["classifier_sha256"] == block.parameters["classifier_sha256"]
            assert report["transition_sha256"] == block.parameters["transition_sha256"]
            assert report["method"] == "opencv_hmm_viterbi_knn"
            assert report["confidence_kind"] == "native_viterbi_path_score"
            assert result.payloads["reads"]["ticket"] == result.payloads["image"]["ticket"]
            assert bool(result.drawings) == (profile == "debug")
            assert block_entry(block).path[:2] == ("OpenCV", "Scene Text Detection (text)")
        finally:
            graph.close()


def test_wired_crops_keep_region_ids_and_payloads_with_a_numeric_gate(registry):
    graph = Graph.load(ROOT / "ambiguous_port.json", registry)
    try:
        block = graph.blocks["recognize"]
        block.parameters["minimum_confidence"] = 0.001
        plate = cv2.imread(str(ROOT / "assets/word_plate.png"), cv2.IMREAD_GRAYSCALE)
        source = plate.astype(np.uint16) * 257
        source.flags.writeable = False
        spatial = frame([plate.shape[1], plate.shape[0]], "labels")
        ticket = TicketClock("hmm").issue("camera")
        payload = {"spatial": spatial, "ticket": ticket}
        regions = []
        for key in ("ambiguous_port", "outside_lexicon"):
            x, y, w, h = TRUTH[key]["crop"]
            regions.append(
                {
                    "id": key,
                    "corners": [[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]],
                }
            )
        region_data = {
            "model": "ocr_regions_v1",
            "items": regions,
            "image_size": [plate.shape[1], plate.shape[0]],
            "context": payload,
        }
        inputs = {
            "image": ValuePacket(source, payload),
            "regions": ValuePacket(region_data, payload),
        }
        result = block.execute(inputs)
        assert result and not result.passed, block.error
        assert result.outputs["count"] == 0
        first, second = result.outputs["reads"]
        assert (first["region_id"], first["status"]) == ("ambiguous_port", "below_confidence")
        assert first["text"] == "PORT" and first["confidence"] > 0
        assert (second["region_id"], second["status"]) == ("outside_lexicon", "outside_lexicon")
        assert result.payloads["reads"]["spatial"] == spatial
        assert result.payloads["reads"]["ticket"] == ticket
        np.testing.assert_array_equal(result.outputs["image"], source)
    finally:
        graph.close()


def test_bad_pins_and_empty_selections_do_not_spawn_native_worker(registry, monkeypatch):
    def unexpected(*args):
        pytest.fail("Rejected configuration or empty selection reached the worker")

    monkeypatch.setattr(text_hmm, "recognize_word_masks", unexpected)
    graph = Graph.load(ROOT / "ambiguous_port.json", registry)
    try:
        block = graph.blocks["recognize"]
        image = np.zeros((30, 40), np.uint8)
        pin = block.parameters["classifier_sha256"]
        block.parameters["classifier_sha256"] = "0" * 64
        assert block.execute({"image": image}) is None
        assert "classifier SHA-256 differs" in block.error
        block.parameters["classifier_sha256"] = pin
        lexicon = block.parameters["lexicon"]
        block.parameters["lexicon"] = ["PORT", "OTHER"]
        assert block.execute({"image": image}) is None
        assert "transitions differ from the pinned SHA-256" in block.error
        block.parameters["lexicon"] = lexicon
        blank = block.execute({"image": image, "mask": image})
        assert blank and not blank.passed and blank.outputs["reads"] == []
    finally:
        graph.close()


def test_confidence_records_are_checked_against_native_return_strings():
    marker = 'DATAFLOW_HMM_READ={"index": 0, "text": "PORT"}'
    good = "DATAFLOW_CHILD_PID=123\nconfidence: 0.0015 text:PORT\n" + marker
    assert text_hmm.parse_worker_reads(good, 1) == [("PORT", [("PORT", 0.0015)])]
    with pytest.raises(ValidationError, match="confidence records differ"):
        text_hmm.parse_worker_reads(good.replace("text:PORT", "text:POPT"), 1)
    with pytest.raises(ValidationError, match="return all crop results"):
        text_hmm.parse_worker_reads(good, 2)


def test_classifier_asset_survives_save_as_and_reopen(registry, tmp_path):
    original = ROOT / "ambiguous_port.json"
    graph = Graph.load(original, registry)
    destination = tmp_path / "copied_project.json"
    try:
        classifier = Path(graph.blocks["recognize"].parameters["classifier_path"])
        graph.save(destination)
        assert (tmp_path / classifier).read_bytes() == (ROOT / classifier).read_bytes()
    finally:
        graph.close()
    reopened = Graph.load(destination, registry)
    try:
        reopened.run()
        read = reopened.blocks["recognize"]
        assert read.state == "pass", read.error
        assert read.last_result.outputs["text"] == "PORT"
        report = read.last_result.outputs["report"]
        assert report["classifier_sha256"] == read.parameters["classifier_sha256"]
    finally:
        reopened.close()
