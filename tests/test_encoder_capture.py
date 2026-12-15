"""Recorded exposure stamps and bounded interpolation of encoder counts."""

import json
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.encoder_capture import EncoderAtCaptureTime
from opencv_dataflow.payloads import NO_VALUE, ValuePacket
from opencv_dataflow.tickets import TicketClock

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)
EPOCH = 1_760_000_000_000_000_017


def track(*counts, modulus=0):
    return {
        "model": "encoder_track_v1",
        "clock": "encoder",
        "counter_modulus": modulus,
        "samples": [
            {"timestamp_ns": EPOCH + 20_000_000 * i, "count": count}
            for i, count in enumerate(counts)
        ],
    }


@pytest.mark.parametrize(
    ("counts", "modulus", "expected"),
    [((254, 2), 256, 256), ((2, 254), 256, 0), ((2**60, 2**60 + 2), 0, 2**60 + 1)],
)
def test_interpolates_rollover_in_both_directions_and_preserves_large_counts(
    counts, modulus, expected
):
    block = EncoderAtCaptureTime(parameters={"maximum_count_rate": 250, "maximum_gap_ms": 20})
    clock = TicketClock()
    ticket = clock.issue("camera")
    stamp = EPOCH + 10_000_000
    capture = ValuePacket(
        np.zeros((5, 6), np.uint8),
        {"ticket": ticket, "capture_time": {"clock": "encoder", "timestamp_ns": stamp}},
    )
    result = block.execute({"capture": capture, "track": track(*counts, modulus=modulus)})
    assert result and result.passed, block.error
    assert result.outputs["encoder"] == expected
    assert result.outputs["report"]["query_timestamp_ns"] == stamp
    assert result.outputs["report"]["status"] == "interpolated"
    assert result.payloads["encoder"]["ticket"] == ticket
    assert result.payloads["accepted_capture"]["ticket"] == ticket


@pytest.mark.parametrize(
    ("stamp", "reason"),
    [
        (EPOCH - 1, "encoder_outside_track"),
        (EPOCH + 10_000_000, "encoder_bracket_too_wide"),
    ],
)
def test_missing_bracket_withholds_encoder_and_frame(stamp, reason):
    block = EncoderAtCaptureTime(parameters={"maximum_gap_ms": 0})
    result = block.execute(
        {"capture": {"clock": "encoder", "timestamp_ns": stamp}, "track": track(1, 2)}
    )
    assert result and not result.passed
    assert result.outputs["report"]["status"] == reason
    assert result.outputs["encoder"] is NO_VALUE
    assert result.outputs["accepted_capture"] is NO_VALUE
    exact = block.execute(
        {"capture": {"clock": "encoder", "timestamp_ns": EPOCH}, "track": track(1, 2)}
    )
    assert exact and exact.passed and exact.outputs["encoder"] == 1


@pytest.mark.parametrize(
    ("count", "maximum_rate", "message"),
    [(2, 6400, "too sparse"), (20, 200, "faster than")],
)
def test_wrap_requires_enough_samples_and_a_plausible_physical_rate(count, maximum_rate, message):
    block = EncoderAtCaptureTime(parameters={"maximum_count_rate": maximum_rate})
    result = block.execute(
        {
            "capture": {"clock": "encoder", "timestamp_ns": EPOCH + 10_000_000},
            "track": track(254, count, modulus=256),
        }
    )
    assert result is None and message in block.error
    assert not block.current_emissions


def test_single_image_sidecar_can_recover_after_missing_stamp(tmp_path):
    path = tmp_path / "capture_times.json"
    image = CASE / "assets/frame_00.png"
    block = builtin_registry().create(
        "input.file", parameters={"path": str(image), "timestamp_manifest": str(path)}
    )
    manifest = {
        "schema": "image_capture_timestamps_v1",
        "clock": "test_clock",
        "frames": [{"filename": "unrelated.png", "timestamp_ns": EPOCH}],
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert block.execute({}) is None
    assert block.execute({}) is None
    assert "No recorded capture timestamp" in block.error

    manifest["frames"][0]["filename"] = image.name
    path.write_text(json.dumps(manifest), encoding="utf-8")
    result = block.execute({})
    assert result and result.passed, block.error
    context = result.payloads["image"]
    assert context["capture_time"] == {"clock": "test_clock", "timestamp_ns": EPOCH}
    assert context["ticket"]["value"] == image.name
    assert context["spatial"]["image_size"] == [140, 90]


def test_recorded_application_reopens_and_skips_feedback_gap_without_advancing_tracks(tmp_path):
    case = tmp_path / "case"
    copytree(CASE, case)
    saved = tmp_path / "relocated.json"
    with ProjectSession.open(case / "conveyor_encoder_replay.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        blocks = graph.blocks
        assert validate_graph(graph)["valid"]
        identifiers = []
        for i in range(15):
            graph.run()
            encoder = blocks["encoder"]
            tracking = blocks["track"]
            count = encoder.last_result.outputs["encoder"]
            if i == 7:
                assert count is NO_VALUE
                assert encoder.last_result.outputs["report"]["status"] == "encoder_bracket_too_wide"
                assert not blocks["detect"].current_emissions
                assert not tracking.current_emissions
                continue
            assert count == 252 + i * 6
            assert encoder.current_emissions["encoder"][0].payload["ticket"]["value"] == (
                f"frame_{i:02d}.png"
            )
            items = tracking.last_result.outputs["tracks"]["items"]
            if i == 0:
                identifiers = [item["track_id"] for item in items]
                assert len(identifiers) == 2
            assert [item["track_id"] for item in items] == identifiers
            if i == 4:
                assert [item["observed"] for item in items] == [True, False]
            if i == 8:
                assert tracking.last_result.outputs["status"]["displacement"] == [12.0, 0.0]
            if i == 14:
                assert not items[1]["in_frame"] and items[1]["pose"]["origin"][0] > 139
        assert graph.sources_exhausted()
