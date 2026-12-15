"""Teach a signed conveyor vector, qualify it, and use it through the graph."""

from pathlib import Path
from shutil import copytree

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.conveyor_calibration import CalibrateConveyorMotion
from opencv_dataflow.conveyor_tracking import TrackConveyorParts
from opencv_dataflow.payloads import NO_VALUE, ValuePacket, frame
from opencv_dataflow.poses import local_offset, make_pose

CASE = (
    Path(__file__).resolve().parents[1] / "examples/applications/conveyor_tracking/recorded_encoder"
)
SIZE = [140, 90]
ORIGIN = 2**60


def teaching(slip=False):
    rows = []
    for name, (x, y) in (("first", (95, 45)), ("second", (120, 77))):
        for i, count in enumerate((0, 10, 20, 30, 40)):
            error = 2.5 if slip and name == "second" and i == 3 else 0
            rows.append(
                dict(
                    id=f"{name}_{i}",
                    pass_id=name,
                    encoder_count=ORIGIN + count,
                    role="held_out" if i % 2 else "train",
                    center=[x - 0.5 * count, y + 0.25 * count + error],
                )
            )
    return dict(
        schema="conveyor_motion_observations_v1",
        run_id="test_belt",
        image_size=SIZE,
        spatial=frame(SIZE, "belt"),
        observations=rows,
    )


def test_two_passes_share_a_signed_vector_with_exact_large_encoder_origins():
    fit = CalibrateConveyorMotion()
    result = fit.execute({"observations": teaching()})
    assert result and result.passed, fit.error
    assert result.outputs["motion"]["pixels_per_count"] == [-0.5, 0.25]
    assert result.outputs["motion"]["spatial"] == frame(SIZE, "belt")
    report = result.outputs["report"]
    assert report["train"]["count"] == 6
    assert report["held_out"]["count"] == 4
    assert report["held_out"]["maximum_error_pixels"] == 0
    assert "Conveyor teaching residuals" in result.graphics


def test_held_out_slip_rejects_the_vector_without_changing_the_fit():
    fit = CalibrateConveyorMotion()
    result = fit.execute({"observations": teaching(slip=True)})
    assert result and not result.passed
    assert result.outputs["motion"] is NO_VALUE
    report = result.outputs["report"]
    assert report["pixels_per_count"] == [-0.5, 0.25]
    assert report["train"]["maximum_error_pixels"] == 0
    assert report["held_out"]["maximum_error_pixels"] == pytest.approx(2.5)
    assert report["failed_gates"] == ["conveyor_calibration_held_out_residual"]


def test_short_travel_and_out_of_interval_checks_are_rejected():
    data = teaching()
    for row in data["observations"]:
        row["encoder_count"] = ORIGIN
    fit = CalibrateConveyorMotion()
    result = fit.execute({"observations": data})
    assert result and not result.passed
    assert result.outputs["report"]["failed_gates"] == ["conveyor_calibration_no_encoder_span"]

    data = teaching()
    data["observations"][1]["encoder_count"] = ORIGIN - 1
    assert fit.execute({"observations": data}) is None
    assert "inside its teaching interval" in fit.error


def test_tracker_uses_the_approved_vector_and_resets_on_new_calibration():
    fit = CalibrateConveyorMotion().execute({"observations": teaching()})
    motion = fit.outputs["motion"]
    tracker = TrackConveyorParts(
        parameters={"motion": "encoder", "pixels_per_count": [4, 4], "draw_overlay": False}
    )
    image = np.zeros((90, 140), np.uint8)

    def run(count, center=None, calibration=motion, root="belt"):
        payload = {"spatial": frame(SIZE, root)}
        values = {
            "image": ValuePacket(image, payload),
            "motion_calibration": calibration,
            "encoder": count,
            "detections": (
                [] if center is None else [make_pose(local_offset(*center, 0), SIZE, payload)]
            ),
        }
        return tracker.execute(values)

    first = run(ORIGIN, (50, 50))
    track_id = first.outputs["tracks"]["items"][0]["track_id"]
    projected = run(ORIGIN + 8)
    assert projected.outputs["status"]["displacement"] == [-4, 2]
    assert projected.outputs["tracks"]["items"][0]["pose"]["origin"] == [46, 52]
    assert projected.outputs["tracks"]["encoder_reference"]["calibration_run_id"] == "test_belt"

    updated = run(ORIGIN + 8, (46, 52), calibration={**motion, "run_id": "fresh_teach"})
    assert updated.outputs["tracks"]["items"][0]["track_id"] != track_id
    wrong_grid = run(ORIGIN + 8, root="different_belt")
    assert wrong_grid.outputs["tracks"] is NO_VALUE
    assert wrong_grid.outputs["status"]["reason"] == "conveyor_calibration_frame_mismatch"


def test_saved_application_applies_the_fit_and_holds_when_slip_is_detected(tmp_path):
    case = tmp_path / "relocated"
    copytree(CASE, case)
    saved = tmp_path / "saved.json"
    with ProjectSession.open(case / "conveyor_taught_motion_replay.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        graph = session.graph
        assert validate_graph(graph)["valid"]
        sequence = []
        for _ in range(15):
            graph.run()
            sequence.extend(graph.blocks["crossing"].current_emissions.get("crossings", ()))
        assert graph.sources_exhausted()
        assert len(sequence) == 1
        assert sequence[0].value["items"][0]["crossing_encoder_count"] == 326
        anchor = graph.blocks["track"].last_result.outputs["tracks"]["encoder_reference"]
        assert anchor["pixels_per_count"] == [1, 0]
        assert anchor["calibration_run_id"] == "belt_teaching_two_lanes"

    with ProjectSession.open(saved) as session:
        blocks = session.graph.blocks
        blocks["teach"].parameters["path"] = str(case / "assets/teach_conveyor_slip.json")
        session.graph.run()
        assert blocks["teach"].state == "fail"
        assert not blocks["track"].current_emissions
        assert not blocks["project"].current_emissions.get("projection")
        assert not blocks["crossing"].current_emissions.get("crossings")
