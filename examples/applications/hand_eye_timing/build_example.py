"""Generate a synthetic timing calibration wired into moving RGB-D replay."""

import json
from pathlib import Path
from shutil import copy2

import numpy as np
from scipy.spatial.transform import Rotation

from opencv_dataflow.assistant_api import ProjectSession, make_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.geometry3d_common import pose_matrix, pose_record

HERE = Path(__file__).resolve().parent
MOVING = HERE.parent / "moving_robot_frame"
EPOCH = 1_760_000_000_000_000_017
OFFSET_NS = 5_000_000
CLOCK = "synthetic_acquisition"
RUN = "synthetic_wrist_calibration"


def flange(t):
    angles = [
        0.40 * np.sin(1.18 * t) + 0.16 * np.cos(2.9 * t),
        0.36 * np.cos(1.47 * t) + 0.10 * np.sin(3.8 * t),
        0.53 * np.sin(0.72 * t + 0.3),
    ]
    xyz = [0.48 + 0.12 * np.cos(1.55 * t), 0.09 * np.sin(2.9 * t), 0.36 + 0.08 * np.sin(2.1 * t)]
    return pose_matrix(Rotation.from_euler("xyz", angles).as_matrix(), xyz)


def calibration_recording():
    mount = pose_matrix(
        Rotation.from_euler("xyz", [0.13, -0.20, 0.09]).as_matrix(), [0.04, -0.02, 0.07]
    )
    station = pose_matrix(
        Rotation.from_euler("xyz", [0.25, 0.05, -0.10]).as_matrix(), [0.31, 0.03, 0.65]
    )
    robot = [
        {
            "stamp_ns": EPOCH + ns,
            "run_id": RUN,
            "pose": pose_record(flange(ns / 1e9), "tool0", "base_link", "m"),
        }
        for ns in range(0, 3_000_000_001, 10_000_000)
    ]
    views = []
    for index, ns in enumerate(range(275_000_000, 2_755_000_000, 95_000_000)):
        # For a wrist camera, derive camera_from_target from the analytic mounts.
        camera_from_target = np.linalg.inv(flange(ns / 1e9) @ mount) @ station
        views.append(
            {
                "id": f"view_{index:02d}",
                "run_id": RUN,
                "stamp_ns": EPOCH + ns - OFFSET_NS,
                "role": "held_out" if index % 5 == 4 else "train",
                "pose": pose_record(
                    camera_from_target, "charuco_board", "camera_optical_frame", "m"
                ),
            }
        )
    return {
        "schema": "hand_eye_motion_v1",
        "run_id": RUN,
        "clock_domain": CLOCK,
        "robot_track": robot,
        "observations": views,
    }


def write_assets():
    destination = HERE / "assets"
    destination.mkdir(exist_ok=True)
    for name in (
        "recording.json",
        "color_1.png",
        "color_2.png",
        "color_3.png",
        "depth_1.png",
        "depth_2.png",
        "depth_3.png",
    ):
        copy2(MOVING / "assets" / name, destination / name)
    data = calibration_recording()
    # One row per sample makes the generated timeline easy to diff.
    header = {key: data[key] for key in ("schema", "run_id", "clock_domain")}
    text = json.dumps(header, indent=2)[:-1].rstrip()
    for key in ("robot_track", "observations"):
        rows = ",\n".join(f"    {json.dumps(row)}" for row in data[key])
        text += f',\n  "{key}": [\n{rows}\n  ]'
    (destination / "calibration_motion.json").write_text(text + "\n}\n", encoding="utf-8")


def timing_block(registry, block_id, name, position, **overrides):
    parameters = {
        "arrangement": "robot_mounted_camera",
        "path": "assets/calibration_motion.json",
        "min_offset_ms": -25.0,
        "max_offset_ms": 25.0,
        "grid_samples": 11,
        **overrides,
    }
    block = registry.create(
        "calibration.hand_eye_time_offset", block_id=block_id, parameters=parameters
    )
    block.name, block.position = name, list(position)
    block.exposed_outputs = ["offset_ms", "report", "correction"]
    return block


def calibrated_replay():
    with ProjectSession.open(MOVING / "moving_robot_frame.json") as session:
        graph = session.graph
        graph.bind_project_dir(HERE)
        sync = graph.blocks["sync"]
        sync.parameters["offset_ms"] = 0.0
        sync.exposed_inputs = ["capture", "correction"]
        solve = timing_block(
            session.registry, "timing_fit", "Estimate timing on independent motion", (0, 250)
        )
        graph.add(solve)
        graph.connect(solve.id, "correction", sync.id, "correction")
        note = graph.blocks["note"]
        note.position = [0, 500]
        note.description = (
            "Fit timing on the synthetic wrist sequence before measuring a separate RGB-D replay. "
            "Only the approved timing correction is carried to measurement."
        )
        graph.save(HERE / "calibrated_timing_replay.json")


def search_review():
    registry, graph = make_registry(), Graph()
    graph.bind_project_dir(HERE)
    for block in (
        timing_block(registry, "accepted", "Fit with a bracketed offset", (0, 0)),
        timing_block(
            registry, "boundary", "Search ends before the true offset", (330, 0), max_offset_ms=0.0
        ),
        timing_block(
            registry,
            "ambiguous",
            "Require a 1 mm cost rise",
            (660, 0),
            min_profile_separation_mm=1.0,
        ),
    ):
        graph.add(block)
    note = registry.create("layout.comment", block_id="notes")
    note.name = "Compare the same motion with three search settings"
    note.description = (
        "Run once in Debug and open Timing search. The latter two retain their sampled curve "
        "and reason while withholding the correction."
    )
    note.position = [0, 275]
    graph.add(note)
    graph.save(HERE / "timing_search_review.json")


if __name__ == "__main__":
    write_assets()
    calibrated_replay()
    search_review()
