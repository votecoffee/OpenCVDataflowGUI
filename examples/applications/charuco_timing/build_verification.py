"""Generate held-out motion for a fixed-correction and fixed-pose check."""

import argparse
import json
from pathlib import Path

import numpy as np
from build_example import CLOCK, EPOCH, HERE, OFFSET_NS, rigid

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.geometry3d_common import pose_record

CASES = ("stable", "drift", "stationary")
STAMPS = range(145_000_000, 1_500_000_000, 100_000_000)
RUN_START = EPOCH + 20_000_000_000


def wrist_pose(t):
    return rigid(
        [
            0.28 * np.sin(3.7 * t) + 0.17 * np.sin(6.3 * t),
            0.4 * np.sin(2.3 * t),
            0.25 * np.cos(4.2 * t),
        ],
        [
            0.48 + 0.12 * np.sin(3.2 * t),
            -0.08 + 0.09 * np.sin(4.5 * t),
            0.48 + 0.06 * np.cos(4.3 * t),
        ],
    )


def write_motion(path, condition):
    run = f"independent_{condition}_motion"
    mount = rigid([0.13, -0.20, 0.09], [0.04, -0.02, 0.07])
    station = rigid([0.25, 0.05, -0.10], [0.32, 0.04, 0.15])

    def flange_at(ns):
        return wrist_pose(0.63 if condition == "stationary" else ns / 1e9)

    track = [
        {
            "stamp_ns": RUN_START + ns,
            "run_id": run,
            "pose": pose_record(flange_at(ns), "tool0", "base_link", "m"),
        }
        for ns in range(0, 1_575_000_001, 10_000_000)
    ]
    views = []
    for index, ns in enumerate(STAMPS):
        camera_from_board = np.linalg.inv(flange_at(ns) @ mount) @ station
        delay_ns = OFFSET_NS
        if condition == "drift":
            delay_ns += round(12_000_000 * (ns - STAMPS[0]) / (STAMPS[-1] - STAMPS[0]))
        views.append(
            {
                "id": f"verify_{index:02d}",
                "role": "held_out",
                "stamp_ns": RUN_START + ns - delay_ns,
                "run_id": run,
                "pose": pose_record(
                    camera_from_board, "charuco_board", "camera_optical_frame", "m"
                ),
            }
        )
    header = {"schema": "hand_eye_motion_v1", "run_id": run, "clock_domain": CLOCK}
    text = json.dumps(header, indent=2)[:-1].rstrip()
    for key, rows in (("robot_track", track), ("observations", views)):
        records = ",\n".join(f"    {json.dumps(row)}" for row in rows)
        text += f',\n  "{key}": [\n{records}\n  ]'
    path.write_text(text + "\n}\n", encoding="utf-8")


def build(case):
    result = case / "verify_fixed_timing.json"
    recordings = case / "assets" / "verification"
    if result.exists() or recordings.exists():
        raise FileExistsError("Use a case without existing verification files")
    recordings.mkdir()
    for condition in CASES:
        write_motion(recordings / f"{condition}.json", condition)

    with ProjectSession.open(case / "charuco_timing.json") as session:
        graph = session.graph
        fit = graph.blocks["fit"]
        names = ["correction", "mount_to_gripper", "station_to_base"]
        fit.exposed_outputs.extend(names[1:])
        for i, (condition, name) in enumerate(
            zip(
                CASES,
                ("Independent motion", "Clock delay changes", "Stationary check"),
                strict=True,
            )
        ):
            block = graph.add(
                session.registry.create(
                    "calibration.verify_hand_eye_timing",
                    block_id=condition,
                    parameters={
                        "arrangement": "robot_mounted_camera",
                        "path": f"assets/verification/{condition}.json",
                    },
                )
            )
            block.name, block.position = name, [2020, 70 + i * 245]
            block.exposed_outputs = ["correction", "report"]
            for port in names:
                graph.connect("fit", port, block.id, port)
        graph.blocks[
            "notes"
        ].description += (
            " The three branches check new synthetic motion without fitting a new offset or pose."
        )
        report = validate_graph(graph)
        if not report["valid"]:
            raise ValueError(report["issues"])
        session.save(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
