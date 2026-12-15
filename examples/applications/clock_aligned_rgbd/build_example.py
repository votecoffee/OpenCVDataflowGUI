"""Build a moving depth replay with distinct clocks and paired trigger events."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from shutil import copy2

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
MOVING = HERE.parent / "moving_robot_frame"
CAMERA_CLOCK = "rgbd_oscillator"
ROBOT_CLOCK = "robot_controller"
CAMERA_EPOCH = 1_660_000_000_000_000_019
ROBOT_EPOCH = 1_760_000_000_000_000_017
RATE = Fraction(100045, 100000)
TRACK_SHIFT_NS = 8_000_000_000


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def clock_events(assets):
    pairs = []
    for second in range(11):
        elapsed = second * 1_000_000_000
        pairs.append(
            {
                "id": f"trigger_{second:02d}",
                "role": "held_out" if second in (2, 5, 8) else "train",
                "source_ns": CAMERA_EPOCH + elapsed,
                "target_ns": ROBOT_EPOCH + round(elapsed * RATE),
            }
        )
    write_json(
        assets / "trigger_pairs.json",
        {
            "schema": "clock_trigger_pairs_v1",
            "run_id": "shared_trigger_recording",
            "source_clock": CAMERA_CLOCK,
            "target_clock": ROBOT_CLOCK,
            "pairs": pairs,
        },
    )


def recording(assets):
    source = MOVING / "assets"
    manifest = json.loads((source / "recording.json").read_text(encoding="utf-8"))
    manifest["clock"] = CAMERA_CLOCK
    for stream in ("color", "depth"):
        for record in manifest[stream]:
            # The original replay header had 5 ms lag. Its raster represents the true instant.
            true_robot_ns = record["timestamp_ns"] + TRACK_SHIFT_NS + 5_000_000
            record["timestamp_ns"] = CAMERA_EPOCH + round((true_robot_ns - ROBOT_EPOCH) / RATE)
            copy2(source / record["path"], assets / record["path"])
        manifest[stream].append(
            {"timestamp_ns": CAMERA_EPOCH + 10_500_000_000, "path": manifest[stream][-1]["path"]}
        )
    write_json(assets / "recording.json", manifest)


def save_graph(case):
    with ProjectSession.open(MOVING / "moving_robot_frame.json") as session:
        graph = session.graph
        graph.bind_project_dir(case)
        graph.blocks["replay"].parameters["path"] = "assets/recording.json"
        sync = graph.blocks["sync"]
        track = sync.parameters["trajectory"]
        if track["samples"][0]["timestamp_ns"] != ROBOT_EPOCH:
            raise ValueError("The moving RGB-D fixture epoch changed")
        track["clock"] = ROBOT_CLOCK
        for sample in track["samples"]:
            sample["timestamp_ns"] += TRACK_SHIFT_NS
        sync.parameters["offset_ms"] = 0.0
        sync.exposed_inputs = ["capture", "clock_alignment"]

        align = graph.add(
            session.registry.create(
                "calibration.align_clocks",
                block_id="align",
                parameters={"path": "assets/trigger_pairs.json"},
            )
        )
        align.position = [0, 280]
        align.exposed_outputs = ["alignment", "report"]
        graph.connect("align", "alignment", "sync", "clock_alignment")
        note = graph.blocks["note"]
        note.name = "Match the depth clock to the robot clock"
        note.position = [0, 530]
        note.description = (
            "Run All. Paired trigger events estimate a 450 ppm rate difference. "
            "The first two landmarks pass. Capture 3 has a wide robot feedback gap. "
            "Capture 4 falls beyond the calibrated interval. Original generated fixtures (MIT)."
        )
        report = validate_graph(graph)
        if not report["valid"]:
            raise ValueError(report["issues"])
        graph.save(case / "clock_aligned_robot_frame.json")


def build(case):
    assets = case / "assets"
    if (case / "clock_aligned_robot_frame.json").exists() or assets.exists():
        raise FileExistsError("Choose a directory without existing clock-alignment assets")
    assets.mkdir(parents=True)
    clock_events(assets)
    recording(assets)
    save_graph(case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    build(parser.parse_args().output.resolve())
