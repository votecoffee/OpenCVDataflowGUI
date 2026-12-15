"""Build an offline export and independent measurement replay in the ChArUco example."""

import argparse
import json
from pathlib import Path
from shutil import copy2

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
MOVING = HERE.parent / "moving_robot_frame"
ARTIFACT = "assets/approved_timing.json"
RECORDING = "assets/measurement/recording.json"
EXPORT_PROJECT = "export_timing.json"
MEASURE_PROJECT = "apply_approved_timing.json"


def build_export(case):
    with ProjectSession.open(case / "charuco_timing.json") as session:
        graph = session.graph
        save = graph.add(
            session.registry.create(
                "output.hand_eye_timing",
                block_id="publish",
                parameters={"path": "exported_timing.json"},
            )
        )
        save.position = [1960, 315]
        save.exposed_outputs = ["info"]
        graph.connect("fit", "correction", "publish", "correction")
        graph.connect("fit", "report", "publish", "report")
        note = graph.blocks["notes"]
        note.description += (
            " An accepted fit writes exported_timing.json once. "
            "Inspect the save block for its digest."
        )
        session.save(case / EXPORT_PROJECT)

    # Replay the export graph itself to create the checked-in control.
    with ProjectSession.open(case / EXPORT_PROJECT) as session:
        session.graph.blocks["publish"].parameters["path"] = ARTIFACT
        result = session.run(all_images=True)
        if not result["passed"]:
            raise RuntimeError("The ChArUco timing export did not pass")
        return session.graph.blocks["publish"].last_result.outputs["info"]["sha256"]


def build_recording(case):
    source, target = MOVING / "assets", (case / RECORDING).parent
    target.mkdir()
    data = json.loads((source / "recording.json").read_text(encoding="utf-8"))
    for stream in ("color", "depth"):
        for frame in data[stream]:
            # Advance this independent measurement track by 100 ms and inject a 35 ms lag.
            # The original images had a 5 ms lag, so the header advances by 70 ms.
            frame["timestamp_ns"] += 70_000_000
            copy2(source / frame["path"], target / frame["path"])
    (case / RECORDING).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def build_measurement(case, digest):
    with ProjectSession.open(MOVING / "moving_robot_frame.json") as session:
        graph = session.graph
        graph.bind_project_dir(case)
        blocks = graph.blocks
        blocks["replay"].parameters["path"] = RECORDING
        sync = blocks["sync"]
        sync.parameters["offset_ms"] = 0
        sync.exposed_inputs = ["capture", "correction"]
        for sample in sync.parameters["trajectory"]["samples"]:
            sample["timestamp_ns"] += 100_000_000
        load = graph.add(
            session.registry.create(
                "calibration.load_hand_eye_timing",
                block_id="timing_file",
                parameters={"path": ARTIFACT, "expected_sha256": digest},
            )
        )
        load.position = [0, 275]
        load.exposed_outputs = ["correction", "info"]
        graph.connect("timing_file", "correction", "sync", "correction")
        note = blocks["note"]
        note.name = "Measure with the pinned ChArUco timing correction"
        note.position = [0, 505]
        note.description = (
            "Run All. The first two depth captures meet the landmark tolerance. "
            "The third holds when the robot feedback bracket exceeds 25 ms. "
            "Original generated data by OpenCVDataflowGUI contributors (MIT)."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        graph.save(case / MEASURE_PROJECT)


def build(case):
    for name in (EXPORT_PROJECT, MEASURE_PROJECT, ARTIFACT, str(Path(RECORDING).parent)):
        if (case / name).exists():
            raise FileExistsError(f"Preserving existing {name}")
    digest = build_export(case)
    build_recording(case)
    build_measurement(case, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", type=Path, default=HERE, help="Directory with the generated ChArUco case"
    )
    build(parser.parse_args().case.resolve())
