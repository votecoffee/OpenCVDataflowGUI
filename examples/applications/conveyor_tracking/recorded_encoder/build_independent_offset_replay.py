"""Build a separate conveyor recording to check the existing qualified offset."""

import argparse
from pathlib import Path

from build_witness_offset import recording_frames, witness_record, write_json

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
FRAMES = Path("assets/offset_independent")
WITNESSES = "assets/offset_independent_witnesses.json"
PROJECT = "conveyor_offset_independent_replay.json"


def build(case):
    for name in (FRAMES, WITNESSES, PROJECT):
        if (case / name).exists():
            raise FileExistsError(f"Preserving existing {name}")
    witness = witness_record(
        "generated_offset_independent",
        [("lower", 64, "check_frame_05.png", 2), ("upper", 24, "check_frame_12.png", 4)],
    )
    paths = recording_frames(case, FRAMES, "check", (24, 64), 16)
    write_json(case / WITNESSES, witness)
    save_project(case, paths)


def save_project(case, paths):
    with ProjectSession.open(case / "conveyor_offset_application_replay.json") as session:
        graph = session.graph
        graph.blocks["frames"].parameters.update(
            paths=paths, timestamp_manifest=(FRAMES / "capture_times.json").as_posix()
        )
        for key in ("witness", "arrival_witness"):
            graph.blocks[key].parameters["path"] = WITNESSES
        note = graph.blocks["note"]
        note.name = "Check the qualified offset on a third recording"
        note.description = (
            "Run All. The two new parts use the existing three-count offset. "
            "The original errors are two and four counts. The corrected errors are minus one "
            "and plus one count. Audit the saved receipt with its qualification file."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(case / PROJECT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
