"""Build the saved controls for opening a conveyor arrival window earlier."""

import argparse
from pathlib import Path

from build_witness_offset import recording_frames, witness_record, write_json

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
SOURCE = "conveyor_arrival_window_replay.json"
COMPARISON = "conveyor_arrival_lead_comparison.json"
HOLDOUT = "conveyor_arrival_lead_holdout.json"
FRAMES = Path("assets/arrival_lead_holdout")
WITNESSES = "assets/arrival_lead_holdout_witnesses.json"
LEAD_COUNTS = 2


def save_replay(case, output, paths=None):
    with ProjectSession.open(case / SOURCE) as session:
        graph = session.graph
        baseline = graph.blocks["arrival_window"]
        baseline.name = "Baseline arrival window"
        earlier = graph.add(
            session.registry.create(
                baseline.type_id,
                block_id="earlier_window",
                parameters={**baseline.parameters, "lead_counts": LEAD_COUNTS},
            )
        )
        earlier.name = "Earlier arrival window"
        earlier.position = [baseline.position[0], baseline.position[1] + 220]
        graph.connect("arrival_offset", "arrivals", earlier.id, "arrivals")
        graph.connect("query", "value", earlier.id, "encoder")
        note = graph.blocks["note"]
        note.name = "Compare lead counts against downstream latches"
        note.description = (
            "Run All. Both monitors use the same corrected estimates and encoder queries. "
            "Compare one and two lead counts with one lag count. Audit each Due output "
            "against the independent latches with a one-count trigger tolerance."
        )
        if paths is not None:
            graph.blocks["frames"].parameters.update(
                paths=paths, timestamp_manifest=(FRAMES / "capture_times.json").as_posix()
            )
            graph.blocks["query"].parameters["start"] = 257
            for key in ("witness", "arrival_witness"):
                graph.blocks[key].parameters["path"] = WITNESSES
            note.name = "Check the same lead counts on a shifted query phase"
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(case / output)


def build(case):
    for name in (COMPARISON, HOLDOUT, FRAMES, WITNESSES):
        if (case / name).exists():
            raise FileExistsError(f"Preserving existing {name}")
    save_replay(case, COMPARISON)
    paths = recording_frames(case, FRAMES, "lead_holdout", (21, 55), 20)
    witness = witness_record(
        "generated_arrival_lead_holdout",
        [
            ("lower", 55, "lead_holdout_frame_06.png", 2),
            ("upper", 21, "lead_holdout_frame_12.png", 4),
        ],
    )
    write_json(case / WITNESSES, witness)
    save_replay(case, HOLDOUT, paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
