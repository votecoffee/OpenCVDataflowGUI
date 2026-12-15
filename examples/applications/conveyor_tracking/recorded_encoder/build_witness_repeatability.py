"""Build a two-arrival conveyor replay for timing error and repeatability."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.payloads import frame

HERE = Path(__file__).resolve().parent
WITNESSES = "assets/downstream_witness_repeatability.json"
PROJECT = "conveyor_witness_repeatability_replay.json"
LINE = [[105, 15], [105, 82]]


def witness_record():
    readings = []
    for lane, initial_left, capture, delay in (
        ("lower", 58, "frame_06.png", 1),
        ("upper", 18, "frame_13.png", 5),
    ):
        # The template center is 9.5 px from its initial left edge. The
        # recording starts at encoder 252 and the belt travels 1 px/count.
        center = initial_left + Fraction(19, 2)
        arrival = round(252 + LINE[0][0] - center)
        readings.append(
            {
                "id": f"{lane}_lane_latch",
                "capture": {"source": "frames", "kind": "string", "value": capture},
                "direction": "positive_to_negative",
                "encoder_count": arrival + delay,
            }
        )
    return {
        "schema": "conveyor_crossing_witness_v1",
        "run_id": "generated_two_arrival_repeatability",
        "spatial": frame([140, 90], "frames:image"),
        "line": LINE,
        "witnesses": readings,
    }


def build(case):
    for name in (WITNESSES, PROJECT):
        if (case / name).exists():
            raise FileExistsError(f"Preserving existing {name}")
    (case / WITNESSES).write_text(json.dumps(witness_record(), indent=2) + "\n", encoding="utf-8")
    with ProjectSession.open(case / "conveyor_taught_motion_replay.json") as session:
        graph = session.graph
        monitor = graph.blocks["crossing"]
        monitor.parameters.update(line_start=LINE[0], line_end=LINE[1])
        verifier = graph.add(
            session.registry.create(
                "inspection.verify_conveyor_crossings",
                block_id="witness",
                parameters={"path": WITNESSES, "maximum_error_counts": 2},
            )
        )
        verifier.position = [1930, 310]
        graph.connect("crossing", "crossings", verifier.id, "crossings")
        note = graph.blocks["note"]
        note.name = "Compare timing error across two arrivals"
        note.description = (
            "Run All. Frame 06 is one count late and passes. Frame 13 is five counts late "
            "and is held. Audit the saved CLI receipt for the timing summary."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(case / PROJECT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
