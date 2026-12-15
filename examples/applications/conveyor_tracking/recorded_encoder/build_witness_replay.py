"""Build a conveyor verification replay with independently generated witness counts."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.payloads import frame

HERE = Path(__file__).resolve().parent
NOMINAL = "assets/downstream_witness_nominal.json"
LATE = "assets/downstream_witness_late.json"
MISSED = "assets/downstream_witness_unpredicted.json"
PROJECT = "conveyor_verified_crossing_replay.json"


def record(delay):
    # Nominal center reaches x=141 after the belt travels from the original center
    # 58 + (20 - 1)/2. The first capture is at counter 252 (249 + 30 ms / 10 ms).
    first_center = 58 + Fraction(19, 2)
    latched = round(252 + (141 - first_center)) + delay
    return {
        "schema": "conveyor_crossing_witness_v1",
        "run_id": "generated_late_latch" if delay else "generated_nominal_latch",
        "spatial": frame([140, 90], "frames:image"),
        "line": [[141, 48], [141, 78]],
        "witnesses": [
            {
                "id": "downstream_line_001",
                "capture": {"source": "frames", "kind": "string", "value": "frame_12.png"},
                "direction": "positive_to_negative",
                "encoder_count": latched,
            },
        ],
    }


def unpredicted_record():
    result = record(0)
    result["run_id"] = "generated_unpredicted_latch"
    result["witnesses"].append(
        {
            "id": "downstream_line_002",
            "capture": {"source": "frames", "kind": "string", "value": "frame_14.png"},
            "direction": "positive_to_negative",
            "encoder_count": 338,
        }
    )
    return result


def build(case):
    for name in (NOMINAL, LATE, MISSED, PROJECT):
        if (case / name).exists():
            raise FileExistsError(f"Preserving existing {name}")
    for name, data in ((NOMINAL, record(0)), (LATE, record(7)), (MISSED, unpredicted_record())):
        (case / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    with ProjectSession.open(case / "conveyor_belt_plane_replay.json") as session:
        graph = session.graph
        check = graph.add(
            session.registry.create(
                "inspection.verify_conveyor_crossings",
                block_id="witness",
                parameters={"path": NOMINAL, "maximum_error_counts": 2},
            )
        )
        check.position = [1930, 135]
        graph.connect("crossing", "crossings", check.id, "crossings")
        note = graph.blocks["note"]
        note.name = "Check the predicted arrival against a downstream witness"
        note.description = (
            "Run All. The generated nominal witness agrees with the predicted crossing. "
            "Change the witness path to assets/downstream_witness_late.json and rerun "
            "to see a seven-count error. The separate belt-plane branch still shows the estimate."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(case / PROJECT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
