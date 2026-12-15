"""Build a graph that applies the qualification from the two recorded runs."""

import argparse
import json
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.conveyor_witness_audit import audit_conveyor_witnesses
from opencv_dataflow.conveyor_witness_offset import qualify_conveyor_offset

HERE = Path(__file__).resolve().parent
QUALIFICATION = "assets/conveyor_arrival_qualification.json"
PROJECT = "conveyor_offset_application_replay.json"


def build(case):
    for name in (PROJECT, QUALIFICATION):
        if (case / name).exists():
            raise FileExistsError(f"Preserving existing {name}")

    audits = []
    for kind in ("fit", "holdout"):
        with ProjectSession.open(case / f"conveyor_offset_{kind}_replay.json") as session:
            run = session.run(all_images=True)
        witnesses = json.loads(
            (case / f"assets/offset_{kind}_witnesses.json").read_text(encoding="utf-8")
        )
        audits.append(audit_conveyor_witnesses(run, witnesses, "witness"))
    qualified = qualify_conveyor_offset(*audits, maximum_residual_counts=1)
    if qualified["approved_offset_counts"] != 3:
        raise ValueError(qualified["reasons"])
    (case / QUALIFICATION).write_text(json.dumps(qualified, indent=2) + "\n", encoding="utf-8")

    save_project(case)


def save_project(case, *, expected_revision=None):
    with ProjectSession.open(case / "conveyor_offset_holdout_replay.json") as session:
        graph = session.graph
        apply_offset = graph.add(
            session.registry.create(
                "calibration.apply_conveyor_offset",
                block_id="arrival_offset",
                parameters={"path": QUALIFICATION},
            )
        )
        apply_offset.position = [1930, 585]
        graph.connect("crossing", "crossings", apply_offset.id, "crossings")
        raw_verifier = graph.blocks["witness"]
        raw_verifier.name = "Verify original crossings"
        corrected = graph.add(
            session.registry.create(
                raw_verifier.type_id,
                block_id="arrival_witness",
                parameters=dict(raw_verifier.parameters),
            )
        )
        corrected.name = "Verify corrected arrivals"
        corrected.position = [2240, 585]
        graph.connect(apply_offset.id, "arrivals", corrected.id, "crossings")
        note = graph.blocks["note"]
        note.name = "Apply a qualified encoder correction"
        note.description = (
            "Run All. The original witness check holds both arrivals. Apply conveyor offset "
            "adds three counts to each estimate and the corrected witness check passes both."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(case / PROJECT, expected_revision=expected_revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
