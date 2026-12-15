"""Compare crossing deadbands with identical encoder and agreement checks."""

import argparse
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
SOURCE = "conveyor_arrival_lead_holdout.json"
PROJECT = "conveyor_crossing_deadband_replay.json"


def build(case):
    output = case / PROJECT
    if output.exists():
        raise FileExistsError(f"Preserving existing {PROJECT}")
    with ProjectSession.open(case / SOURCE) as session:
        graph = session.graph
        graph.remove("arrival_window")
        baseline = graph.blocks["crossing"]
        baseline.name = "Inspection line · 0.50 px deadband"
        baseline.parameters["maximum_estimate_shift_counts"] = 2
        graph.blocks["earlier_window"].name = "Arrival window · 0.50 px deadband"
        graph.blocks["earlier_window"].position = [2240, 825]

        for original, identifier, name, position in (
            ("crossing", "tighter_crossing", "Inspection line · 0.25 px deadband", [1620, 1100]),
            ("arrival_offset", "tighter_offset", "Apply offset · 0.25 px deadband", [1930, 1100]),
            (
                "arrival_witness",
                "tighter_witness",
                "Verify estimate · 0.25 px deadband",
                [2240, 1100],
            ),
            ("earlier_window", "tighter_window", "Arrival window · 0.25 px deadband", [2240, 1375]),
        ):
            source = graph.blocks[original]
            block = graph.add(
                session.registry.create(
                    source.type_id, block_id=identifier, parameters=source.parameters.copy()
                )
            )
            block.name, block.position = name, position
        graph.blocks["tighter_crossing"].parameters["deadband_pixels"] = 0.25
        graph.connect("project", "projection", "tighter_crossing", "projection")
        graph.connect("project", "report", "tighter_crossing", "projection_report")
        graph.connect("tighter_crossing", "crossings", "tighter_offset", "crossings")
        graph.connect("tighter_offset", "arrivals", "tighter_witness", "crossings")
        graph.connect("tighter_offset", "arrivals", "tighter_window", "arrivals")
        graph.connect("query", "value", "tighter_window", "encoder")

        note = graph.blocks["note"]
        note.name = "Compare crossing deadbands with the agreement guard enabled"
        note.description = (
            "Run All. Both branches use two lead counts, one lag count, and a two-count "
            "crossing estimate agreement limit. The half-pixel deadband delays the first "
            "estimate. The quarter-pixel branch verifies both arrivals against their latches."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
