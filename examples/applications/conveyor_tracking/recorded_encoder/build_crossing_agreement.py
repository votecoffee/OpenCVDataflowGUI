"""Compare the same camera update with and without a crossing agreement limit."""

import argparse
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
PROJECT = "conveyor_crossing_agreement_replay.json"


def build(case):
    output = case / PROJECT
    if output.exists():
        raise FileExistsError(f"Preserving existing {output.name}")
    with ProjectSession.open(case / "conveyor_reanchored_crossing_replay.json") as session:
        graph = session.graph
        line = graph.blocks["crossing"]
        line.name = "Report arrival estimate and shift"
        line.parameters.update(line_start=[106.0, 48.0], line_end=[106.0, 78.0])
        strict = graph.add(
            session.registry.create(
                line.type_id,
                block_id="agreement",
                parameters={**line.parameters, "maximum_estimate_shift_counts": 2},
            )
        )
        strict.name = "Require agreement within two counts"
        strict.position = [line.position[0], line.position[1] + 260]
        graph.connect("project", "projection", strict.id, "projection")
        graph.connect("project", "report", strict.id, "projection_report")
        note = graph.blocks["note"]
        note.name = "Compare two trajectory estimates for the same arrival"
        note.description = (
            "Step to frame_06.png. The shifted camera observation moves the predicted X=106 "
            "arrival five encoder counts earlier. The upper block reports it. The lower "
            "block holds it because its limit is two counts."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
