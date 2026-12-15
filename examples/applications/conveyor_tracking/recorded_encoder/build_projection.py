"""Add a separate downstream encoder query to the recorded conveyor replay."""

import argparse
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent


def build(case):
    output = case / "conveyor_projection_replay.json"
    if output.exists():
        raise FileExistsError("Preserving the existing projection example")
    with ProjectSession.open(case / "conveyor_encoder_replay.json") as session:
        graph = session.graph
        # The independent query arrives three counts after the corresponding exposure.
        query = graph.add(
            session.registry.create(
                "input.counter", block_id="query", parameters={"start": 255, "step": 6}
            )
        )
        query.name, query.position = "Downstream encoder queries", [940, 530]
        query.exposed_outputs = ["value"]
        projection = graph.add(
            session.registry.create(
                "sequence.project_conveyor_tracks",
                block_id="project",
                parameters={"maximum_travel_pixels": 18.0},
            )
        )
        projection.position = [1270, 310]
        graph.connect("track", "tracks", "project", "tracks")
        graph.connect("query", "value", "project", "encoder")
        note = graph.blocks["note"]
        note.name = "Update conveyor tracks between camera exposures"
        note.description = (
            "Run All. A separate counter requests positions three counts after each exposure. "
            "Frame 7 has no accepted camera track update, but encoder projection continues. "
            "A track is withheld once it travels more than 18 pixels since its last detection."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
