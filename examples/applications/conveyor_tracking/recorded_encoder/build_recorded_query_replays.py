"""Compare an irregular recorded query stream with one missing reading."""

import argparse
import json
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
SOURCE = "conveyor_interleaved_encoder_replay.json"
CASES = {
    "irregular": "Replay irregular encoder queries",
    "missing_sample": "Replay a missing encoder query",
}


def build(case):
    for suffix in CASES:
        for name in (
            f"assets/encoder_queries_{suffix}.json",
            f"conveyor_encoder_queries_{suffix}.json",
        ):
            if (case / name).exists():
                raise FileExistsError(f"Preserving existing {name}")
    samples = list(range(257, 342, 2))
    samples[1:3] = [258, 262]
    samples[19:21] = [294, 298]
    for suffix, title in CASES.items():
        path = f"assets/encoder_queries_{suffix}.json"
        readings = samples if suffix == "irregular" else [*samples[:19], None, *samples[20:]]
        manifest = {"schema": "encoder_query_replay_v1", "samples": readings}
        (case / path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with ProjectSession.open(case / SOURCE) as session:
            graph = session.graph
            original = graph.blocks["query"]
            outgoing = [wire for wire in graph.connections if wire.source == original.id]
            graph.remove(original.id)
            query = graph.add(
                session.registry.create(
                    "input.encoder_query_replay", block_id=original.id, parameters={"path": path}
                )
            )
            query.position = original.position
            for wire in outgoing:
                graph.connect(query.id, wire.output, wire.target, wire.input)
            note = graph.blocks["note"]
            note.name = title
            note.description = (
                "Run All. The camera sequence and crossing settings match the interleaved "
                "replay. Compare the resulting arrival events with the other query manifest. "
                "At cycle 20, the irregular manifest reads 294 and the missing manifest "
                "leaves the same cycle empty."
            )
            status = validate_graph(graph)
            if not status["valid"]:
                raise ValueError(status["issues"])
            session.save(case / f"conveyor_encoder_queries_{suffix}.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
