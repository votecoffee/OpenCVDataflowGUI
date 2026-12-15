"""Replay a reset that discards an arrival queued before a query gap."""

import argparse
import json
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
SOURCE = "conveyor_encoder_query_recovery_replay.json"
PROJECT = "conveyor_encoder_reset_discard_replay.json"
QUERY_LOG = "assets/encoder_queries_reset_discard.json"


def build(case):
    for name in (PROJECT, QUERY_LOG):
        if (case / name).exists():
            raise FileExistsError(f"Preserving existing {name}")
    document = json.loads((case / "assets/encoder_queries_irregular.json").read_bytes())
    if document["samples"][19:21] != [294, 298]:
        raise ValueError("Expected the irregular query fixture")
    document["samples"][20] = None
    (case / QUERY_LOG).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    with ProjectSession.open(case / SOURCE) as session:
        graph = session.graph
        graph.blocks["query"].parameters["path"] = QUERY_LOG
        for key in ("earlier_window", "guarded_window"):
            graph.blocks[key].parameters["lead_counts"] = 0
        note = graph.blocks["note"]
        note.name = "Reset an arrival queued before the encoder gap"
        note.description = (
            "Run All. Cycle 20 queues the first estimate at query 294. Cycle 21 "
            "holds the guard on a missing reading. The reset at cycle 24 discards "
            "the queued arrival. The next valid arrival emits at count 329."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(case / PROJECT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
