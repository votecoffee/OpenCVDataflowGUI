"""Replay a deliberate reset after the recorded encoder hold."""

import argparse
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
SOURCE = "conveyor_encoder_query_hold_replay.json"
PROJECT = "conveyor_encoder_query_recovery_replay.json"
RESET_CYCLE = 24


def build(case):
    output = case / PROJECT
    if output.exists():
        raise FileExistsError(f"Preserving existing {PROJECT}")
    with ProjectSession.open(case / SOURCE) as session:
        graph = session.graph
        recipe = graph.recipes.put("reset_replay", {"acknowledged": True})
        graph.recipes.activate(recipe, project_default=True)
        select = graph.add(
            session.registry.create(
                "flow.case",
                block_id="select_reset_cycle",
                parameters={"path": "value.cycle", "cases": [RESET_CYCLE]},
            )
        )
        select.name = f"Replay operator reset at cycle {RESET_CYCLE}"
        select.position = [1540, 1230]
        ack = graph.add(
            session.registry.create(
                "recipe.field",
                block_id="reset_ack",
                parameters={"path": "settings.acknowledged"},
            )
        )
        ack.name = "Recorded reset acknowledgment"
        ack.position = [1900, 1230]
        graph.connect("query", "report", select.id, "value")
        graph.connect(select.id, "case_1", ack.id, "value")
        graph.connect(ack.id, "value", "guarded_window", "reset")
        graph.blocks["guarded_window"].name = "Arrival window · explicit recovery"
        note = graph.blocks["note"]
        note.name = "Replay one reset after the encoder hold"
        note.description = (
            "Run All. The guarded window holds at cycle 20 while queries resume. "
            f"The graph replays one explicit acknowledgment at cycle {RESET_CYCLE}. "
            "The later valid arrival is emitted at count 329."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
