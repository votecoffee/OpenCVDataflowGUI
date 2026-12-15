"""Map individual due arrivals with full-frame and lower-lane belt bounds."""

import argparse
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
SOURCE = "conveyor_arrival_handoff_replay.json"
PROJECT = "conveyor_arrival_plane_replay.json"


def build(case):
    output = case / PROJECT
    if output.exists():
        raise FileExistsError(f"Preserving existing {PROJECT}")
    with ProjectSession.open(case / SOURCE) as session:
        graph = session.graph
        graph.remove("arrival_route")
        profile = graph.add(
            session.registry.create(
                "input.calibration",
                block_id="belt_calibration",
                parameters={"path": "assets/belt_plane.json", "path_base": "project"},
            )
        )
        profile.name = "Generated belt-plane calibration"
        profile.position = [2550, 1590]
        for key, name, bounds, y in (
            ("map_both_lanes", "Map arrival · full grid", [], 1340),
            ("map_lower_lane", "Map arrival · lower lane", [0, 40, 139, 89], 1590),
        ):
            mapper = graph.add(
                session.registry.create(
                    "calibration.map_conveyor_crossings",
                    block_id=key,
                    parameters={"registration": "fixed_grid", "qualified_bounds": bounds},
                )
            )
            mapper.name, mapper.position = name, [2910, y]
            graph.connect("arrival_records", "arrival", key, "crossings")
            graph.connect(profile.id, "profile", key, "mapping")
        note = graph.blocks["note"]
        note.name = "Map each due arrival into belt coordinates"
        note.description = (
            "Run All. The two mapping branches use the same generated belt calibration. "
            "Compare the full camera grid with the lower-lane bounds. The output retains "
            "the individual arrival ticket and records its calibrated position in millimeters."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
