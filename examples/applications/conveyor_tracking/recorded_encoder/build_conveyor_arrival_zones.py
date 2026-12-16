"""Compare physical lane assignments with and without an edge clearance."""

import argparse
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
SOURCE = "conveyor_arrival_plane_replay.json"
PROJECT = "conveyor_arrival_zones_replay.json"


def build(case):
    output = case / PROJECT
    if output.exists():
        raise FileExistsError(f"Preserving existing {PROJECT}")
    with ProjectSession.open(case / SOURCE) as session:
        graph = session.graph
        graph.remove("map_lower_lane")
        zones = [
            {"name": "lower_lane", "bounds": [40, 23, 46, 30]},
            {"name": "upper_lane", "bounds": [40, 6, 46, 11]},
        ]
        for key, clearance, y in (
            ("nominal_zones", 0.0, 1340),
            ("guarded_zones", 2.0, 1590),
        ):
            block = graph.add(
                session.registry.create(
                    "inspection.assign_conveyor_zone",
                    block_id=key,
                    parameters={"zones": zones, "minimum_clearance": clearance},
                )
            )
            block.name = f"Assign belt zone · {clearance:g} mm clearance"
            block.position = [3250, y]
            graph.connect("map_both_lanes", "mapped", block.id, "arrival")
        route = graph.add(
            session.registry.create(
                "flow.case",
                block_id="lane_route",
                parameters={"path": "value.zone", "cases": ["lower_lane", "upper_lane"]},
            )
        )
        route.name = "Route by qualified belt zone"
        route.position = [3590, 1590]
        graph.connect("guarded_zones", "assigned", route.id, "value")
        note = graph.blocks["note"]
        note.name = "Route a ticketed arrival by its station footprint"
        note.description = (
            "Run All. Compare assigning the same calibrated belt points with 0 and 2 mm of "
            "required edge clearance. The point at count 329 has 1.25 mm of clearance and "
            "produces a hold report in the guarded branch. Case select receives only the "
            "qualified lower-lane arrival at count 294."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
