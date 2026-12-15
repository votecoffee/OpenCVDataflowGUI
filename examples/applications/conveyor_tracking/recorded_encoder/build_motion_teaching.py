"""Package a taught-motion replay and an independent held-out slip control."""

import argparse
import json
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.payloads import frame

HERE = Path(__file__).resolve().parent
GOOD = "assets/teach_conveyor_motion.json"
SLIP = "assets/teach_conveyor_slip.json"
PROJECT = "conveyor_taught_motion_replay.json"


def teaching_record(slip=False):
    size = [140, 90]
    observations = []
    for pass_id, start, y in (("upper", 17.5, 26.5), ("lower", 54.5, 64.5)):
        for i, travel in enumerate((0, 10, 20, 30, 40)):
            x = start + travel
            if slip and pass_id == "lower" and i == 3:
                x += 2.5
            observations.append(
                dict(
                    id=f"{pass_id}_{i}",
                    pass_id=pass_id,
                    encoder_count=9_000_000_000_000_019 + travel,
                    center=[x, y],
                    role="held_out" if i % 2 else "train",
                )
            )
    return dict(
        schema="conveyor_motion_observations_v1",
        run_id="belt_teaching_slip" if slip else "belt_teaching_two_lanes",
        image_size=size,
        spatial=frame(size, "frames:image"),
        observations=observations,
    )


def build(case):
    for name in (GOOD, SLIP, PROJECT):
        if (case / name).exists():
            raise FileExistsError(f"Preserving existing {name}")
    for name, slip in ((GOOD, False), (SLIP, True)):
        (case / name).write_text(
            json.dumps(teaching_record(slip), indent=2) + "\n", encoding="utf-8"
        )
    with ProjectSession.open(case / "conveyor_crossing_replay.json") as session:
        graph = session.graph
        calibrate = graph.add(
            session.registry.create(
                "calibration.teach_conveyor_motion",
                block_id="teach",
                parameters={"path": GOOD},
            )
        )
        calibrate.position = [620, 0]
        tracking = graph.blocks["track"]
        tracking.exposed_inputs.append("motion_calibration")
        tracking.parameters["pixels_per_count"] = [0.4, 0.2]
        graph.connect(calibrate.id, "motion", tracking.id, "motion_calibration")
        note = graph.blocks["note"]
        note.name = "Use the taught conveyor motion for downstream tracking"
        note.description = (
            "Run All. The teaching record contains two target passes. The held-out views "
            "qualify the belt motion before tracking and downstream projection."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(case / PROJECT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
