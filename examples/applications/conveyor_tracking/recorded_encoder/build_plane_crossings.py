"""Add a synthetic affine belt-plane calibration to the taught conveyor replay."""

import argparse
import json
from pathlib import Path

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
CALIBRATION = "assets/belt_plane.json"
PROJECT = "conveyor_belt_plane_replay.json"


def build(case):
    for name in (CALIBRATION, PROJECT):
        if (case / name).exists():
            raise FileExistsError(f"Preserving existing {name}")
    mapping = {
        "model": "planar_homography_v1",
        "pixel_to_physical": [[0.5, 0, -10], [0, 0.5, -5], [0, 0, 1]],
        "units": "mm",
        "rms_error": 0.0,
        "image_size": [140, 90],
        "origin_pixel": [20, 10],
        "plane_only": True,
    }
    (case / CALIBRATION).write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")

    with ProjectSession.open(case / "conveyor_taught_motion_replay.json") as session:
        graph = session.graph
        profile = graph.add(
            session.registry.create(
                "input.calibration",
                block_id="belt_calibration",
                parameters={"path": CALIBRATION, "path_base": "project"},
            )
        )
        profile.name = "Generated belt-plane calibration"
        profile.position = [1620, 590]
        mapper = graph.add(
            session.registry.create(
                "calibration.map_conveyor_crossings",
                block_id="belt_crossings",
                parameters={"registration": "fixed_grid", "qualified_bounds": [0, 0, 150, 89]},
            )
        )
        mapper.position = [1930, 400]
        graph.connect("crossing", "crossings", mapper.id, "crossings")
        graph.connect(profile.id, "profile", mapper.id, "mapping")
        note = graph.blocks["note"]
        note.name = "Report a downstream crossing in belt millimeters"
        note.description = (
            "Run All. The synthetic affine calibration admits the crossing beyond the camera "
            "raster inside its declared bounds. Inspect Mapped for the position, encoder "
            "estimate and source tickets. Clear Qualified bounds to see the same crossing held."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(case / PROJECT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
