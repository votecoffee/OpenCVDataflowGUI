"""Generate separate conveyor recordings for an offline timing-offset check."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import ProjectSession, validate_graph
from opencv_dataflow.payloads import frame

HERE = Path(__file__).resolve().parent
LINE = [[105, 15], [105, 82]]
HOLD_FRAMES = Path("assets/offset_holdout")
HOLD_TIMES = "assets/offset_holdout/capture_times.json"
FIT_WITNESSES = "assets/offset_fit_witnesses.json"
HOLD_WITNESSES = "assets/offset_holdout_witnesses.json"
FIT_PROJECT = "conveyor_offset_fit_replay.json"
HOLD_PROJECT = "conveyor_offset_holdout_replay.json"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def witness_record(run_id, targets):
    witnesses = []
    for lane, initial_left, filename, delay in targets:
        center = initial_left + Fraction(19, 2)
        arrival = round(252 + LINE[0][0] - center)
        witnesses.append(
            {
                "id": f"{lane}_latch",
                "capture": {"source": "frames", "kind": "string", "value": filename},
                "direction": "positive_to_negative",
                "encoder_count": arrival + delay,
            }
        )
    return {
        "schema": "conveyor_crossing_witness_v1",
        "run_id": run_id,
        "spatial": frame([140, 90], "frames:image"),
        "line": LINE,
        "witnesses": witnesses,
    }


def recording_frames(case, folder, prefix, initial_positions, background):
    captures = json.loads((case / "assets/capture_times.json").read_text(encoding="utf-8"))
    template = cv2.imread(str(case / "assets/template.png"), cv2.IMREAD_GRAYSCALE)
    if template is None or template.shape != (16, 20):
        raise ValueError("Expected a 16 by 20 generated part template")
    paths = []
    (case / folder).mkdir()
    for index, capture in enumerate(captures["frames"]):
        image = np.full((90, 140), background, dtype=np.uint8)
        for left, y in zip(initial_positions, (22, 55), strict=True):
            x = left + 6 * index
            if x + 20 <= image.shape[1]:
                image[y : y + 16, x : x + 20] = template
        capture["filename"] = f"{prefix}_{capture['filename']}"
        path = folder / capture["filename"]
        if not cv2.imwrite(str(case / path), image):
            raise OSError(f"Could not save {path}")
        paths.append(path.as_posix())
    write_json(case / folder / "capture_times.json", captures)
    return paths


def saved_project(case, output, witness_path, paths=None):
    with ProjectSession.open(case / "conveyor_witness_repeatability_replay.json") as session:
        graph = session.graph
        graph.blocks["witness"].parameters["path"] = witness_path
        if paths is not None:
            graph.blocks["frames"].parameters.update(paths=paths, timestamp_manifest=HOLD_TIMES)
        note = graph.blocks["note"]
        note.name = "Held-out offset recording" if paths is not None else "Fit offset recording"
        note.description = (
            "Run all frames to save a detailed receipt. Use the paired witness file to audit "
            "this recording, then use both complete audits to qualify the offset."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(case / output)


def build(case):
    for name in (HOLD_FRAMES, FIT_WITNESSES, HOLD_WITNESSES, FIT_PROJECT, HOLD_PROJECT):
        if (case / name).exists():
            raise FileExistsError(f"Preserving existing {name}")
    fit = witness_record(
        "generated_offset_fit",
        [("lower", 58, "frame_06.png", 3), ("upper", 18, "frame_13.png", 3)],
    )
    holdout = witness_record(
        "generated_offset_holdout",
        [("lower", 60, "offset_frame_06.png", 4), ("upper", 22, "offset_frame_12.png", 3)],
    )
    write_json(case / FIT_WITNESSES, fit)
    write_json(case / HOLD_WITNESSES, holdout)
    paths = recording_frames(case, HOLD_FRAMES, "offset", (22, 60), 24)
    saved_project(case, FIT_PROJECT, FIT_WITNESSES)
    saved_project(case, HOLD_PROJECT, HOLD_WITNESSES, paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
