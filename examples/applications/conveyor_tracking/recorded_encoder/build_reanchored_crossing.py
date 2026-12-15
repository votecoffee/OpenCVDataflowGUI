"""Build a recorded conveyor replay with one shifted camera observation."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import ProjectSession, validate_graph

HERE = Path(__file__).resolve().parent
FRAME = "assets/reanchored/frame_06.png"
PROJECT = "conveyor_reanchored_crossing_replay.json"


def build(case):
    for name in (FRAME, PROJECT):
        if (case / name).exists():
            raise FileExistsError(f"Preserving existing {name}")
    image = cv2.imread(str(case / "assets/frame_06.png"), cv2.IMREAD_GRAYSCALE)
    template = cv2.imread(str(case / "assets/template.png"), cv2.IMREAD_GRAYSCALE)
    if image is None or template is None or not np.array_equal(image[55:71, 94:114], template):
        raise ValueError("Expected the nominal generated template in the second lane of frame 06")
    image[55:71, 94:114] = 20
    image[55:71, 99:119] = template
    (case / FRAME).parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(case / FRAME), image):
        raise OSError("Could not write the shifted camera observation")

    with ProjectSession.open(case / "conveyor_crossing_replay.json") as session:
        graph = session.graph
        frames = graph.blocks["frames"]
        frames.parameters["paths"][6] = FRAME
        line = graph.blocks["crossing"]
        line.parameters["line_start"] = [102.0, 48.0]
        line.parameters["line_end"] = [102.0, 78.0]
        note = graph.blocks["note"]
        note.name = "Hold a crossing caused by a camera estimate update"
        note.description = (
            "Run All or step to frame_06.png. The second lane shifts by five pixels in "
            "this generated frame. The line reports that the current encoder trajectory "
            "does not bracket X=102. The remaining frames resume the nominal recording."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        session.save(case / PROJECT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=HERE)
    build(parser.parse_args().case.resolve())
