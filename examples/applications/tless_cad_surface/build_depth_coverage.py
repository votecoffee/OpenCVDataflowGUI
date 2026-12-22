"""Build controlled depth-return replays from the bundled T-LESS capture."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Connection, Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
DEPTH = "assets/depth/000220.png"
CASES = (
    (
        "depth_coverage.json", None,
        "Check return coverage and CAD distances on the original PrimeSense capture.",
    ),
    (
        "depth_local_gap.json", (405, 210, 435, 230),
        "A contiguous 600-pixel gap triggers the hole limit even with over 95% coverage.",
    ),
    (
        "depth_dropout.json", (405, 200, 470, 270),
        "A larger dropout fails both depth limits. Review CAD distances for surviving points.",
    ),
)


def build():
    source = (HERE / DEPTH).read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    expected = json.loads((HERE / "provenance.json").read_bytes())["assets"][DEPTH]["sha256"]
    if digest != expected:
        raise ValueError("Bundled T-LESS depth no longer matches its source hash")
    original = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_UNCHANGED)
    registry = builtin_registry()
    controls = {}

    for filename, bounds, purpose in CASES:
        path = DEPTH
        if bounds is not None:
            x0, y0, x1, y1 = bounds
            values = original.copy()
            values[y0:y1, x0:x1] = 0
            path = f"assets/depth/{Path(filename).stem}.png"
            if not cv2.imwrite(str(HERE / path), values):
                raise OSError(f"Could not write {path}")
        controls[filename] = {
            "depth_path": path,
            "depth_sha256": hashlib.sha256((HERE / path).read_bytes()).hexdigest(),
            "zeroed_xyxy_end_exclusive": bounds,
        }

        graph = Graph.load(HERE / "project.json", registry)
        try:
            graph.example_note = ExampleNote("T-LESS depth coverage and CAD", purpose)
            note = graph.blocks["scope"]
            note.name = "T-LESS depth coverage and CAD"
            note.description += " Depth-return study. " + purpose
            graph.blocks["depth"].parameters["path"] = path
            graph.blocks["mask"].position = [0, 355]
            graph.blocks["judgment"].name = "Record depth and CAD judgment"
            coverage = registry.create(
                "3d.check_depth_coverage", block_id="coverage",
                parameters={"minimum_coverage": 0.95, "maximum_missing_component_pixels": 300},
            )
            coverage.position = [355, 140]
            coverage.exposed_inputs = ["depth", "mask"]
            coverage.exposed_outputs = ["depth", "missing_mask", "report", "result_graphics"]
            graph.add(coverage)

            preview = registry.create("cv.overlay_result_graphics", block_id="gap_overlay")
            preview.name = "Locate largest gap on depth"
            preview.position = [725, -55]
            preview.exposed_inputs = ["image", "graphics_1"]
            graph.add(preview)
            filmstrip = registry.create("output.filmstrip_image", block_id="gap_filmstrip")
            filmstrip.position = [1065, -55]
            graph.add(filmstrip)

            graph.connections.remove(Connection("depth", "depth", "backproject", "depth"))
            for wire in (
                ("depth", "depth", "coverage", "depth"),
                ("mask", "image", "coverage", "mask"),
                ("coverage", "depth", "backproject", "depth"),
                ("coverage", "depth", "gap_overlay", "image"),
                ("coverage", "result_graphics", "gap_overlay", "graphics_1"),
                ("gap_overlay", "image", "gap_filmstrip", "image"),
            ):
                graph.connect(*wire)
            graph.save(HERE / filename)
        finally:
            graph.close()

    (HERE / "depth_coverage_provenance.json").write_text(
        json.dumps({"source_depth_sha256": digest, "cases": controls}, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )


if __name__ == "__main__":
    build()
