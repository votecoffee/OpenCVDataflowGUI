"""Build the moving tray and missing-fiducial replays from the attributed composites."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry, validate_graph
from opencv_dataflow.core import Connection, Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
IDS = [17, 4, 23, 8]
REPLACEMENT_ID = 42
OUTPUT_SIZE = (500, 405)
CAMERA_SIZE = (690, 580)
TAUGHT_CORNERS = [[70, 70], [569, 70], [569, 474], [70, 474]]
MOVED_CORNERS = [[94, 132], [577, 62], [625, 451], [147, 510]]
SOURCE_HASHES = {
    "01_pass": "96f363cb7d381c971bd5e5b60ff306b6f95c7b051e853ef4e2ac5ec7dfdde9d2",
    "02_wrong_angle": "c582928d8aa6f91093989d82434414319708184922d771cf1fb433014548a3dc",
}
CASES = (
    ("07_marked_tray", "01_pass", TAUGHT_CORNERS, False, None),
    ("08_moved_tray", "01_pass", MOVED_CORNERS, False, None),
    ("09_moved_wrong_angle", "02_wrong_angle", MOVED_CORNERS, False, "fixture.angle_out_of_range"),
    ("10_wrong_marker_id", "01_pass", MOVED_CORNERS, True, "aruco_missing_ids"),
)


def build_images():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    provenance = []
    tray_width, tray_height = OUTPUT_SIZE
    left, top = TAUGHT_CORNERS[0]
    for name, original, target, replace_marker, _ in CASES:
        raw = (HERE / "assets" / f"{original}.png").read_bytes()
        if hashlib.sha256(raw).hexdigest() != SOURCE_HASHES[original]:
            raise ValueError(f"The attributed tray composite changed: {original}")
        tray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if tray is None or tray.shape[:2] != (tray_height, tray_width):
            raise ValueError("The source tray does not match the taught grid")
        camera = np.full((CAMERA_SIZE[1], CAMERA_SIZE[0], 3), (30, 28, 26), np.uint8)
        camera[top:top + tray_height, left:left + tray_width] = tray
        visible_ids = [*IDS]
        if replace_marker:
            visible_ids[2] = REPLACEMENT_ID
        for marker_id, (x, y) in zip(visible_ids, TAUGHT_CORNERS, strict=True):
            camera[y - 29:y + 30, x - 29:x + 30] = 245
            marker = cv2.aruco.generateImageMarker(dictionary, marker_id, 43)
            camera[y - 21:y + 22, x - 21:x + 22] = marker[..., None]
        if target != TAUGHT_CORNERS:
            matrix = cv2.getPerspectiveTransform(np.float32(TAUGHT_CORNERS), np.float32(target))
            camera = cv2.warpPerspective(
                camera, matrix, CAMERA_SIZE, borderValue=(30, 28, 26),
            )
        ok, encoded = cv2.imencode(".png", camera, [cv2.IMWRITE_PNG_COMPRESSION, 7])
        if not ok:
            raise OSError(f"Cannot encode {name}")
        output = f"assets/{name}.png"
        (HERE / output).write_bytes(encoded)
        provenance.append({
            "file": output, "sha256": hashlib.sha256(encoded).hexdigest(),
            "source_composite": f"assets/{original}.png",
            "source_composite_sha256": SOURCE_HASHES[original],
            "marker_ids": visible_ids, "target_marker_centers": target,
        })
    (HERE / "fiducial_registration_provenance.json").write_text(
        json.dumps({
            "license": "CC BY 4.0", "source_credit": "SOURCES.md",
            "camera_size": list(CAMERA_SIZE), "tray_size": list(OUTPUT_SIZE),
            "taught_marker_centers": TAUGHT_CORNERS, "cases": provenance,
        }, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )


def build_project():
    registry = make_registry()
    graph = Graph.load(HERE / "footprint_clearance.json", registry)

    def add(kind, block_id, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=block_id, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        replay = graph.blocks["replay"]
        replay.parameters["paths"] = [f"assets/{name}.png" for name, *_ in CASES]
        replay.name = "Replay the marked tray captures"
        replay.position = [0, 40]
        markers = add(
            "inspect.aruco_markers", "markers", "Locate the four taught marker IDs", [275, 40],
            required_ids=IDS, minimum_markers=4, draw_overlay=False,
        )
        markers.exposed_outputs = ["points", "report", "result_graphics"]
        add(
            "cv.rectify_quadrilateral", "rectify", "Restore the taught pocket grid", [550, 40],
            width=OUTPUT_SIZE[0], height=OUTPUT_SIZE[1], interpolation="cubic",
        )
        route = add(
            "flow.case", "marker_hold", "Route a missing or ambiguous marker set", [560, 325],
            path="value.passed", cases=[False],
        )
        route.exposed_inputs, route.exposed_outputs = ["value"], ["case_1"]
        hold = add(
            "inspect.final_judgment", "hold", "Hold the ticket without inspecting pockets",
            [845, 325], mode="fail",
        )
        hold.exposed_inputs, hold.exposed_outputs = ["value"], ["judgment"]
        tool = graph.blocks["tray_check"]
        tool.name, tool.position = "Inspect registered pockets", [830, 40]
        graph.blocks["judge"].position = [1130, 40]
        overlay = graph.blocks["overlay"]
        overlay.name, overlay.position = "Draw markers and pockets on the camera view", [1130, 355]
        overlay.exposed_inputs = ["image", "graphics_1", "graphics_2"]
        graph.blocks["review"].position = [1430, 355]
        graph.blocks["credits"].position = [0, 325]
        graph.blocks["credits"].description = (
            "Part photograph: T-LESS object 29, Hodaň et al., CC BY 4.0. The tray, markers "
            "and perspective change are generated. Replacing one required ID demonstrates "
            "a held inspection on a tray with all four parts present."
        )
        for wire in (
            ("replay", "image", "tray_check", "image"),
            ("tray_check", "image", "overlay", "image"),
            ("tray_check", "result_graphics", "overlay", "graphics_1"),
        ):
            graph.connections.remove(Connection(*wire))
        for wire in (
            ("replay", "image", "markers", "image"),
            ("replay", "image", "rectify", "image"),
            ("markers", "points", "rectify", "corners"),
            ("rectify", "image", "tray_check", "image"),
            ("markers", "report", "marker_hold", "value"),
            ("marker_hold", "case_1", "hold", "value"),
            ("replay", "image", "overlay", "image"),
            ("markers", "result_graphics", "overlay", "graphics_1"),
            ("tray_check", "result_graphics", "overlay", "graphics_2"),
        ):
            graph.connect(*wire)
        graph.example_note = ExampleNote(
            "Inspect tray orientation after registering the fixture",
            "The same pocket recipe runs after perspective rectification. A turned part fails "
            "orientation. An unexpected marker leaves four readings but withholds the tray check.",
        )
        validation = graph.validation_sets[0]
        validation.update(id="tray_fiducial_registration", name="Tray fiducial registration")
        del validation["judgment"]
        validation["cases"] = [
            {
                "id": name, "path": f"assets/{name}.png",
                "expectation": "must_fail" if reason else "must_pass",
                **({"preferred_fail_reason": reason} if reason else {}),
            }
            for name, *_, reason in CASES
        ]
        result = validate_graph(graph)
        if not result["valid"]:
            raise ValueError(result["issues"])
        graph.save(HERE / "fiducial_registration.json")
    finally:
        graph.close()


if __name__ == "__main__":
    build_images()
    build_project()
