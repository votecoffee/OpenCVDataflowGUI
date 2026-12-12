"""Regenerate the calibrated bead controls and portable ToolBlock."""

import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.toolblocks import Binding, ParameterBinding, ToolBlock

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
PHOTO = (
    HERE.parents[1]
    / "Simple Plugins"
    / "path_width"
    / "weld_bead"
    / "assets"
    / "20230930_21h03m42s_B11_1.png"
)
PHOTO_SHA256 = "a99ee393638d553ac73770c1fdf2bec55e993f48ca49e63b476845b9528ea52c"
SIZE = (400, 300)
CAMERA_SIZE = (460, 355)
CENTER = (200, 150)
RADIUS = 88
STEP = 0.2
LENGTH = "strip_defect_length_above_maximum"
COUNT = "strip_defect_count_above_maximum"
CASES = {
    "01_nominal": None,
    "02_short_narrow": None,
    "03_long_narrow": LENGTH,
    "04_seam_gap": COUNT,
    "05_unobserved": COUNT,
    "06_wide": COUNT,
}


def write_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    path.write_bytes(encoded.tobytes())


def camera_geometry():
    width, height = SIZE
    working_quad = np.float32([(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)])
    image_quad = np.float32([(24, 22), (418, 38), (438, 319), (41, 337)])
    plane_to_image = cv2.getPerspectiveTransform(working_quad, image_quad)
    profile = {
        "model": "planar_homography_v1",
        "image_size": list(CAMERA_SIZE),
        "pixel_to_physical": (np.diag([STEP, STEP, 1]) @ np.linalg.inv(plane_to_image)).tolist(),
        "origin_pixel": image_quad[0].tolist(),
        "units": "mm",
        "rms_error": 0.0,
    }
    (ASSETS / "workplane.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    return plane_to_image


def build_images():
    ASSETS.mkdir(exist_ok=True)
    transform = camera_geometry()
    source_bytes = PHOTO.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != PHOTO_SHA256:
        raise ValueError("The reference metal photograph has changed")
    shutil.copyfile(PHOTO.parent.parent / "LICENSE-data.txt", HERE / "LICENSE-data.txt")
    photo = cv2.imdecode(np.frombuffer(source_bytes, np.uint8), cv2.IMREAD_COLOR)
    texture = cv2.resize(photo[246:431, 24:420], SIZE)
    background = np.rint(35 + 0.32 * texture).astype(np.uint8)
    y, x = np.indices(background.shape[:2])
    dx, dy = x - CENTER[0], y - CENTER[1]
    angle = np.degrees(np.arctan2(dy, dx)) % 360
    radial_offset = np.hypot(dx, dy) - RADIUS
    absolute_offset = np.abs(radial_offset)
    # Keep the highlight above the fixed production-style threshold.
    shade = np.maximum(198, np.rint(237 - 4 * absolute_offset))
    bead = np.stack([shade - 18, shade - 8, shade], axis=-1).astype(np.uint8)
    for name in CASES:
        half_width = np.full(angle.shape, 6.0)
        alpha = np.full(angle.shape, 255, np.uint8)
        if name == "02_short_narrow":
            half_width[(93 <= angle) & (angle < 97)] = 2.5
        elif name == "03_long_narrow":
            half_width[(72 <= angle) & (angle < 120)] = 2.5
        elif name == "04_seam_gap":
            half_width[(angle < 8) | (angle >= 352)] = -1
        elif name == "05_unobserved":
            alpha[(206 <= angle) & (angle < 224) & (absolute_offset < 22)] = 0
        elif name == "06_wide":
            half_width[(141 <= angle) & (angle < 163)] = 9.5

        opacity = np.clip(half_width - absolute_offset + 0.5, 0.0, 1.0)[..., None]
        plane = np.rint(opacity * bead + (1 - opacity) * background).astype(np.uint8)
        camera = cv2.warpPerspective(plane, transform, CAMERA_SIZE)
        camera_alpha = cv2.warpPerspective(alpha, transform, CAMERA_SIZE, flags=cv2.INTER_NEAREST)
        write_png(ASSETS / f"{name}.png", np.dstack((camera, camera_alpha)))


def add(graph, registry, kind, id_, name, position, **parameters):
    block = graph.add(registry.create(kind, block_id=id_, parameters=parameters))
    block.name, block.position = name, list(position)
    return block


def build_tool(registry):
    graph = Graph()
    angle = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    path = np.column_stack((np.cos(angle), np.sin(angle))) * RADIUS + CENTER
    rectify = add(
        graph,
        registry,
        "calibration.rectify_workplane",
        "workplane",
        "Rectify the bead plane",
        (0, 60),
        width=SIZE[0],
        height=SIZE[1],
        units_per_pixel=STEP,
        registration="fixed_grid",
    )
    strip = add(
        graph,
        registry,
        "cv.unwrap_path_strip",
        "strip",
        "Straighten the closed bead",
        (300, 60),
        vertices=path.round(5).tolist(),
        closed=True,
        half_width=18.0,
        cross_samples=37,
    )
    threshold = add(
        graph,
        registry,
        "cv.threshold",
        "threshold",
        "Segment bright bead material",
        (640, 5),
        value=150.0,
    )
    threshold.exposed_inputs = ["image"]
    width = add(
        graph,
        registry,
        "inspect.strip_width",
        "width",
        "Measure bead width",
        (960, 45),
        minimum_width=1.8,
        maximum_width=3.2,
        enforce_limits=False,
    )
    group = add(
        graph,
        registry,
        "inspect.strip_defects",
        "defects",
        "Group continuous defects",
        (1270, 75),
    )
    judge = add(
        graph,
        registry,
        "inspect.judge_strip_defects",
        "judge",
        "Apply bead defect limits",
        (1590, 55),
        length_units="mm",
        limits={"narrow": {"max_count": 1, "max_length": 2.0}},
    )
    annotate = add(
        graph,
        registry,
        "inspect.map_strip_graphics",
        "annotate",
        "Map defects to the workplane",
        (1590, 355),
    )
    review = add(
        graph,
        registry,
        "cv.overlay_result_graphics",
        "review",
        "Overlay path and defects",
        (1920, 265),
    )
    strip.exposed_outputs = ["image", "valid_mask", "map_x", "map_y", "sampling", "result_graphics"]
    group.exposed_outputs.append("result_graphics")
    annotate.exposed_outputs.append("result_graphics")
    for wire in (
        (rectify.id, "image", strip.id, "image"),
        (rectify.id, "valid_mask", strip.id, "mask"),
        (rectify.id, "scale", strip.id, "scale"),
        (strip.id, "image", threshold.id, "image"),
        (strip.id, "valid_mask", width.id, "mask"),
        (strip.id, "sampling", width.id, "sampling"),
        (threshold.id, "image", width.id, "image"),
        (width.id, "profile", group.id, "profile"),
        (strip.id, "sampling", group.id, "sampling"),
        (group.id, "inspection_report", judge.id, "inspection_report"),
        (rectify.id, "image", annotate.id, "image"),
        (strip.id, "map_x", annotate.id, "map_x"),
        (strip.id, "map_y", annotate.id, "map_y"),
        (strip.id, "sampling", annotate.id, "sampling"),
        (group.id, "result_graphics", annotate.id, "graphics"),
        (rectify.id, "image", review.id, "image"),
        (strip.id, "result_graphics", review.id, "graphics_1"),
        (annotate.id, "result_graphics", review.id, "graphics_2"),
    ):
        graph.connect(*wire)

    tool = ToolBlock(
        graph,
        {name: Binding(rectify.id, name) for name in ("image", "mask", "mapping")},
        {
            "summary": Binding(judge.id, "summary"),
            "measurements": Binding(width.id, "measurements"),
            "defects": Binding(group.id, "inspection_report"),
            "overlay": Binding(review.id, "image"),
        },
        parameter_bindings={
            "path": ParameterBinding(strip.id, "vertices"),
            "closed": ParameterBinding(strip.id, "closed"),
            "threshold": ParameterBinding(threshold.id, "value"),
            "minimum_width": ParameterBinding(width.id, "minimum_width"),
            "maximum_width": ParameterBinding(width.id, "maximum_width"),
            "defect_limits": ParameterBinding(judge.id, "limits"),
        },
        block_id="bead",
    )
    tool.name = "Inspect the calibrated bead"
    tool.description = "Measure and group path defects in millimeters, with mapped review graphics."
    tool.preview_output = "overlay"
    tool.position = [620, 90]
    return tool


def build_project(registry):
    graph = Graph()
    graph.bind_project_dir(HERE)
    source = add(
        graph,
        registry,
        "input.file",
        "replay",
        "Replay the six bead controls",
        (0, 60),
        source_mode="files",
        path_base="project",
        color_format="unchanged",
        paths=[f"assets/{name}.png" for name in CASES],
    )
    source.exposed_outputs = ["image"]
    validity = add(
        graph,
        registry,
        "cv.split_alpha_channels",
        "availability",
        "Read observed-pixel mask",
        (300, 250),
    )
    validity.exposed_outputs = ["alpha"]
    calibration = add(
        graph,
        registry,
        "input.calibration",
        "calibration",
        "Load the fixed workplane",
        (295, -100),
        path_base="project",
        path="assets/workplane.json",
    )
    tool = graph.add(build_tool(registry))
    final = add(
        graph,
        registry,
        "inspect.final_judgment",
        "final",
        "Final bead judgment",
        (975, 10),
    )
    final.exposed_inputs, final.exposed_outputs = ["value"], ["judgment"]
    review = add(
        graph,
        registry,
        "output.filmstrip_image",
        "review",
        "Show the workplane review",
        (975, 210),
    )
    note = add(
        graph, registry, "layout.comment", "sources", "Bead controls and image source", (0, 280)
    )
    note.description = (
        "Generated bead geometry on a re-toned metal crop from Hyun Soo Kim's Weld bead images "
        "and masks (MIT). The perspective model and scale are generated. See SOURCES.md."
    )
    note.node_size = "large"
    for wire in (
        (source.id, "image", validity.id, "image"),
        (source.id, "image", tool.id, "image"),
        (validity.id, "alpha", tool.id, "mask"),
        (calibration.id, "profile", tool.id, "mapping"),
        (tool.id, "summary", final.id, "value"),
        (tool.id, "overlay", review.id, "image"),
    ):
        graph.connect(*wire)
    graph.validation_sets = [
        {
            "id": "curved_bead_controls",
            "name": "Calibrated curved bead controls",
            "source": source.id,
            "judgment": final.id,
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {
                    "id": name,
                    "path": f"assets/{name}.png",
                    "expectation": "must_fail" if error else "must_pass",
                    **({"preferred_fail_reason": error} if error else {}),
                }
                for name, error in CASES.items()
            ],
        }
    ]
    graph.save(HERE / "curved_bead_inspection.json")
    (HERE / "toolblocks").mkdir(exist_ok=True)
    tool.export(HERE / "toolblocks" / "curved_bead_inspection.toolblock.json")


def main():
    build_images()
    build_project(make_registry())


if __name__ == "__main__":
    main()
