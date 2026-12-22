"""Build the attributed conveyor replay and its importable ToolBlock."""

from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.toolblocks import Binding, ParameterBinding, ToolBlock

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
TRAY_ASSETS = HERE.parent / "tray_orientation" / "assets"

UPSTREAM = (138, 130, 0)
DOWNSTREAM = (363, 286, 5)
# Each case supplies the ground-truth centers/angles, obstacle origin, and pick expectation.
CASES = {
    "01_downstream": ((UPSTREAM, DOWNSTREAM), None, True),
    "02_obstacle": ((UPSTREAM, DOWNSTREAM), (405, 282), True),
    "03_angle": ((UPSTREAM, (363, 286, 35)), None, True),
    "04_neighbors": ((UPSTREAM, (317, 280, 0), (399, 285, 0)), None, True),
    "05_no_pick": ((UPSTREAM, (363, 286, 35)), (179, 132), False),
    "06_empty": ((), None, False),
}


def write_png(path, image):
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    path.write_bytes(buffer.tobytes())


def read_image(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)


def build_images():
    ASSETS.mkdir(exist_ok=True)
    cutout = read_image(TRAY_ASSETS / "part.png").astype(np.float32)
    cutout[..., 3:] /= 255
    cutout[..., :3] *= cutout[..., 3:]
    part = np.zeros((111, 111, 4), np.float32)
    part[20:91, 22:89] = cv2.resize(cutout, (67, 71), interpolation=cv2.INTER_AREA)
    for name, (parts, obstacle, _) in CASES.items():
        # +Y is downstream. The low-contrast lines are belt edges, not masks.
        image = np.full((405, 500, 3), (36, 34, 32), np.uint8)
        for x in (40, 460):
            cv2.line(image, (x, 0), (x, 404), (54, 52, 50), 2)
        for x, y, angle in parts:
            matrix = cv2.getRotationMatrix2D((55, 55), angle, 1)
            rotated = cv2.warpAffine(part, matrix, (111, 111))
            pixels = image[y - 55 : y + 56, x - 55 : x + 56]
            pixels[:] = np.rint(rotated[..., :3] + pixels * (1 - rotated[..., 3:]))
        if obstacle is not None:
            x, y = obstacle
            cv2.rectangle(image, (x, y), (x + 7, y + 12), (235, 45, 35), -1)
        write_png(ASSETS / f"{name}.png", image)
    reference = (TRAY_ASSETS / "reference.png").read_bytes()
    (ASSETS / "reference.png").write_bytes(reference)
    return read_image(ASSETS / "reference.png")


def add(graph, registry, type_id, block_id, name, position, **parameters):
    block = graph.add(registry.create(type_id, block_id=block_id, parameters=parameters))
    block.name = name
    block.position = list(position)
    return block


def pick_toolblock(registry, reference, *, with_occlusion=False):
    graph = Graph()
    route = add(graph, registry, "flow.split", "route", "Share ticketed image", (0, 130))
    route.exposed_outputs = ["branch_1", "branch_2"]
    matcher = add(
        graph,
        registry,
        "pattern.match_shape",
        "locate",
        "Locate housings",
        (295, -20),
        rotation_min=-180.0,
        rotation_max=175.0,
        rotation_step=5.0,
        min_score=0.86,
        min_coverage=0.9,
        max_matches=16,
    )
    matcher.exposed_inputs = ["image"]
    matcher.exposed_outputs = ["matches"]
    matcher.train({"image": reference})
    select = add(
        graph,
        registry,
        "inspect.select_pick",
        "select",
        "Test and rank candidates",
        (590, 130),
        footprint=[-35.0, -37.0, 70.0, 74.0],
        clearance=14.0,
        angle_period="180",
        angle_tolerance=12.0,
        min_score=0.88,
        require_occupancy=True,
    )
    graph.connect(route.id, "branch_1", matcher.id, "image")
    graph.connect(route.id, "branch_2", select.id, "image")
    graph.connect(matcher.id, "matches", select.id, "matches")
    inputs = {
        "image": Binding(route.id, "value"),
        "occupancy": Binding(select.id, "occupancy"),
        "region": Binding(select.id, "region"),
    }
    hidden_parameters = {"draw_overlay"}
    if with_occlusion:
        inputs["occlusion"] = Binding(select.id, "occlusion")
    else:
        hidden_parameters.update(("require_occlusion_mask", "maximum_occluded_fraction"))
    tool = ToolBlock(
        graph,
        inputs,
        {
            name: Binding(select.id, name)
            for name in ("pose", "selected", "candidates", "count", "overlay")
        },
        parameter_bindings={
            name: ParameterBinding(select.id, name)
            for name in select.defaults
            if name not in hidden_parameters
        },
        block_id="conveyor_pick",
    )
    tool.name = "Find and select a conveyor pick"
    tool.description = (
        "Locate housings and rank only candidates that meet the angle and clearance limits."
    )
    tool.position = [620, 30]
    tool.preview_output = "overlay"
    tool.exposed_inputs = ["image", "occupancy"]
    if with_occlusion:
        tool.exposed_inputs.append("occlusion")
    return tool


def main():
    graph, registry = Graph(), make_registry()
    graph.bind_project_dir(HERE)
    source = add(
        graph,
        registry,
        "input.file",
        "replay",
        "Replay six conveyor controls",
        (0, 30),
        source_mode="files",
        path_base="project",
        paths=[f"assets/{name}.png" for name in CASES],
    )
    source.exposed_outputs = ["image"]
    mask = add(
        graph,
        registry,
        "cv.in_range",
        "obstacles",
        "Mask blue obstacles",
        (310, 255),
        lower=[140, 0, 0],
        upper=[255, 95, 95],
    )
    mask.exposed_inputs = ["image"]
    tool = graph.add(pick_toolblock(registry, build_images()))
    judge = add(
        graph, registry, "inspect.final_judgment", "judge", "Final pick decision", (940, 30)
    )
    judge.exposed_inputs = ["value"]
    judge.exposed_outputs = ["judgment"]
    filmstrip = add(
        graph,
        registry,
        "output.filmstrip_image",
        "review",
        "Show clearance in filmstrip",
        (940, 255),
    )
    note = add(graph, registry, "layout.comment", "credits", "Conveyor controls", (0, 295))
    note.description = (
        "Composited conveyor images use a real T-LESS part photo, object 29 "
        "(Hodaň et al., CC BY 4.0). See SOURCES.md. +Y is downstream. "
        "Run All to review the available picks and the two no-pick cases."
    )
    note.node_size = "large"
    graph.connect(source.id, "image", mask.id, "image")
    graph.connect(source.id, "image", tool.id, "image")
    graph.connect(mask.id, "image", tool.id, "occupancy")
    graph.connect(tool.id, "candidates", judge.id, "value")
    graph.connect(tool.id, "overlay", filmstrip.id, "image")
    graph.validation_sets = [
        {
            "id": "conveyor_controls",
            "name": "Conveyor pick controls",
            "source": source.id,
            "judgment": judge.id,
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {
                    "id": name,
                    "path": f"assets/{name}.png",
                    "expectation": "must_pass" if pick else "must_fail",
                    **({} if pick else {"preferred_fail_reason": "no_pick_candidate"}),
                }
                for name, (_, _, pick) in CASES.items()
            ],
        }
    ]
    (HERE / "toolblocks").mkdir(exist_ok=True)
    tool.export(HERE / "toolblocks" / "conveyor_pick.toolblock.json")
    graph.save(HERE / "project.json")


if __name__ == "__main__":
    main()
