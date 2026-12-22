"""Regenerate the tray controls and portable ToolBlock from the licensed part crop."""

from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.toolblocks import Binding, ParameterBinding, ToolBlock

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
CENTERS = ((130, 107), (370, 107), (130, 296), (370, 296))
NOMINAL = (0, 90, 0, 90)
CASES = {
    "01_pass": (5, 85, -175, -95),
    "02_wrong_angle": (5, 85, 30, -95),
    "03_missing": (5, 85, -175, None),
    "04_outside": (5, 85, -175, -95),
}


def write_png(path, image):
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    path.write_bytes(buffer.tobytes())


def stamp(part, image, center, angle):
    # Warp the premultiplied colors and opacity together to keep antialiased edges.
    transform = cv2.getRotationMatrix2D((55, 55), angle, 1)
    rotated = cv2.warpAffine(part, transform, (111, 111))
    x, y = center
    pixels = image[y - 55 : y + 56, x - 55 : x + 56]
    pixels[:] = np.rint(rotated[..., :3] + pixels * (1 - rotated[..., 3:]))


def part_cutout():
    crop = cv2.imdecode(np.frombuffer((ASSETS / "part.png").read_bytes(), np.uint8), -1)
    color = crop.astype(np.float32)
    color[..., 3:] /= 255
    color[..., :3] *= color[..., 3:]
    part = np.zeros((111, 111, 4), np.float32)
    part[20:91, 22:89] = cv2.resize(color, (67, 71), interpolation=cv2.INTER_AREA)
    return part


def render_tray(part, angles, locations=CENTERS):
    image = np.full((405, 500, 3), (30, 28, 26), np.uint8)
    cv2.rectangle(image, (32, 32), (467, 372), (36, 34, 32), -1)
    for (x, y), (cx, cy), angle in zip(CENTERS, locations, angles, strict=True):
        cv2.rectangle(image, (x - 57, y - 57), (x + 57, y + 57), (41, 39, 37), 1)
        if angle is not None:
            stamp(part, image, (cx, cy), angle)
    return image


def build_images():
    part = part_cutout()
    reference = np.full((111, 111, 3), (37, 35, 33), np.uint8)
    stamp(part, reference, (55, 55), 0)
    write_png(ASSETS / "reference.png", reference)

    for name, angles in CASES.items():
        image = render_tray(part, angles)
        if name == "04_outside":
            stamp(part, image, (250, 201), 0)
        write_png(ASSETS / f"{name}.png", image)
    return reference


def add(graph, registry, type_id, block_id, name, position, **parameters):
    block = graph.add(registry.create(type_id, block_id=block_id, parameters=parameters))
    block.name = name
    block.position = list(position)
    return block


def build_toolblock(registry, reference):
    graph = Graph()
    route = add(graph, registry, "flow.split", "route", "Share the source image", (0, 90))
    route.exposed_outputs = ["branch_1", "branch_2"]
    matcher = add(
        graph,
        registry,
        "pattern.match_shape",
        "matcher",
        "Locate the housings",
        (305, -35),
        rotation_min=-180.0,
        rotation_max=175.0,
        rotation_step=5.0,
        min_score=0.87,
        min_coverage=0.9,
        max_matches=10,
    )
    matcher.exposed_inputs = ["image"]
    matcher.exposed_outputs = ["matches"]
    matcher.train({"image": reference})
    slots = [
        {
            "id": f"{'AB'[i // 2]}{i % 2 + 1}",
            "bounds": [x - 57, y - 57, 115, 115],
            "expected_angle": angle,
        }
        for i, ((x, y), angle) in enumerate(zip(CENTERS, NOMINAL, strict=True))
    ]
    check = add(
        graph,
        registry,
        "inspect.verify_fixture_poses",
        "check",
        "Check slots and orientation",
        (610, 90),
        slots=slots,
        angle_period="180",
        angle_tolerance=8.0,
    )
    graph.connect(route.id, "branch_1", matcher.id, "image")
    graph.connect(route.id, "branch_2", check.id, "image")
    graph.connect(matcher.id, "matches", check.id, "matches")
    tool = ToolBlock(
        graph,
        {"image": Binding(route.id, "value")},
        {"image": Binding(check.id, "image"), "report": Binding(check.id, "report")},
        parameter_bindings={
            **{
                name: ParameterBinding(check.id, name)
                for name in (
                    "slots", "angle_period", "angle_tolerance", "footprint", "minimum_clearance",
                )
            },
            "min_score": ParameterBinding(matcher.id, "min_score"),
        },
        block_id="tray_check",
    )
    tool.name = "Inspect tray orientation"
    tool.preview_output = "image"
    tool.description = (
        "Locate trained housings and check each fixture pocket against its pose recipe."
    )
    tool.position = [320, 30]
    return tool


def validation_set(source, judge):
    failure_codes = {
        "02_wrong_angle": "fixture.angle_out_of_range",
        "03_missing": "fixture.missing_part",
        "04_outside": "fixture.unexpected_part",
    }
    return {
        "id": "tray_controls",
        "name": "Tray orientation controls",
        "source": source.id,
        "judgment": judge.id,
        "state_mode": "isolated",
        "allow_outputs": False,
        "cases": [
            {
                "id": name,
                "path": f"assets/{name}.png",
                "expectation": "must_fail" if name in failure_codes else "must_pass",
                **({"preferred_fail_reason": failure_codes[name]} if name in failure_codes else {}),
            }
            for name in CASES
        ],
    }


def main():
    graph, registry = Graph(), make_registry()
    graph.bind_project_dir(HERE)
    source = add(
        graph,
        registry,
        "input.file",
        "replay",
        "Replay four tray controls",
        (0, 30),
        source_mode="files",
        path_base="project",
        paths=[f"assets/{name}.png" for name in CASES],
    )
    source.exposed_outputs = ["image"]
    tool = graph.add(build_toolblock(registry, build_images()))
    judge = add(
        graph, registry, "inspect.final_judgment", "judge", "Final tray decision", (655, 30)
    )
    judge.exposed_inputs = ["value"]
    judge.exposed_outputs = ["judgment"]
    note = add(graph, registry, "layout.comment", "credits", "Photograph and controls", (0, 290))
    note.description = (
        "Composited trays from a T-LESS PrimeSense photograph, object 29 (Hodaň et al., "
        "CC BY 4.0). Open SOURCES.md for the capture and license. Run All to review a pass, "
        "a turned part, an empty pocket and a part outside all pockets."
    )
    note.node_size = "large"
    graph.connect(source.id, "image", tool.id, "image")
    graph.connect(tool.id, "report", judge.id, "value")
    (HERE / "toolblocks").mkdir(exist_ok=True)
    tool.export(HERE / "toolblocks" / "tray_orientation.toolblock.json")
    graph.validation_sets = [validation_set(source, judge)]
    graph.save(HERE / "project.json")


if __name__ == "__main__":
    main()
