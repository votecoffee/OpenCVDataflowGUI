"""Generate the PCB color-zone example and replay controls from the pinned photos."""

import hashlib
import shutil
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.toolblocks import Binding, ParameterBinding, ToolBlock

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
PHOTOS = HERE.parents[1] / "assets" / "showcase"
PINS = {
    "visa-pcb2-0000.png": "f0bde89a9c4adc33c69d601e00f1ad4bd2de5d4b224c0f62c13cbe26875aa196",
    "visa-pcb2-0621.png": "13daf00298a1da4792230c28f011b37f5203d775837fab75afde514d07e5f248",
}
ZONES = [
    ("Right solder mask", [339, 103, 20, 13], 7.0),
    ("Center package", [211, 153, 26, 16], 8.0),
    ("Lower solder mask", [125, 204, 38, 13], 7.0),
]
CONTROLS = {
    **dict.fromkeys(PINS),
    "wrong_solder_mask.png": "color_zone_delta_e",
    "glare_lower_mask.png": "color_zone_insufficient_pixels",
}


def build_assets():
    ASSETS.mkdir(exist_ok=True)
    for name, digest in PINS.items():
        source = PHOTOS / name
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source photo for {name}")
        target = ASSETS / name
        if not target.is_file() or target.read_bytes() != source.read_bytes():
            shutil.copy2(source, target)

    held_out = cv2.imread(str(ASSETS / "visa-pcb2-0621.png"))
    if held_out is None:
        raise ValueError("Cannot read held-out PCB capture")
    tint, glare = held_out.copy(), held_out.copy()
    _, (x, y, width, height), _ = ZONES[0]
    # Preserve visible local texture while changing the observed material color.
    area = tint[y - 4 : y + height + 4, x - 4 : x + width + 4]
    amber = np.broadcast_to(np.uint8([36, 124, 178]), area.shape)
    area[:] = cv2.addWeighted(area, 0.40, amber, 0.60, 0)
    _, (x, y, width, height), _ = ZONES[2]
    glare[y : y + height, x : x + width // 2] = 255

    for name, image in (("wrong_solder_mask.png", tint), ("glare_lower_mask.png", glare)):
        if not cv2.imwrite(str(ASSETS / name), image):
            raise OSError(f"Cannot write {name}")


def teach(registry):
    image = cv2.imread(str(ASSETS / "visa-pcb2-0000.png"))
    meter = registry.create("inspect.measure_lab")
    recipe = []
    for name, rectangle, limit in ZONES:
        region = {
            "model": "image_region_v1",
            "image_size": [480, 320],
            "shape": "rectangle",
            "rectangle": rectangle,
        }
        measurement = meter.execute({"image": image, "region": region})
        if measurement is None:
            raise RuntimeError(meter.error)
        recipe.append(
            {
                "name": name,
                "rectangle": rectangle,
                "reference_lab": measurement.outputs["lab"],
                "maximum_delta_e": limit,
            }
        )
    return recipe


def add(graph, registry, type_id, block_id, title, position, **parameters):
    block = registry.create(type_id, block_id=block_id, parameters=parameters)
    block.name, block.position = title, list(position)
    return graph.add(block)


def make_toolblock(registry):
    graph = Graph()
    check = add(
        graph,
        registry,
        "inspect.verify_color_zones",
        "zones",
        "Inspect three material zones",
        (0, 0),
        zones=teach(registry),
        maximum_lightness=95.0,
        minimum_lightness=5.0,
        minimum_pixels=96,
        minimum_usable_fraction=0.8,
    )
    render = add(
        graph,
        registry,
        "cv.overlay_result_graphics",
        "overlay",
        "Compose zone outlines",
        (345, 0),
    )
    check.exposed_inputs = ["image", "mask", "region"]
    check.exposed_outputs = ["image", "report", "matched", "result_graphics"]
    graph.connect(check.id, "image", render.id, "image")
    graph.connect(check.id, "result_graphics", render.id, "graphics_1")
    block = ToolBlock(
        graph,
        {name: Binding(check.id, name) for name in check.exposed_inputs},
        {
            "report": Binding(check.id, "report"),
            "matched": Binding(check.id, "matched"),
            "overlay": Binding(render.id, "image"),
        },
        parameter_bindings={name: ParameterBinding(check.id, name) for name in check.defaults},
        block_id="material_check",
    )
    block.name = "Verify PCB material colors"
    block.position = [315, 15]
    block.description = "Compare local Lab color and check coverage in taught PCB rectangles."
    block.preview_output = "overlay"
    return block


def main():
    build_assets()
    registry, graph = make_registry(), Graph()
    graph.bind_project_dir(HERE)
    source = add(
        graph,
        registry,
        "input.file",
        "replay",
        "Replay PCB captures and controls",
        (0, 15),
        path_base="project",
        source_mode="files",
        paths=[f"assets/{name}" for name in CONTROLS],
    )
    check = graph.add(make_toolblock(registry))
    final = add(
        graph,
        registry,
        "inspect.final_judgment",
        "judge",
        "Final PCB color judgment",
        (650, 15),
    )
    preview = add(
        graph,
        registry,
        "output.filmstrip_image",
        "review",
        "Show inspected zones",
        (650, 200),
    )
    note = add(
        graph,
        registry,
        "layout.comment",
        "credit",
        "VisA PCB2 captures",
        (0, 265),
    )
    note.node_size = "large"
    note.description = (
        "VisA (Zou, Jeong, Pemula, Zhang and Dabeer), ECCV 2022, CC BY 4.0. "
        "Two original PCB photographs and two explicitly edited controls. See SOURCES.md."
    )
    graph.connect(source.id, "image", check.id, "image")
    graph.connect(check.id, "report", final.id, "value")
    graph.connect(check.id, "overlay", preview.id, "image")
    graph.validation_sets = [
        {
            "id": "pcb_color_controls",
            "name": "PCB material color controls",
            "source": source.id,
            "judgment": final.id,
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {
                    "id": Path(name).stem,
                    "path": f"assets/{name}",
                    "expectation": "must_fail" if failure else "must_pass",
                    **({"preferred_fail_reason": failure} if failure else {}),
                }
                for name, failure in CONTROLS.items()
            ],
        }
    ]
    graph.save(HERE / "pcb_color_inspection.json")
    (HERE / "toolblocks").mkdir(exist_ok=True)
    check.export(HERE / "toolblocks" / "pcb_color_inspection.toolblock.json")


if __name__ == "__main__":
    main()
