"""Build a real-photo Code 128 preflight and controlled imaging failures."""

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
SOURCE = HERE.parent / "shipping_label_barcodes" / "assets"
PHOTO_HASHES = {
    "IMG_8745.jpg": "b3978a7bc56d42d4f24cde0261d8b9a359b2be62021cf5bbb8ffff32b0c9b8a6",
    "IMG_8747.jpg": "072a67fbebce3d0bf9e8d2f77434e0a3134fe196b14f123c3a195d2694a6ee2f",
}
CASES = {
    "01_clear_photo.jpg": None,
    "02_small_routing_code.jpg": "code_preflight_resolution",
    "03_low_contrast.png": "code_preflight_contrast",
    "04_clipped_quiet_zone.png": "code_preflight_quiet_zone",
    "05_no_symbol.png": "code_preflight_no_symbol",
}


def write_png(path, image):
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Cannot encode {path}")
    path.write_bytes(data.tobytes())


def build_assets():
    ASSETS.mkdir(exist_ok=True)
    for source, name in zip(PHOTO_HASHES, list(CASES)[:2], strict=True):
        path = SOURCE / source
        if hashlib.sha256(path.read_bytes()).hexdigest() != PHOTO_HASHES[source]:
            raise ValueError(f"Source photo differs from the reviewed example: {source}")
        shutil.copyfile(path, ASSETS / name)
    image = cv2.imdecode(np.frombuffer((ASSETS / "01_clear_photo.jpg").read_bytes(), np.uint8), -1)
    band = image[505:1080, 170:1250]
    low_contrast = np.rint(band.astype(np.float32) * 0.26 + 90).astype(np.uint8)
    write_png(ASSETS / "03_low_contrast.png", low_contrast)
    write_png(ASSETS / "04_clipped_quiet_zone.png", image[850:1072, 241:1220])
    write_png(ASSETS / "05_no_symbol.png", np.full((222, 979, 3), 235, np.uint8))


def add(graph, registry, kind, id_, title, position, **parameters):
    block = graph.add(registry.create(kind, block_id=id_, parameters=parameters))
    block.name, block.position = title, list(position)
    return block


def build_tool(registry):
    graph = Graph()
    route = add(graph, registry, "flow.split", "route", "Share ticketed camera image", (0, 90))
    route.exposed_outputs = ["branch_1", "branch_2"]
    read = add(
        graph,
        registry,
        "inspect.read_zxing",
        "decode",
        "Decode Code 128",
        (305, -30),
        format="Code128",
        draw_overlay=False,
    )
    read.exposed_inputs = ["image"]
    read.exposed_outputs = ["codes", "count"]
    check = add(
        graph,
        registry,
        "inspect.code128_preflight",
        "check",
        "Measure image quality",
        (615, 90),
    )
    graph.connect(route.id, "branch_1", read.id, "image")
    graph.connect(route.id, "branch_2", check.id, "image")
    graph.connect(read.id, "codes", check.id, "codes")
    tool = ToolBlock(
        graph,
        {"image": Binding(route.id, "value")},
        {
            "report": Binding(check.id, "report"),
            "overlay": Binding(check.id, "overlay"),
            "codes": Binding(read.id, "codes"),
            "decoded_count": Binding(read.id, "count"),
        },
        parameter_bindings={
            **{
                name: ParameterBinding(check.id, name)
                for name in check.defaults
                if name != "draw_overlay"
            },
            "minimum_reads": ParameterBinding(read.id, "minimum_reads"),
        },
        block_id="preflight",
    )
    tool.name = "Decode and check Code 128"
    tool.description = "Decode the symbol, then check image contrast, sampling and printed margins."
    tool.preview_output = "overlay"
    tool.position = [335, 40]
    return tool


def main():
    build_assets()
    graph, registry = Graph(), make_registry()
    graph.bind_project_dir(HERE)
    source = add(
        graph,
        registry,
        "input.file",
        "replay",
        "Replay Code 128 controls",
        (0, 40),
        path_base="project",
        source_mode="files",
        paths=[f"assets/{name}" for name in CASES],
    )
    source.exposed_outputs = ["image"]
    tool = graph.add(build_tool(registry))
    judge = add(
        graph,
        registry,
        "inspect.final_judgment",
        "judge",
        "Final label judgment",
        (690, 35),
    )
    judge.exposed_inputs, judge.exposed_outputs = ["value"], ["judgment"]
    overlay = add(
        graph,
        registry,
        "output.filmstrip_image",
        "review",
        "Show label review",
        (690, 225),
    )
    note = add(
        graph, registry, "layout.comment", "credits", "Dynamsoft label photographs", (0, 270)
    )
    note.description = (
        "UPS Synthetic Shipping Label Dataset, creator G (Dynamsoft), CC BY 4.0. "
        "Two captures and three controlled replay inputs. See SOURCES.md for the image changes."
    )
    note.node_size = "large"
    graph.connect(source.id, "image", tool.id, "image")
    graph.connect(tool.id, "report", judge.id, "value")
    graph.connect(tool.id, "overlay", overlay.id, "image")
    graph.validation_sets = [
        {
            "id": "code128_preflight_controls",
            "name": "Code 128 preflight controls",
            "source": source.id,
            "judgment": judge.id,
            "state_mode": "isolated",
            "allow_outputs": False,
            "cases": [
                {
                    "id": Path(name).stem,
                    "path": f"assets/{name}",
                    "expectation": "must_fail" if reason else "must_pass",
                    **({"preferred_fail_reason": reason} if reason else {}),
                }
                for name, reason in CASES.items()
            ],
        }
    ]
    graph.save(HERE / "code128_preflight.json")
    (HERE / "toolblocks").mkdir(exist_ok=True)
    tool.export(HERE / "toolblocks/code128_preflight.toolblock.json")


if __name__ == "__main__":
    main()
