"""Build the offline OBSENSOR display adaptation using public T-LESS crops."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "Simple Plugins/3d_locate/dev/real_tless/source"
ASSETS = HERE / "assets"
REVISION = "70bf1653b398b8da3103ae9642b9fddb4fa1881b"
FRAMES = ("000220", "000230")
CROP = (300, 120, 400, 300)
POINTS = [[50, 50], [73, 59], [207, 120]]
TITLE = "Replay measured color and depth with Jet"
PURPOSE = "Review recorded color frames, compare automatic and fixed Jet scales, and sample metric Z."


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_recording():
    ASSETS.mkdir(exist_ok=True)
    sources = json.loads((SOURCE / "provenance.json").read_text(encoding="utf-8"))
    x, y, width, height = CROP
    capture = "test_primesense/000001"
    camera = json.loads((SOURCE / capture / "scene_camera.json").read_text(encoding="utf-8"))
    scale_mm = camera[str(int(FRAMES[0]))]["depth_scale"]
    streams = {"color": [], "depth": []}
    records = {}
    for ordinal, key in enumerate(FRAMES):
        if camera[str(int(key))]["depth_scale"] != scale_mm:
            raise ValueError("The selected frames need a common depth scale")
        records[key] = {}
        for stream, folder in (("color", "rgb"), ("depth", "depth")):
            member = f"{capture}/{folder}/{key}.png"
            source = (SOURCE / member).read_bytes()
            digest = hashlib.sha256(source).hexdigest()
            if digest != sources["sha256"][member]:
                raise ValueError(f"Unexpected source hash for {member}")
            original = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_UNCHANGED)
            if original is None or original.shape[:2] != (540, 720):
                raise ValueError(f"Unexpected image geometry for {member}")
            crop = original[y:y + height, x:x + width]
            filename = f"{stream}_{key}.png"
            ok, png = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 7])
            if not ok:
                raise ValueError(f"Could not encode {filename}")
            (ASSETS / filename).write_bytes(png.tobytes())
            streams[stream].append({"timestamp_ns": ordinal, "path": filename})
            records[key][stream] = {
                "member": member, "source_sha256": digest, "asset": filename,
                "asset_sha256": hashlib.sha256(png).hexdigest(),
            }
            if stream == "depth":
                valid = crop > 0
                records[key]["valid_count"] = int(valid.sum())
                records[key]["depth_range_codes"] = [int(crop[valid].min()), int(crop.max())]
                records[key]["probe_codes"] = [int(crop[v, u]) for u, v in POINTS]
    write_json(
        ASSETS / "recording.json",
        {
            "format": "opencv_dataflow_rgbd_v1",
            "clock": "tless_scene_1_pair_order_only",
            "color_frame": "tless_primesense_scene1_rgb_crop",
            "depth_frame": "tless_primesense_scene1_depth_crop",
            "depth_m_per_sample": scale_mm * 0.001,
            **streams,
        },
    )
    write_json(
        HERE / "provenance.json",
        {
            "opencv_sample_revision": REVISION,
            "opencv_builder_version": cv2.__version__,
            "dataset": sources["dataset"],
            "dataset_revision": sources["revision"],
            "dataset_license": sources["license"],
            "crop_xywh": CROP,
            "depth_mm_per_sample": scale_mm,
            "probe_xy": POINTS,
            "frames": records,
        },
    )


def build():
    registry = builtin_registry()
    graph = Graph()
    graph.bind_project_dir(HERE)
    graph.example_note = ExampleNote(TITLE, PURPOSE)

    def add(kind, key, title, xy, *, inputs=(), outputs=(), description="", **parameters):
        block = registry.create(kind, block_id=key, parameters=parameters)
        block.name, block.position = title, list(xy)
        block.description = description
        block.exposed_inputs, block.exposed_outputs = list(inputs), list(outputs)
        graph.add(block)
        return block

    try:
        note = add(
            "layout.comment", "credit", "Purpose and image attribution", (0, -235),
            description=PURPOSE + " T-LESS scene 1 frames 220 and 230, Hodaň et al., CC BY 4.0. "
            "Offline adaptation of the OpenCV OBSENSOR tutorial (Apache-2.0).",
        )
        note.node_size = "large"
        add(
            "input.rgbd_recording", "source", "Replay two T-LESS color/depth pairs", (0, 30),
            outputs=("image", "depth", "info"), path="assets/recording.json",
            maximum_skew_ms=0.0, repeat="stop", display_max_m=1.0,
            description="Recorded pair order only. Each run emits the matching photo and metric Z.",
        ).preview_output = "image"
        add(
            "cv.colorize_scalar", "auto", "Jet with each frame’s valid range", (340, 100),
            inputs=("image",), outputs=("image", "range"), colormap="jet", range_mode="auto",
        )
        add(
            "cv.colorize_scalar", "fixed", "Jet with a fixed 0.65–1.00 m range", (340, 370),
            inputs=("image",), outputs=("image", "valid_mask", "range"),
            colormap="jet", range_mode="fixed", minimum=0.65, maximum=1.0,
        )
        add(
            "inspect.depth_sample", "samples", "Read three measured depth pixels", (340, 650),
            inputs=("depth",), outputs=("samples",), pixel_points=POINTS,
        )
        add(
            "cv.join_images", "compare", "Compare automatic and fixed depth", (690, 335),
            inputs=("image_a", "image_b"), outputs=("image",), gap=4, fill_value=28.0,
        )
        add(
            "cv.join_images", "review", "Color | Auto Jet | Fixed Jet", (1035, 100),
            inputs=("image_a", "image_b"), outputs=("image", "layout"), gap=4, fill_value=28.0,
        )
        add(
            "output.filmstrip_image", "filmstrip", "Use composite in the filmstrip", (1370, 100),
            inputs=("image",), outputs=("image",),
        )
        for wire in (
            ("source", "depth", "auto", "image"), ("source", "depth", "fixed", "image"),
            ("source", "depth", "samples", "depth"), ("auto", "image", "compare", "image_a"),
            ("fixed", "image", "compare", "image_b"), ("source", "image", "review", "image_a"),
            ("compare", "image", "review", "image_b"), ("review", "image", "filmstrip", "image"),
        ):
            graph.connect(*wire)
        graph.save(HERE / "project.json")
    finally:
        graph.close()


if __name__ == "__main__":
    write_recording()
    build()
