"""Build support-plane review projects from the bundled WISDOM frame 140."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "Simple Plugins/bin_picking/wisdom_clutter"
ASSETS = HERE / "assets"
CROP = (220, 70, 600, 480)
DEPTH_M_PER_CODE = 0.00005
FRAME = "140"
PURPOSE = "Fit visible tote floor and check the held-out floor patch and observed parts."


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, item):
    path.write_text(json.dumps(item, indent=2) + "\n", encoding="utf-8", newline="\n")


def prepare():
    ASSETS.mkdir(exist_ok=True)
    x, y, width, height = CROP
    source_sha = {}
    asset_sha = {}

    def read(member):
        data = (SOURCE / "assets" / member).read_bytes()
        source_sha[member] = digest(data)
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.shape[:2] != (772, 1032):
            raise ValueError(f"Unexpected WISDOM grid in {member}")
        return image[y:y + height, x:x + width]

    color, depth, instances = (
        read(f"sampling/frame{FRAME}_{kind}.png") for kind in ("color", "depth", "labels")
    )
    fit = read(f"floor/frame{FRAME}_witness_one.png") != 0
    support = read(f"floor/frame{FRAME}_witness_two.png") != 0
    heldout = support & ~fit & (instances == 0) & (depth > 0)
    objects = (instances > 0) & (depth > 0)
    if np.any(fit & objects) or not heldout.any() or not objects.any():
        raise ValueError("The prepared fit and scoring witnesses must be separate")
    reference = np.full(depth.shape, 255, np.uint8)
    reference[heldout] = 0
    reference[objects] = 1
    for name, image in {
        "color": color, "depth": depth, "fit": fit.astype(np.uint8) * 255,
        "validation_labels": reference,
    }.items():
        ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 7])
        if not ok:
            raise ValueError(f"Could not encode {name}")
        path = ASSETS / f"{name}.png"
        data = png.tobytes()
        path.write_bytes(data)
        asset_sha[path.name] = digest(data)
    source_identity = json.loads(
        (SOURCE / "sampling-source-identity.json").read_text(encoding="utf-8")
    )
    write_json(
        HERE / "provenance.json",
        {
            "dataset": source_identity["dataset"], "license": source_identity["license"],
            "frame": int(FRAME), "crop_xywh": CROP,
            "depth_m_per_code": DEPTH_M_PER_CODE,
            "original_camera_matrix": [[1105, 0, 511.5], [0, 1105, 384], [0, 0, 1]],
            "crop_camera_matrix": [[1105, 0, 511.5 - x], [0, 1105, 384 - y], [0, 0, 1]],
            "archive_sha256": source_identity["original_archive_sha256"],
            "publisher_members": {
                k: v for k, v in source_identity["original_members"].items()
                if "000140" in k or k == "camera_intrinsics.intr"
            },
            "parent_png_sha256": source_sha, "cropped_png_sha256": asset_sha,
            "fit_pixels": int(fit.sum()), "heldout_floor_pixels": int(heldout.sum()),
            "annotated_object_pixels": int(objects.sum()),
        },
    )


def build(strict=False):
    registry = builtin_registry()
    graph = Graph()
    graph.bind_project_dir(HERE)
    title = "Hold a support fit under a stricter limit" if strict else "Separate a real tote floor and parts"
    graph.example_note = ExampleNote(title, PURPOSE)
    x, y, width, height = CROP

    def add(kind, key, title, xy, *, inputs=(), outputs=(), details="", **parameters):
        node = registry.create(kind, block_id=key, parameters=parameters)
        node.name, node.position = title, list(xy)
        node.description = details
        node.exposed_inputs, node.exposed_outputs = list(inputs), list(outputs)
        graph.add(node)
        return node

    try:
        note = add(
            "layout.comment", "credit", "Purpose and capture credit", (0, -240),
            details=PURPOSE + " WISDOM-Real test frame 140, UC Berkeley, CC BY 4.0.",
        )
        note.node_size = "large"
        add(
            "input.file", "depth", "Measured axial depth (0.05 mm per code)", (0, 0),
            outputs=("image", "ticket"), path="assets/depth.png", path_base="project",
            color_format="unchanged", pixel_depth="unchanged", filename_ticket=True,
        ).thumbnail = False
        for key, title, pos, color_format in (
            ("color", "Registered color crop", (335, -210), "bgr"),
            ("fit", "Teach only the first floor patch", (335, 180), "gray"),
            ("validation_labels", "Withheld floor and publisher parts", (335, 480), "gray"),
        ):
            node = add(
                "input.file", key, title, pos, inputs=("ticket",), outputs=("image",),
                path=f"assets/{key}.png", path_base="project", color_format=color_format,
            )
            node.ticket_settings["mode"] = "external"
            graph.connect("depth", "ticket", key, "ticket")
        add(
            "3d.camera", "camera", "Use crop-adjusted WISDOM intrinsics", (0, 275),
            outputs=("camera",), fx=1105.0, fy=1105.0, cx=511.5 - x, cy=384.0 - y,
            width=width, height=height, frame="wisdom_depth", units="m",
        )
        add(
            "3d.separate_depth_plane", "plane", "Fit and separate the measured floor", (690, 25),
            inputs=("depth", "camera", "mask"),
            outputs=("plane_mask", "foreground_mask", "signed_distance_m", "report"),
            projection_backend="pinhole", units_per_sample=DEPTH_M_PER_CODE,
            inlier_tolerance_m=0.001, foreground_min_m=0.004,
            minimum_inlier_fraction=0.995 if strict else 0.95,
        ).preview_output = "foreground_mask"
        add(
            "cv.image_arithmetic", "classes", "Encode foreground as class 1", (1025, 25),
            inputs=("image_a",), outputs=("image",), operation="divide", scalar=255.0,
            output_depth="same",
        )
        add(
            "ml.evaluate_segmentation", "score", "Score held-out floor and annotated parts", (1365, 290),
            inputs=("reference", "prediction", "image"), outputs=("mean_iou", "report", "errors"),
            alignment="pixel_grid", class_names=["floor witness", "part"], minimum_mean_iou=0.93,
            details="Only the explicit reference pixels are scored. The fit pixels stay excluded.",
        )
        add(
            "cv.compare_pixels", "holdout", "Select only withheld floor pixels", (690, 535),
            inputs=("image_a",), outputs=("mask",), operation="equal", scalar=0.0,
        )
        add(
            "cv.image_statistics", "residual", "Measure withheld floor residual RMS", (1025, 595),
            inputs=("image", "mask"), outputs=("value", "summary"), statistic="rms",
        )
        add(
            "cv.apply_mask", "review", "View returns above the plane", (1025, -210),
            inputs=("image", "mask"), outputs=("image",),
        )
        add(
            "output.filmstrip_image", "filmstrip", "Show the foreground image in results", (1365, -210),
            inputs=("image",), outputs=("image",),
        )
        for wire in (
            ("depth", "image", "plane", "depth"), ("camera", "camera", "plane", "camera"),
            ("fit", "image", "plane", "mask"), ("plane", "foreground_mask", "classes", "image_a"),
            ("classes", "image", "score", "prediction"),
            ("validation_labels", "image", "score", "reference"), ("color", "image", "score", "image"),
            ("validation_labels", "image", "holdout", "image_a"),
            ("holdout", "mask", "residual", "mask"),
            ("plane", "signed_distance_m", "residual", "image"),
            ("plane", "foreground_mask", "review", "mask"), ("color", "image", "review", "image"),
            ("review", "image", "filmstrip", "image"),
        ):
            graph.connect(*wire)
        graph.save(HERE / ("strict_support_hold.json" if strict else "project.json"))
    finally:
        graph.close()


if __name__ == "__main__":
    prepare()
    build()
    build(strict=True)
