"""Build the RGB-D archive review from the already bundled T-LESS capture."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.cloud_io import write_cloud
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote
from opencv_dataflow.pointclouds import PointCloud

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
SOURCE = HERE.parents[1] / "Simple Plugins/3d_locate/dev/real_tless/source"
SCENE = SOURCE / "test_primesense/000001"
FRAME = "tless_primesense_scene_1_frame_220"
CAPTURE = {
    "color": "rgb/000220.png",
    "depth": "depth/000220.png",
    "mask": "mask_visib/000220_000002.png",
    "camera": "scene_camera.json",
}
CASES = (
    ("project.json", "measured.pcd", "Verify a complete archive against the original camera grid."),
    ("missing_returns.json", "missing_returns.pcd", "Detect deliberately removed archive returns."),
)
CREDIT = (
    "T-LESS, Hodaň et al., WACV 2017, CC BY 4.0. Real PrimeSense RGB and depth, "
    "scene 1 frame 220, object 29. Cropped without resampling. The expected support "
    "uses the publisher's visible-instance mask and measured positive depth. See SOURCES.md."
)


def image(name):
    data = (SCENE / CAPTURE[name]).read_bytes()
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _png(name, values):
    success, encoded = cv2.imencode(".png", values)
    if not success:
        raise RuntimeError(f"Could not encode {name}")
    (ASSETS / name).write_bytes(encoded.tobytes())


def build_assets():
    ASSETS.mkdir(exist_ok=True)
    rgb, depth, visible = (image(name) for name in ("color", "depth", "mask"))
    camera = json.loads((SCENE / CAPTURE["camera"]).read_text(encoding="utf-8"))["220"]
    x, y, width, height = cv2.boundingRect(visible)
    x, y = max(0, x - 10), max(0, y - 10)
    width, height = min(width + 20, depth.shape[1] - x), min(height + 20, depth.shape[0] - y)
    crop = np.s_[y:y + height, x:x + width]
    rgb, depth, visible = rgb[crop], depth[crop], visible[crop]
    support = (visible != 0) & (depth > 0)
    rows, cols = np.nonzero(support)
    source_k = np.asarray(camera["cam_K"]).reshape(3, 3)
    k = source_k.copy()
    k[0, 2] -= x
    k[1, 2] -= y
    z = depth[support] * camera["depth_scale"]
    points = np.column_stack(((cols - k[0, 2]) * z / k[0, 0],
                              (rows - k[1, 2]) * z / k[1, 1], z))
    cloud = PointCloud(
        points, units="mm", frame=FRAME, colors=rgb[support][:, ::-1],
        pixels=np.column_stack((cols, rows)), source_size=(width, height),
        attributes={"source_index": rows * width + cols},
    )
    cutoff = int(np.median(cols))
    retained = cloud.subset(cols < cutoff)
    _png("color.png", rgb)
    _png("depth.png", depth)
    _png("observed_mask.png", support.astype(np.uint8) * 255)
    with TemporaryDirectory(prefix="dataflow-rgbd-review-") as folder:
        for path, value in (("measured.pcd", cloud), ("missing_returns.pcd", retained)):
            candidate = Path(folder) / path
            write_cloud(candidate, value, pcd_encoding="binary_compressed",
                        pcd_organization="source_pixels")
            (ASSETS / path).write_bytes(candidate.read_bytes())

    files = ("color.png", "depth.png", "observed_mask.png", "measured.pcd", "missing_returns.pcd")
    truth = {
        "scene": 1, "frame": 220, "visible_instance_index": 2, "object": 29,
        "source_sha256": {path: sha(SCENE / path) for path in CAPTURE.values()},
        "fixture_sha256": {name: sha(ASSETS / name) for name in files},
        "crop_xywh": [x, y, width, height], "camera_matrix_crop": k.tolist(),
        "depth_mm_per_sample": camera["depth_scale"], "expected_visible": len(rows),
        "missing_control_keeps_x_less_than": cutoff,
        "missing_control_visible": len(retained.points),
    }
    (HERE / "provenance.json").write_text(
        json.dumps(truth, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    return truth


def build_project(filename, archive, purpose, capture):
    graph = Graph()
    graph.bind_project_dir(HERE)
    registry = builtin_registry()

    def add(kind, key, title, xy, *, inputs=(), outputs=(), **parameters):
        block = registry.create(kind, block_id=key, parameters=parameters)
        block.name, block.position = title, list(xy)
        block.exposed_inputs, block.exposed_outputs = list(inputs), list(outputs)
        graph.add(block)
        return block

    try:
        graph.example_note = ExampleNote("Verify an RGB-D archive", purpose)
        note = add("layout.comment", "scope", "Recorded T-LESS data", (0, -230))
        note.node_size = "large"
        note.description = purpose + " " + CREDIT
        add("input.file", "color", "Original camera photograph", (0, 0),
            outputs=("image", "ticket"), path="assets/color.png", path_base="project",
            color_format="bgr")
        for kind, key, title, xy, outputs, parameters in (
            ("input.cloud", "archive", "Load compressed organized PCD", (350, 0), ("cloud",),
             dict(path=f"assets/{archive}", units="mm", frame=FRAME)),
            ("input.depth_file", "depth", "Original measured depth", (350, 205), ("depth",),
             dict(path="assets/depth.png", path_base="project", units="m", display_max=1.3,
                  units_per_sample=capture["depth_mm_per_sample"] / 1000)),
            ("input.file", "expected", "Expected measured support", (350, 625), ("image",),
             dict(path="assets/observed_mask.png", path_base="project", color_format="gray")),
        ):
            block = add(kind, key, title, xy, inputs=("ticket",), outputs=outputs, **parameters)
            block.ticket_settings["mode"] = "external"
            graph.connect("color", "ticket", key, "ticket")
        fx, cx = (capture["camera_matrix_crop"][0][i] for i in (0, 2))
        fy, cy = (capture["camera_matrix_crop"][1][i] for i in (1, 2))
        _, _, width, height = capture["crop_xywh"]
        add("3d.camera", "camera", "Camera intrinsics for the crop", (350, 415),
            outputs=("camera",), fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height,
            frame=FRAME, units="mm")
        projected = add("3d.cloud_project", "project", "Return PCD points to the camera grid",
                        (720, 185), inputs=("cloud", "camera", "reference_depth"),
                        outputs=("color", "visible_mask", "report"), reference_tolerance_m=0.00001)
        projected.preview_output = "color"
        verified = add("inspect.mask_boundary", "verify", "Check all measured returns", (1090, 315),
                       inputs=("sample", "reference", "image"), outputs=("image", "measurements"),
                       alignment="pixel_grid", tickets="require_match", check_boundary=False,
                       check_area=True, area_basis="raw")
        verified.preview_output = "image"
        add("inspect.final_judgment", "judgment", "Record archive judgment", (1450, 315),
            inputs=("value",), outputs=("judgment",))
        for connection in (
            ("archive", "cloud", "project", "cloud"),
            ("depth", "depth", "project", "reference_depth"),
            ("camera", "camera", "project", "camera"),
            ("project", "visible_mask", "verify", "sample"),
            ("expected", "image", "verify", "reference"),
            ("color", "image", "verify", "image"),
            ("verify", "measurements", "judgment", "value"),
        ):
            graph.connect(*connection)
        graph.save(HERE / filename)
    finally:
        graph.close()


if __name__ == "__main__":
    capture = build_assets()
    for case in CASES:
        build_project(*case, capture)
