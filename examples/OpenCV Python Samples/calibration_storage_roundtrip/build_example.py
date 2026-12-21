"""Build the FileStorage replay from the pinned OpenCV chessboard captures."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.example_notes import ExampleNote
from opencv_dataflow.opencv_calibration_file import encode_calibration

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
REVISION = "70bf1653b398b8da3103ae9642b9fddb4fa1881b"
BOARD = (9, 6)
TRAINING = [f"left{i:02d}.jpg" for i in (1, 2, 3, 6, 7, 8, 9, 11, 12, 13)]
HOLDOUT = "left14.jpg"
PURPOSE = "Convert a real pinhole fit from YAML to XML in memory and compare the corrected pixels."


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def corners(path):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode {path.name}")
    found, points = cv2.findChessboardCornersSB(image, BOARD)
    if not found:
        raise ValueError(f"Cannot detect the full checkerboard in {path.name}")
    return list(image.shape[::-1]), points


def line_residual(points):
    grid = points.reshape(BOARD[1], BOARD[0], 2).astype(np.float64)
    squared = []
    for line in (*grid, *grid.transpose(1, 0, 2)):
        centered = line - line.mean(axis=0)
        _, _, directions = np.linalg.svd(centered, full_matrices=False)
        distances = centered @ directions[-1]
        squared.extend(distances ** 2)
    return float(np.sqrt(np.mean(squared)))


def fit_assets(captures):
    grid = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    grid[:, :2] = np.mgrid[:BOARD[0], :BOARD[1]].T.reshape(-1, 2)
    observations = []
    for name in [*TRAINING, HOLDOUT]:
        size, points = corners(captures / name)
        if size != [640, 480]:
            raise ValueError("The pinned chessboard captures use a 640 × 480 grid")
        observations.append(points)
    fitted, k, d, rotations, translations = cv2.calibrateCamera(
        [grid] * len(TRAINING), observations[:-1], tuple(size), None, None,
    )
    profile = {
        "model": "opencv_pinhole_v1", "camera_matrix": k.tolist(),
        "distortion": d.reshape(-1).tolist(), "image_size": size,
        "units": "unitless", "rms_pixels": fitted, "views": len(TRAINING),
    }
    views = []
    for i, (points, rotation, translation) in enumerate(
        zip(observations[:-1], rotations, translations, strict=True)
    ):
        expected, _ = cv2.projectPoints(grid, rotation, translation, k, d)
        rms = np.sqrt(np.mean(np.sum((points - expected) ** 2, axis=2)))
        views.append({
            "view_index": i, "rms_pixels": float(rms),
            "rotation_vector_radians": rotation.ravel().tolist(),
            "translation_vector": translation.ravel().tolist(),
        })
    report = {
        "model": "pinhole_fit_report_v1", "pose_direction": "board_to_camera",
        "rms_pixels": fitted, "translation_units": "unitless", "views": views,
    }
    board = {"board_size": BOARD, "square_size": 1.0, "grid_points": grid.tolist()}
    ASSETS.mkdir(exist_ok=True)
    (ASSETS / "camera.yml").write_text(
        encode_calibration(profile, ".yml", fit_report=report, board=board),
        encoding="utf-8", newline="\n",
    )
    copyfile(captures / HOLDOUT, ASSETS / HOLDOUT)
    ideal = cv2.undistortPoints(observations[-1], k, d, P=k)
    provenance = {
        "opencv_source_revision": REVISION,
        "opencv_fit_version": cv2.__version__,
        "fit_file_sha256": sha(ASSETS / "camera.yml"),
        "capture_sha256": {name: sha(captures / name) for name in [*TRAINING, HOLDOUT]},
        "fit_captures": TRAINING,
        "held_out_capture": HOLDOUT,
        "fit_rms_pixels": fitted,
        "held_out_line_rms_pixels_before": line_residual(observations[-1]),
        "held_out_line_rms_pixels_after": line_residual(ideal),
    }
    (HERE / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n",
    )


def build():
    graph = Graph()
    graph.bind_project_dir(HERE)
    graph.example_note = ExampleNote("Round-trip a real pinhole calibration", PURPOSE)
    registry = builtin_registry()

    def add(kind, key, title, xy, *, inputs=(), outputs=(), **parameters):
        block = registry.create(kind, block_id=key, parameters=parameters)
        block.name, block.position = title, list(xy)
        block.exposed_inputs, block.exposed_outputs = list(inputs), list(outputs)
        graph.add(block)
        return block

    try:
        note = add("layout.comment", "source_note", "OpenCV chessboard capture", (0, -230))
        note.node_size = "large"
        note.description = (
            PURPOSE + " OpenCV sample photographs at revision " + REVISION
            + ", Apache 2.0. The photograph shown here was held out of the fit."
        )
        add("input.file", "photo", "Held-out checkerboard photograph", (0, 25),
            outputs=("image", "ticket"), path=f"assets/{HOLDOUT}", path_base="project",
            color_format="bgr", filename_ticket=True)
        calibration = add("input.opencv_calibration", "source", "Load the measured YAML fit",
                          (345, 200), inputs=("ticket",),
                          outputs=("calibration", "fit_report", "info"),
                          path="assets/camera.yml", units="from_file")
        add("output.opencv_calibration", "encode", "Encode calibration as XML", (680, 310),
            inputs=("calibration", "fit_report", "board"), outputs=("storage", "info"),
            format="xml")
        restored = add("input.opencv_calibration", "restored", "Reload the XML profile",
                       (1025, 510), inputs=("storage", "ticket"),
                       outputs=("calibration", "fit_report", "info"),
                       source="storage", units="from_file")
        branches = (("source", "direct", 1030, 25), ("restored", "roundtrip", 1375, 245))
        for source, key, x, y in branches:
            add("calibration.undistort", key, f"Undistort with {key} profile", (x, y),
                inputs=("image", "calibration"), outputs=("image",))
            graph.connect("photo", "image", key, "image")
            graph.connect(source, "calibration", key, "calibration")
        add("inspect.image_quality", "difference", "Require identical corrected pixels", (1720, 25),
            inputs=("image_a", "image_b"), outputs=("value", "measurements", "map"),
            metric="max_absolute_error", check_threshold=True, threshold=0.0)
        for block in (calibration, restored):
            block.ticket_settings["mode"] = "external"
            graph.connect("photo", "ticket", block.id, "ticket")
        for wire in (
            ("source", "calibration", "encode", "calibration"),
            ("source", "fit_report", "encode", "fit_report"),
            ("source", "info", "encode", "board"),
            ("encode", "storage", "restored", "storage"),
            ("direct", "image", "difference", "image_a"),
            ("roundtrip", "image", "difference", "image_b"),
        ):
            graph.connect(*wire)
        graph.save(HERE / "project.json")
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, help="Folder of pinned OpenCV left*.jpg files.")
    args = parser.parse_args()
    if args.captures is not None:
        fit_assets(args.captures)
    build()
