"""Generate the image-to-hand–eye-timing example with a known clock offset."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.geometry3d_common import pose_matrix, pose_record

HERE = Path(__file__).resolve().parent
SIZE = (800, 600)
K = np.array([[1050.0, 0, 400], [0, 1040.0, 300], [0, 0, 1]])
BOARD = dict(columns=7, rows=5, square_length=0.03, marker_length=0.022)
EPOCH = 1_760_000_000_000_000_017
OFFSET_NS = 35_000_000
RUN = "charuco_wrist_timing"
CLOCK = "synthetic_acquisition"
CAPTURES = range(325_000_000, 3_205_000_000, 120_000_000)


def rigid(angles, translation):
    return pose_matrix(Rotation.from_euler("xyz", angles).as_matrix(), translation)


def camera_from_board(t):
    angles = [
        0.42 * np.sin(2.4 * t) + 0.20 * np.cos(4.5 * t),
        0.37 * np.cos(1.52 * t) + 0.08 * np.sin(7 * t),
        0.26 * np.sin(3.5 * t),
    ]
    center = [
        0.06 * np.cos(2.16 * t) + 0.02 * np.sin(6.2 * t),
        0.04 * np.sin(2.59 * t),
        0.62 + 0.09 * np.cos(2.1 * t) + 0.035 * np.sin(3.7 * t),
    ]
    transform = rigid(angles, center)
    transform[:3, 3] -= transform[:3, :3] @ [0.105, 0.075, 0]
    return transform


def render(texture, pose):
    # Texture sampling and supersampling both use pixel-center coordinates.
    metres_per_texel = BOARD["square_length"] / (texture.shape[1] / BOARD["columns"])
    x, y, _, origin = pose[:3].T
    plane = np.column_stack(
        (x * metres_per_texel, y * metres_per_texel, origin + (x + y) * metres_per_texel / 2)
    )
    scale = 3
    camera = K.copy()
    camera[:2] *= scale
    camera[:2, 2] += (scale - 1) / 2
    large = cv2.warpPerspective(
        texture, camera @ plane, tuple(scale * n for n in SIZE), borderValue=237
    )
    return cv2.resize(large, SIZE, interpolation=cv2.INTER_AREA)


def write_assets(assets):
    flange_from_camera = rigid([0.13, -0.20, 0.09], [0.04, -0.02, 0.07])
    base_from_board = rigid([0.25, 0.05, -0.10], [0.32, 0.04, 0.15])
    camera_from_flange = np.linalg.inv(flange_from_camera)
    track = []
    for ns in range(0, 3_350_000_001, 5_000_000):
        base_from_flange = base_from_board @ np.linalg.inv(camera_from_board(ns / 1e9))
        base_from_flange = base_from_flange @ camera_from_flange
        track.append(
            dict(
                run_id=RUN,
                stamp_ns=EPOCH + ns,
                pose=pose_record(base_from_flange, "tool0", "base_link", "m"),
            )
        )

    board = cv2.aruco.CharucoBoard(
        (BOARD["columns"], BOARD["rows"]),
        BOARD["square_length"],
        BOARD["marker_length"],
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
    ).generateImage((840, 600), marginSize=0, borderBits=1)
    observations = []
    for i, ns in enumerate(CAPTURES):
        name = f"frame_{i:02}.png"
        ok, encoded = cv2.imencode(".png", render(board, camera_from_board(ns / 1e9)))
        if not ok:
            raise RuntimeError(f"Could not encode {name}")
        (assets / name).write_bytes(encoded.tobytes())
        observations.append(
            dict(
                id=name, stamp_ns=EPOCH + ns - OFFSET_NS, role="held_out" if i % 4 == 3 else "train"
            )
        )
    header = dict(schema="hand_eye_motion_manifest_v1", run_id=RUN, clock_domain=CLOCK)
    text = json.dumps(header, indent=2)[:-1].rstrip()
    for key, rows in (("robot_track", track), ("observations", observations)):
        records = ",\n".join(f"    {json.dumps(row)}" for row in rows)
        text += f',\n  "{key}": [\n{records}\n  ]'
    (assets / "motion_manifest.json").write_text(text + "\n}\n", encoding="utf-8")
    return [f"assets/{row['id']}" for row in observations]


def save_graph(destination, images):
    registry = builtin_registry()
    graph = Graph()
    graph.bind_project_dir(destination)

    def add(type_id, block_id, position, outputs, **parameters):
        block = graph.add(registry.create(type_id, block_id=block_id, parameters=parameters))
        block.position = position
        block.exposed_outputs = outputs
        return block

    try:
        add(
            "input.file",
            "captures",
            [0, 225],
            ["image"],
            path_base="project",
            source_mode="files",
            paths=images,
            color_format="gray",
        )
        add(
            "3d.camera",
            "camera",
            [0, 455],
            ["camera"],
            fx=K[0, 0],
            fy=K[1, 1],
            cx=K[0, 2],
            cy=K[1, 2],
            width=SIZE[0],
            height=SIZE[1],
            frame="camera_optical_frame",
        )
        add(
            "calibration.charuco",
            "board",
            [280, 315],
            ["image_points", "object_points", "corner_count"],
            **BOARD,
            minimum_corners=16,
        )
        add(
            "inspect.refine_corners",
            "refine",
            [560, 195],
            ["points"],
            window_x=4,
            window_y=4,
            max_iterations=32,
            epsilon=0.001,
        )
        add(
            "3d.pnp",
            "pose",
            [840, 315],
            ["pose", "rms"],
            source_frame="charuco_board",
            ransac=False,
            max_rms=0.5,
        )
        add("flow.batch", "batch", [1120, 315], ["group", "queued"], size=len(images))
        add(
            "calibration.assemble_hand_eye_motion",
            "assemble",
            [1400, 315],
            ["motion", "report"],
            path="assets/motion_manifest.json",
        )
        add(
            "calibration.hand_eye_time_offset",
            "fit",
            [1680, 315],
            ["offset_ms", "report", "correction"],
            arrangement="robot_mounted_camera",
            min_offset_ms=-65.0,
            max_offset_ms=65.0,
            max_rotation_rms_degrees=0.4,
        )
        for source, output, target, input_name in (
            ("captures", "image", "board", "image"),
            ("camera", "camera", "board", "camera"),
            ("captures", "image", "refine", "image"),
            ("board", "image_points", "refine", "points"),
            ("board", "object_points", "pose", "object_points"),
            ("refine", "points", "pose", "image_points"),
            ("camera", "camera", "pose", "camera"),
            ("pose", "pose", "batch", "item_1"),
            ("batch", "group", "assemble", "poses"),
            ("assemble", "motion", "fit", "motion"),
        ):
            block = graph.blocks[target]
            if input_name not in block.exposed_inputs:
                block.exposed_inputs.append(input_name)
            graph.connect(source, output, target, input_name)
        note = add("layout.comment", "notes", [0, 0], [])
        note.name = "Replay a 35 ms camera clock delay"
        note.node_size = "large"
        note.description = (
            "Run All to measure 24 ChArUco board views. Filename tickets pair each measured pose "
            "with its recorded timestamp. Six views check the fit independently. "
            "Original synthetic images and trajectory by OpenCVDataflowGUI contributors (MIT)."
        )
        status = validate_graph(graph)
        if not status["valid"]:
            raise ValueError(status["issues"])
        graph.save(destination / "charuco_timing.json")
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    output = parser.parse_args().output.resolve()
    assets = output / "assets"
    if (output / "charuco_timing.json").exists() or assets.exists():
        raise FileExistsError("Choose a destination without an existing project or assets")
    assets.mkdir(parents=True)
    save_graph(output, write_assets(assets))
