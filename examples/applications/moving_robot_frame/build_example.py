"""Generate an offline RGB-D measurement replay with a known clock offset."""

import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import make_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.toolblocks import ToolBlock

HERE = Path(__file__).resolve().parent
EPOCH = 1_760_000_000_000_000_017
NS_PER_MS = 1_000_000
CLOCK = "synthetic_acquisition"
WIDTH, HEIGHT = 160, 120


def timestamp(ms):
    return EPOCH + ms * NS_PER_MS


def make_recording():
    assets = HERE / "assets"
    assets.mkdir(exist_ok=True)
    manifest = {
        "format": "opencv_dataflow_rgbd_v1",
        "clock": CLOCK,
        "color_frame": "camera_optical",
        "depth_frame": "camera_optical",
        "depth_m_per_sample": 0.001,
        "color": [],
        "depth": [],
    }
    for index, header_ms in enumerate((5, 25, 55), 1):
        true_ms = header_ms + 5
        z_mm = 620 - 2 * true_ms
        depth = np.full((HEIGHT, WIDTH), z_mm, dtype=np.uint16)
        color = np.full((HEIGHT, WIDTH, 3), (36, 42, 47), dtype=np.uint8)
        cv2.circle(color, (80, 60), 6, (90, 215, 250), 1)
        cv2.drawMarker(color, (80, 60), (90, 215, 250), cv2.MARKER_CROSS, 7)
        cv2.putText(
            color, f"Capture {index}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230)
        )
        for kind, pixels in (("color", color), ("depth", depth)):
            name = f"{kind}_{index}.png"
            if not cv2.imwrite(str(assets / name), pixels):
                raise OSError(f"Cannot write {name}")
            manifest[kind].append({"timestamp_ns": timestamp(header_ms), "path": name})
    (assets / "recording.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def pose_track():
    samples = []
    for ms in (0, 20, 40, 100, 120):
        pose = np.eye(4)
        pose[:3, 3] = [100, 200, 300 + 2 * ms]
        samples.append({"timestamp_ns": timestamp(ms), "source_to_target": pose.tolist()})
    return {
        "model": "pose_track_v1",
        "clock": CLOCK,
        "source_frame": "flange",
        "target_frame": "robot_base",
        "units": "mm",
        "samples": samples,
    }


def add(graph, registry, kind, block_id, title, position, **parameters):
    block = registry.create(kind, block_id=block_id, parameters=parameters)
    block.name, block.position = title, list(position)
    return graph.add(block)


def main():
    make_recording()
    graph, registry = Graph(), make_registry()
    graph.bind_project_dir(HERE)
    replay = add(
        graph,
        registry,
        "input.rgbd_recording",
        "replay",
        "Replay timestamped RGB-D",
        (0, 50),
        path="assets/recording.json",
        maximum_skew_ms=0,
        display_max_m=0.75,
    )
    sync = add(
        graph,
        registry,
        "calibration.pose_at_capture_time",
        "sync",
        "Resolve flange pose",
        (335, 195),
        trajectory=pose_track(),
        offset_ms=5.0,
        maximum_gap_ms=25.0,
    )
    camera = add(
        graph,
        registry,
        "3d.camera",
        "camera",
        "Calibrated depth camera",
        (335, -15),
        width=WIDTH,
        height=HEIGHT,
        cx=80,
        cy=60,
        fx=300,
        fy=300,
        frame="camera_optical",
        units="mm",
    )
    mount = add(
        graph,
        registry,
        "3d.pose",
        "mount",
        "Taught camera-to-flange pose",
        (335, 405),
        translation=[30, 0, 0],
        source_frame="camera_optical",
        target_frame="flange",
        units="mm",
    )
    nominal = add(
        graph,
        registry,
        "3d.points",
        "nominal",
        "Robot-base nominal landmark",
        (335, 600),
        points=[[130, 200, 920]],
        frame="robot_base",
        units="mm",
    )
    template = (
        HERE.parent / "robot_frame_measurement/toolblocks/robot_frame_measurement.toolblock.json"
    )
    measurement = ToolBlock.read(template, registry)
    measurement.id = "measurement"
    measurement.name = "Measure in robot base"
    measurement.description = "Check the landmark using the pose selected for this depth frame."
    measurement.position = [700, 50]
    measurement.parameters["landmark_pixels"] = [[80, 60]]
    measurement.exposed_outputs = ["base_cloud", "sample_report", "comparison", "pairs"]
    measurement.preview_output = "base_cloud"
    graph.add(measurement)
    verdict = add(
        graph,
        registry,
        "inspect.final_judgment",
        "verdict",
        "Final geometry judgment",
        (1070, 50),
    )
    note = add(
        graph, registry, "layout.comment", "note", "Synthetic moving flange replay", (0, 280)
    )
    note.description = (
        "The first two captures have a valid pose bracket. The third lands in a 60 ms gap. "
        "Set Offset ms to 0 to compare against the uncorrected timestamps."
    )
    replay.exposed_outputs = ["image", "depth"]
    sync.exposed_inputs = ["capture"]
    nominal.exposed_outputs = ["cloud"]
    for source, output, target, input_ in (
        (replay, "depth", sync, "capture"),
        (sync, "accepted_capture", measurement, "depth"),
        (camera, "camera", measurement, "camera"),
        (mount, "transform", measurement, "camera_to_flange"),
        (sync, "pose", measurement, "flange_to_base"),
        (nominal, "cloud", measurement, "nominal"),
        (measurement, "comparison", verdict, "value"),
    ):
        graph.connect(source.id, output, target.id, input_)
    graph.save(HERE / "moving_robot_frame.json")


if __name__ == "__main__":
    main()
