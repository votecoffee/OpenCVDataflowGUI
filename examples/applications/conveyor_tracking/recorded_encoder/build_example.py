"""Generate a conveyor replay with independent image and encoder timestamps."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import cv2

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

HERE = Path(__file__).resolve().parent
CAMERA_CLOCK, ENCODER_CLOCK = "line_camera", "encoder_controller"
CAMERA_EPOCH = 1_660_000_000_000_000_019
ENCODER_EPOCH = 1_760_000_000_000_000_017
RATE = Fraction(100045, 100000)
COUNT = 15


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path.name}")


def write_recordings(assets):
    source = builtin_registry().create("input.conveyor_demo")
    frames = []
    for index in range(COUNT):
        result = source.execute({})
        if not result or not result.passed:
            raise RuntimeError(source.error)
        name = f"frame_{index:02d}.png"
        write_png(assets / name, result.outputs["image"])
        if index == 0:
            write_png(assets / "template.png", result.outputs["reference"])
        exposure_ms = 30 + index * 60
        stamp = CAMERA_EPOCH + round(exposure_ms * 1_000_000 / RATE)
        frames.append({"filename": name, "timestamp_ns": stamp})
    write_json(
        assets / "capture_times.json",
        {"schema": "image_capture_timestamps_v1", "clock": CAMERA_CLOCK, "frames": frames},
    )
    samples = [
        {"timestamp_ns": ENCODER_EPOCH + ms * 1_000_000, "count": (249 + ms // 10) % 256}
        for ms in range(0, 921, 20)
        if not 420 <= ms <= 480
    ]
    write_json(
        assets / "encoder_track.json",
        {
            "model": "encoder_track_v1",
            "clock": ENCODER_CLOCK,
            "counter_modulus": 256,
            "samples": samples,
        },
    )
    pairs = [
        {
            "id": f"trigger_{ms:04d}",
            "role": "held_out" if ms in (200, 800) else "train",
            "source_ns": CAMERA_EPOCH + ms * 1_000_000,
            "target_ns": ENCODER_EPOCH + round(ms * 1_000_000 * RATE),
        }
        for ms in range(0, 1001, 200)
    ]
    write_json(
        assets / "trigger_pairs.json",
        {
            "schema": "clock_trigger_pairs_v1",
            "run_id": "conveyor_trigger_log",
            "source_clock": CAMERA_CLOCK,
            "target_clock": ENCODER_CLOCK,
            "pairs": pairs,
        },
    )
    return [f"assets/{row['filename']}" for row in frames]


def save_graph(case, frames):
    registry, graph = builtin_registry(), Graph()
    graph.bind_project_dir(case)

    def add(type_id, key, position, outputs, **parameters):
        block = graph.add(registry.create(type_id, block_id=key, parameters=parameters))
        block.position, block.exposed_outputs = position, outputs
        return block

    try:
        add(
            "input.file",
            "frames",
            [0, 200],
            ["image"],
            path_base="project",
            source_mode="files",
            paths=frames,
            color_format="gray",
            timestamp_manifest="assets/capture_times.json",
        )
        add(
            "calibration.align_clocks",
            "clocks",
            [0, 410],
            ["alignment", "report"],
            path="assets/trigger_pairs.json",
        )
        add(
            "calibration.encoder_at_capture_time",
            "encoder",
            [300, 260],
            ["encoder", "accepted_capture", "report"],
            path="assets/encoder_track.json",
            maximum_gap_ms=35.0,
            maximum_count_rate=200.0,
        )
        add(
            "input.file",
            "template",
            [300, 510],
            ["image"],
            path_base="project",
            path="assets/template.png",
            color_format="gray",
        )
        add(
            "inspect.template_instances",
            "detect",
            [620, 410],
            ["matches"],
            method="ccoeff_normed",
            min_score=0.95,
            maximum_matches=4,
            minimum_matches=0,
            maximum_iou=0.25,
            draw_overlay=False,
        )
        tracker = add(
            "sequence.track_conveyor",
            "track",
            [940, 260],
            ["tracks", "poses", "overlay", "status"],
            motion="encoder",
            pixels_per_count=[1.0, 0.0],
            association_distance=9,
        )
        tracker.preview_output = "overlay"
        comment = add("layout.comment", "note", [0, 0], [])
        comment.name = "Track on the encoder position at exposure"
        comment.description = (
            "Run All. The counter wraps, one detection is missed and frame_07 has a feedback gap. "
            "Later frames retain the tracks and project a part beyond the image. "
            "Original synthetic replay (MIT)."
        )
        for source, output, target, port in (
            ("frames", "image", "encoder", "capture"),
            ("clocks", "alignment", "encoder", "clock_alignment"),
            ("encoder", "accepted_capture", "detect", "image"),
            ("template", "image", "detect", "template"),
            ("encoder", "accepted_capture", "track", "image"),
            ("encoder", "encoder", "track", "encoder"),
            ("detect", "matches", "track", "detections"),
        ):
            exposed = graph.blocks[target].exposed_inputs
            if port not in exposed:
                exposed.append(port)
            graph.connect(source, output, target, port)
        report = validate_graph(graph)
        if not report["valid"]:
            raise ValueError(report["issues"])
        graph.save(case / "conveyor_encoder_replay.json")
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    case = parser.parse_args().output.resolve()
    assets = case / "assets"
    if (case / "conveyor_encoder_replay.json").exists() or assets.exists():
        raise FileExistsError("Choose a directory without existing conveyor encoder data")
    assets.mkdir(parents=True)
    save_graph(case, write_recordings(assets))
