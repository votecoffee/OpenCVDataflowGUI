"""Render two tilted tags at known camera poses and save the inspection graph."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

_SIZE = (880, 600)
_K = np.array([[820.0, 0, 440.0], [0, 810.0, 300.0], [0, 0, 1]])
_TAG_SIZE = 0.07


def build(output):
    project, assets = output / "pupil_apriltags.json", output / "assets"
    if project.exists() or assets.exists():
        raise FileExistsError("Choose a fresh destination to preserve existing fixtures")
    assets.mkdir(parents=True)
    image = np.full(_SIZE[::-1], 255, dtype=np.uint8)
    unit_corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
    source_corners = (unit_corners[:, :2] + 1) * 80 - 0.5
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    truth = {}
    for ident, rvec, translation in (
        (7, [0.30, -0.34, 0.20], [-0.11, -0.045, 0.62]),
        (19, [-0.53, 0.39, -0.63], [0.13, 0.07, 0.84]),
    ):
        rvec, translation = np.asarray(rvec), np.asarray(translation)
        pixels = cv2.projectPoints(unit_corners * (_TAG_SIZE / 2), rvec, translation, _K, None)[0]
        pixels = pixels.reshape(4, 2)
        warp = cv2.getPerspectiveTransform(
            source_corners.astype(np.float32), pixels.astype(np.float32)
        )
        # OpenCV's tag36h11 bitmaps start half a turn from AprilTag's native frame.
        tag = cv2.rotate(cv2.aruco.generateImageMarker(dictionary, ident, 160), cv2.ROTATE_180)
        image = np.minimum(image, cv2.warpPerspective(tag, warp, _SIZE, borderValue=255))
        truth[ident] = {
            "corners_tl_tr_br_bl": pixels.tolist(),
            "rotation": cv2.Rodrigues(rvec)[0].tolist(),
            "translation_m": translation.tolist(),
        }
    if not cv2.imwrite(str(assets / "calibrated_tags.png"), image):
        raise OSError("Could not save the AprilTag scene")
    (output / "truth.json").write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, title, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = title, position
        return block

    try:
        source = add(
            "input.file",
            "source",
            "Load calibrated AprilTags",
            [0, 75],
            path="assets/calibrated_tags.png",
            path_base="project",
            color_format="gray",
        )
        camera = add(
            "3d.camera",
            "camera",
            "Synthetic camera intrinsics",
            [0, 345],
            width=_SIZE[0],
            height=_SIZE[1],
            fx=_K[0, 0],
            fy=_K[1, 1],
            cx=_K[0, 2],
            cy=_K[1, 2],
            frame="example_camera",
        )
        detector = add(
            "inspect.pupil_apriltags",
            "detector",
            "Locate and measure both tags",
            [360, 195],
            tag_size_m=_TAG_SIZE,
            minimum_tags=2,
            maximum_hamming=0,
        )
        detector.exposed_inputs = ["image", "camera"]
        graph.connect(source.id, "image", detector.id, "image")
        graph.connect(camera.id, "camera", detector.id, "camera")
        strip = add(
            "output.filmstrip_image", "filmstrip", "Review tag outlines and axes", [740, 75]
        )
        graph.connect(source.id, "image", strip.id, "image")
        note = add("layout.comment", "credit", "Inspect two calibrated AprilTags", [0, -130])
        note.node_size = "large"
        note.description = (
            "Original synthetic scene by OpenCVDataflowGUI contributors (MIT). "
            "Tag36h11 IDs 7 and 19 have known poses. Read the Poses output for their "
            "tag-to-camera transforms in meters."
        )
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise ValueError(checked["issues"])
        graph.save(project)
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
