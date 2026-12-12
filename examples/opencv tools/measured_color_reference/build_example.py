"""Build two explicitly encoded references for a simulated camera."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph

D65 = np.array([0.95047, 1.0, 1.08883])
D50 = np.array([0.96422, 1.0, 0.82521])
BRADFORD = np.array(
    [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ]
)
PRIMARIES = {
    "srgb": [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)],
    "adobe_rgb": [(0.64, 0.33), (0.21, 0.71), (0.15, 0.06)],
    "rec2020": [(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)],
}
GAINS = np.array([0.87, 0.92, 0.78])
HELD_OUT = np.array(
    [
        [0.58, 0.26, 0.38],
        [0.25, 0.66, 0.54],
        [0.70, 0.53, 0.16],
        [0.33, 0.44, 0.73],
        [0.64, 0.64, 0.64],
        [0.16, 0.19, 0.30],
    ]
)


def rgb_to_xyz(space):
    xy = np.array(PRIMARIES[space])
    basis = np.column_stack((xy, 1 - xy.sum(axis=1))).T
    return basis * np.linalg.solve(basis, D65)


def srgb_linear(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def reference_values(linear, encoding):
    xyz = linear @ rgb_to_xyz("srgb").T
    if encoding.startswith("lab"):
        white = D50 if encoding == "lab_d50_2" else D65
        if encoding == "lab_d50_2":
            adapt = np.linalg.solve(
                BRADFORD, np.diag((BRADFORD @ D50) / (BRADFORD @ D65)) @ BRADFORD
            )
            xyz = xyz @ adapt.T
        unit = xyz / white
        f = np.where(unit > (6 / 29) ** 3, np.cbrt(unit), unit / (3 * (6 / 29) ** 2) + 4 / 29)
        return np.column_stack(
            (116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2]))
        )
    space = encoding.removeprefix("linear_")
    primaries = np.linalg.solve(rgb_to_xyz(space), xyz.T).T
    if encoding == "adobe_rgb":
        return np.power(np.clip(primaries, 0, 1), 1 / 2.2)
    if encoding == "rec2020":
        alpha = 1.09929682680944
        return np.where(
            primaries < 0.018053968510807,
            4.5 * primaries,
            alpha * np.maximum(primaries, 0) ** 0.45 - (alpha - 1),
        )
    return np.clip(primaries, 0, 1)


def camera_rgb(target):
    return srgb_linear(target) ** (1 / 2.2) * GAINS


def swatches(colors, size):
    output = np.full(size, 32, np.uint8)
    for index, color in enumerate(np.rint(colors[:, ::-1] * 255).astype(np.uint8)):
        x, y = 50 + (index % 6) * 62, 50 + (index // 6) * 62
        output[y : y + 52, x : x + 52] = color
    return output


def build(output):
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    chart = cv2.mcc.CCheckerDetector.create()
    chart.setColorChartType(cv2.mcc.MCC24)
    target = chart.getRefColors().reshape(-1, 3)[:, ::-1] / 255
    for name, image in (
        ("camera_chart", swatches(camera_rgb(target), (360, 480, 3))),
        ("camera_holdout", swatches(camera_rgb(HELD_OUT), (146, 460, 3))),
        ("holdout_reference", swatches(HELD_OUT, (146, 460, 3))),
    ):
        ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if not ok:
            raise OSError(f"Could not encode {name}")
        (assets / f"{name}.png").write_bytes(encoded.tobytes())
    for encoding in ("lab_d50_2", "linear_adobe_rgb"):
        # Reverse rows to exercise the ID-based join to the detector's chart order.
        record = {
            "model": "color_reference_v1",
            "encoding": encoding,
            "patch_ids": [str(i) for i in range(len(target), 0, -1)],
            "values": reference_values(srgb_linear(target), encoding)[::-1].tolist(),
        }
        (assets / f"{encoding}.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    graph, registry = Graph(), builtin_registry()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = name, list(position)
        return block

    try:
        note = add("layout.comment", "note", "Calibrate from measured references", (20, -260))
        note.node_size = "large"
        note.description = (
            "Run Once. Fit one simulated camera chart using D50 Lab and linear Adobe RGB. "
            "Compare both corrections on six colors that were not used for fitting."
        )
        for key, name, y in (
            ("camera_chart", "Camera chart", 160),
            ("camera_holdout", "Holdout colors", 590),
        ):
            block = add(
                "input.file",
                key,
                name,
                (20, y),
                path=f"assets/{key}.png",
                path_base="project",
                color_format="bgr",
            )
            block.exposed_outputs = ("image",)
        add("calibration.detect_color_chart", "chart", "Read camera patches", (275, 150))
        graph.connect("camera_chart", "image", "chart", "image")
        for key, encoding, label, y in (
            ("lab", "lab_d50_2", "D50 Lab", 30),
            ("adobe", "linear_adobe_rgb", "Linear Adobe RGB", 320),
        ):
            loaded = add(
                "calibration.load_ccm_reference",
                f"{key}_ref",
                label,
                (275, y + 300),
                path=f"assets/{encoding}.json",
            )
            fit = add(
                "calibration.fit_ccm",
                f"{key}_fit",
                "Fit from " + label,
                (545, y),
                distance="linear_rgb",
                maximum_iterations=5000,
                epsilon=1e-12,
            )
            apply = add("calibration.apply_ccm", key, "Apply " + label + " fit", (815, y))
            graph.connect("chart", "charts", fit.id, "patches")
            graph.connect(loaded.id, "reference", fit.id, "reference")
            graph.connect(fit.id, "model", apply.id, "model")
            graph.connect("camera_holdout", "image", apply.id, "image")
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise RuntimeError(checked["issues"])
        graph.save(output / "measured_color_reference.json")
    finally:
        graph.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
