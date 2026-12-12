"""Build a named CCM and two separate simulated verification captures."""

import argparse
import json
import runpy
from pathlib import Path

import cv2
import numpy as np

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.calibration_revisions import make_revision, write_revision
from opencv_dataflow.core import Graph

PROFILE_ID, REVISION = "simulated-camera", "r1"
PROFILE_PATH = Path("assets/profiles") / PROFILE_ID / (REVISION + ".json")
EXAMPLE = Path(__file__).resolve().parents[1] / "measured_color_reference"


def independent_capture(math, gains, seed):
    chart = cv2.mcc.CCheckerDetector.create()
    chart.setColorChartType(cv2.mcc.MCC24)
    target = chart.getRefColors().reshape(-1, 3)[:, ::-1] / 255
    values = math["srgb_linear"](target) ** (1 / 2.2) * gains
    values[18] = (1.0, 0.91, 0.90)  # Deliberately clipped white patch, ID 19.
    plate = math["swatches"](values.clip(0, 1), (360, 480, 3))
    warp = cv2.getRotationMatrix2D((235, 160), -3.5, 0.96)
    warp[:, 2] += [13, -5]
    capture = cv2.warpAffine(plate, warp, (520, 382), borderValue=(32, 32, 32))
    noise = np.random.default_rng(seed).normal(0, 0.6, capture.shape)
    return np.rint(capture + noise).clip(0, 255).astype(np.uint8)


def train_revision(output, registry, reference):
    image = cv2.imdecode(np.fromfile(EXAMPLE / "assets/camera_chart.png", np.uint8), 1)
    detector = registry.create("calibration.detect_color_chart")
    fit = registry.create(
        "calibration.fit_ccm",
        parameters={"distance": "linear_rgb", "maximum_iterations": 5000, "epsilon": 1e-12},
    )
    detected = detector.execute({"image": image})
    if not detected or not detected.passed:
        raise RuntimeError(detector.error or "Training chart missing")
    fitted = fit.execute({"patches": detected.outputs["charts"], "reference": reference})
    if not fitted or not fitted.passed:
        raise RuntimeError(fit.error or "Training fit failed")
    profile = make_revision(fitted.outputs["model"], PROFILE_ID, REVISION)
    destination = output / PROFILE_PATH
    if destination.exists():
        if json.loads(destination.read_bytes()) != profile:
            raise ValueError("Generate in a new directory to preserve the existing revision")
    else:
        write_revision(destination, profile)


def project(output, registry, case):
    graph = Graph()

    def add(kind, key, name, position, **parameters):
        block = graph.add(registry.create(kind, block_id=key, parameters=parameters))
        block.name, block.position = name, list(position)
        return block

    try:
        graph.program["assets"] = [PROFILE_PATH.as_posix()]
        note = add("layout.comment", "note", "Verify a saved camera color profile", (20, -255))
        note.node_size = "large"
        note.description = (
            "Run Once. Verify r1 on a separate simulated chart capture. "
            "Patch 3 is manually excluded and patch 19 is clipped. "
            + (
                "The matching camera response should pass."
                if case == "stable"
                else "The changed camera response should fail."
            )
        )
        source = add(
            "input.file",
            "capture",
            "Verification capture",
            (20, 50),
            path=f"assets/{case}.png",
            path_base="project",
            color_format="bgr",
        )
        source.exposed_outputs = ("image",)
        add("calibration.detect_color_chart", "chart", "Locate captured patches", (290, 50))
        add(
            "input.calibration",
            "profile",
            "Read simulated-camera / r1",
            (290, 280),
            path="assets/profiles",
            path_base="project",
            profile_id=PROFILE_ID,
            revision=REVISION,
        )
        add(
            "calibration.load_ccm_reference",
            "reference",
            "Load the D50 chart reference",
            (290, 480),
            path="assets/lab_d50_2.json",
        )
        add(
            "calibration.verify_ccm",
            "verify",
            "Verify color profile",
            (570, 240),
            exclude_patch_ids=["3"],
            minimum_patches=20,
            maximum_mean_delta_e00=1.0,
            maximum_patch_delta_e00=2.0,
            minimum_mean_improvement=1.0,
        )
        graph.connect("capture", "image", "chart", "image")
        graph.connect("capture", "image", "verify", "image")
        graph.connect("chart", "charts", "verify", "charts")
        graph.connect("profile", "profile", "verify", "profile")
        graph.connect("reference", "reference", "verify", "reference")
        checked = validate_graph(graph)
        if not checked["valid"]:
            raise RuntimeError(checked["issues"])
        graph.save(output / f"verify_{case}.json")
    finally:
        graph.close()


def build(output):
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    registry = builtin_registry()
    math = runpy.run_path(str(EXAMPLE / "build_example.py"))
    raw = (EXAMPLE / "assets/lab_d50_2.json").read_bytes()
    (assets / "lab_d50_2.json").write_bytes(raw)
    train_revision(output, registry, json.loads(raw))
    for case, gains, seed in (
        ("stable", (0.87, 0.92, 0.78), 711),
        ("drift", (0.78, 1.03, 0.91), 712),
    ):
        ok, encoded = cv2.imencode(
            ".png", independent_capture(math, gains, seed), [cv2.IMWRITE_PNG_COMPRESSION, 9]
        )
        if not ok:
            raise OSError(f"Could not encode {case} capture")
        (assets / f"{case}.png").write_bytes(encoded.tobytes())
        project(output, registry, case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    cv2.setRNGSeed(102)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    build(parser.parse_args().output)
