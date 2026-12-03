"""Qualify measured color references, gamut handling, and held-out correction."""

import json
import runpy
from pathlib import Path

import cv2
import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.color_measurement import delta_e_2000
from opencv_dataflow.core import Graph
from opencv_dataflow.images import ImageArray

EXAMPLE = Path(__file__).parents[1] / "examples/opencv tools/measured_color_reference"


@pytest.fixture(scope="module")
def fixture_math():
    return runpy.run_path(str(EXAMPLE / "build_example.py"))


@pytest.mark.parametrize(
    ("encoding", "illuminant"),
    [
        ("lab_d50_2", "D50"),
        ("lab_d65_2", "D65"),
        ("adobe_rgb", "D65"),
        ("linear_adobe_rgb", "D65"),
        ("rec2020", "D65"),
        ("linear_rec2020", "D65"),
    ],
)
def test_named_spaces_and_permuted_patch_ids_fit_the_same_held_out_colors(
    fixture_math, encoding, illuminant
):
    registry = builtin_registry()
    source = np.random.default_rng(718).uniform(0.08, 0.67, (14, 3))
    gains = np.array([0.82, 0.97, 0.73])
    target = fixture_math["reference_values"](source, encoding)
    ids = [f"patch-{i}" for i in range(len(source))]
    samples = {
        "model": "color_patch_samples_v1",
        "rgb": (source * gains).tolist(),
        "patch_ids": ids,
    }
    reference = {
        "model": "color_reference_v1",
        "encoding": encoding,
        "values": target[::-1].tolist(),
        "patch_ids": ids[::-1],
    }
    fit = registry.create(
        "calibration.fit_ccm",
        parameters={
            "linearization": "identity",
            "distance": "linear_rgb",
            "maximum_iterations": 5000,
            "epsilon": 1e-12,
        },
    )
    fitted = fit.execute({"patches": samples, "reference": reference})
    assert fitted and fitted.passed, fit.error
    statistics = fitted.outputs["statistics"]
    assert statistics["used_patch_ids"] == ids
    assert statistics["out_of_srgb_patch_ids"] == []
    assert statistics["reference"]["encoding"] == encoding
    assert statistics["reference"]["illuminant"] == illuminant
    assert statistics["reference"]["observer_degrees"] == 2
    assert statistics["reference"]["pairing"] == "patch_id"
    np.testing.assert_allclose(fitted.outputs["matrix"], np.diag(1 / gains), atol=3e-4)

    portable = json.loads(json.dumps(fitted.outputs["model"], allow_nan=False))
    apply = registry.create("calibration.apply_ccm", parameters={"model": portable})
    unseen = np.array([[[0.14, 0.42, 0.22], [0.57, 0.23, 0.12]]])
    image = ImageArray((unseen * gains).astype(np.float32), "rgb")
    corrected = apply.execute({"image": image})
    assert corrected and corrected.passed, apply.error
    np.testing.assert_allclose(
        corrected.outputs["image"],
        1.055 * unseen ** (1 / 2.4) - 0.055,
        atol=3e-4,
    )

    reordered = {**reference, "values": target.tolist(), "patch_ids": ids}
    second = fit.execute({"patches": samples, "reference": reordered})
    assert second.outputs["model"]["reference"]["sha256"] == portable["reference"]["sha256"]


def test_gamut_preserves_fit_targets_and_clips_display_with_optional_rejection(fixture_math):
    registry = builtin_registry()
    adobe = np.array(
        [
            [0.03, 0.62, 0.10],
            [0.16, 0.14, 0.12],
            [0.34, 0.18, 0.23],
            [0.28, 0.30, 0.36],
            [0.42, 0.19, 0.57],
            [0.32, 0.24, 0.15],
        ]
    )
    params = {
        "linearization": "identity",
        "distance": "linear_rgb",
        "reference_encoding": "linear_adobe_rgb",
        "maximum_iterations": 5000,
        "epsilon": 1e-12,
    }
    fit = registry.create("calibration.fit_ccm", parameters=params)
    inputs = {"patches": adobe.tolist(), "reference": adobe.tolist()}
    result = fit.execute(inputs)
    assert result and result.passed, fit.error
    assert result.outputs["statistics"]["out_of_srgb_patch_ids"] == ["1"]
    rgb_to_xyz = fixture_math["rgb_to_xyz"]
    expected_transform = np.linalg.solve(rgb_to_xyz("srgb"), rgb_to_xyz("adobe_rgb")).T
    np.testing.assert_allclose(result.outputs["matrix"], expected_transform, atol=3e-4)
    apply = registry.create("calibration.apply_ccm")
    image = ImageArray(np.float32([[[0.03, 0.62, 0.10]]]), "rgb")
    corrected = apply.execute({"image": image, "model": result.outputs["model"]})
    assert corrected and corrected.passed, apply.error
    assert corrected.outputs["image"][0, 0, 0] == 0
    assert 0 < corrected.outputs["image"][0, 0, 1] < 1
    fit.parameters["reference_gamut_policy"] = "reject"
    assert fit.execute(inputs) is None
    assert "outside the sRGB output gamut" in fit.error
    fit.parameters["weights"] = [0, 1, 1, 1, 1, 1]
    excluded = fit.execute(inputs)
    assert excluded and excluded.passed, fit.error
    assert excluded.outputs["statistics"]["excluded_patch_ids"] == ["1"]


def test_wrong_ids_and_malformed_reference_file_are_diagnostic(tmp_path):
    registry = builtin_registry()
    fit = registry.create("calibration.fit_ccm")
    samples = [[0.8, 0.2, 0.4], [0.2, 0.8, 0.4], [0.4, 0.2, 0.8]]
    named = {
        "model": "color_reference_v1",
        "encoding": "lab_d50_2",
        "values": [[50, 20, -3], [66, 14, 35], [68, -12, 4]],
    }
    assert (
        fit.execute({"patches": samples, "reference": {**named, "patch_ids": ["1", "2", "4"]}})
        is None
    )
    assert "exactly match" in fit.error
    assert (
        fit.execute({"patches": samples, "reference": {**named, "patch_ids": ["1", "1", "3"]}})
        is None
    )
    assert "distinct" in fit.error
    path = tmp_path / "bad.json"
    path.write_text('{"encoding":"srgb","encoding":"lab_d50_2"}', encoding="utf-8")
    loader = registry.create("calibration.load_ccm_reference", parameters={"path": str(path)})
    assert loader.execute({}) is None
    assert "duplicate JSON fields" in loader.error
    named.update(patch_ids=["1", "2", "3"], values=[[101, 0, 0]] * 3)
    path.write_text(json.dumps(named), encoding="utf-8")
    assert loader.execute({}) is None
    assert "L* in [0, 100]" in loader.error


@pytest.mark.local_examples
def test_saved_chart_example_rebases_references_and_improves_held_out_colors(tmp_path):
    registry = builtin_registry()
    graph = Graph.load(EXAMPLE / "measured_color_reference.json", registry)
    relocated = tmp_path / "moved.json"
    try:
        graph.save(relocated)
    finally:
        graph.close()
    reopened = Graph.load(relocated, registry)
    try:
        reopened.run()
        assert all(block.state == "pass" for block in reopened.processing_blocks())
        for key, filename in (
            ("lab", "lab_d50_2.json"),
            ("adobe", "linear_adobe_rgb.json"),
        ):
            stats = reopened.blocks[f"{key}_fit"].last_result.outputs["statistics"]
            assert stats["used_patches"] == 24 and stats["reference"]["pairing"] == "patch_id"
            assert (tmp_path / "assets" / filename).read_bytes() == (
                EXAMPLE / "assets" / filename
            ).read_bytes()

        def lab(image):
            pixels = np.asarray(image[None, 75, 75:386:62], np.float32) / 255
            return cv2.cvtColor(pixels, cv2.COLOR_BGR2Lab)[0]

        truth = lab(cv2.imread(str(EXAMPLE / "assets/holdout_reference.png")))
        for name, limit in (("camera_holdout", 8), ("lab", 0.4), ("adobe", 0.4)):
            actual = lab(reopened.blocks[name].last_result.outputs["image"])
            errors = [delta_e_2000(a, b, (1, 1, 1)) for a, b in zip(truth, actual, strict=True)]
            assert np.mean(errors) < limit
            if name == "camera_holdout":
                assert np.mean(errors) > 7
    finally:
        reopened.close()
