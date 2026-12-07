"""Verify physical fixed-to-moving registration and saved-project reuse."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def register(**parameters):
    return builtin_registry().create("sitk.register_translation", parameters=parameters)


def analytic_image():
    y, x = np.indices((37, 45))
    values = (
        78 * np.exp(-((x - 20) ** 2 + 1.6 * (y - 16) ** 2) / 32)
        + 49 * np.exp(-(1.5 * (x - 30) ** 2 + (y - 26) ** 2) / 14)
    ).astype(np.float32)
    native = sitk.GetImageFromArray(values)
    native.SetSpacing((1.0, 0.8))
    native.SetOrigin((50.0, -20.0))
    native.SetDirection((0.0, -1.0, 1.0, 0.0))
    return native


def shift(native, offset):
    return sitk.Resample(native, native, sitk.TranslationTransform(2, offset), sitk.sitkLinear)


def test_physical_translation_and_resampled_pixels_on_rotated_grid():
    fixed = analytic_image()
    moving = shift(fixed, [1.6, -3.0])
    target = {"fixed": MedicalImage(fixed), "moving": MedicalImage(moving)}
    block = register(initialization="explicit_offset", initial_offset_xyz=[-0.4, 1.0])
    result = block.execute(target)
    assert block.state == "pass", block.error
    np.testing.assert_allclose(result.outputs["offset_xyz"], [-1.6, 3.0], atol=0.015)
    transform = np.asarray(result.outputs["transform"])
    np.testing.assert_allclose(transform[:2, :2], np.eye(2), atol=0)
    np.testing.assert_allclose(transform[:2, 2], result.outputs["offset_xyz"], atol=0)
    np.testing.assert_allclose(transform[-1], [0, 0, 1], atol=0)
    info = result.outputs["info"]
    assert info["transform_direction"] == "fixed_to_moving"
    assert info["initial_offset_xyz"] == [-0.4, 1.0]
    assert info["metric_value"] < 0.001 * info["initial_metric"]
    assert info["iterations"] > 0 and info["metric_valid_points"] > 0
    result_native = result.outputs["image"].image
    assert same_geometry(result_native, fixed, tolerance=0)
    aligned = sitk.GetArrayFromImage(result_native)
    samples = sitk.GetArrayFromImage(fixed)
    np.testing.assert_allclose(aligned[5:-5, 5:-5], samples[5:-5, 5:-5], atol=0.10)


def test_each_metric_mask_uses_its_own_ticket_and_grid_center_initialization():
    fixed = analytic_image()
    moving = sitk.Cast(fixed, sitk.sitkFloat64)
    moving.SetOrigin((52.0, -24.0))
    clock = TicketClock()
    ref = clock.issue("fixed", "fixed", "template")
    target = clock.issue("moving", "fixed", "current")
    inputs = {
        "fixed": ValuePacket(MedicalImage(fixed), {"ticket": ref}),
        "moving": ValuePacket(MedicalImage(moving), {"ticket": target}),
        "fixed_mask": ValuePacket(MedicalImage(fixed > 5), {"ticket": ref}),
        "moving_mask": ValuePacket(MedicalImage(moving > 5), {"ticket": target}),
    }
    block = register(metric="correlation", outside_value=-99)
    result = block.execute(inputs)
    assert block.state == "pass", block.error
    assert result.outputs["info"]["initial_offset_xyz"] == [2.0, -4.0]
    np.testing.assert_allclose(result.outputs["offset_xyz"], [2.0, -4.0], atol=1e-9)
    assert same_geometry(result.outputs["image"].image, fixed, tolerance=0)
    assert result.outputs["image"].image.GetPixelID() == sitk.sitkFloat64
    assert all(p["ticket"]["value"] == "current" for p in result.payloads.values())

    inputs["fixed_mask"] = ValuePacket(MedicalImage(fixed > 5), {"ticket": target})
    assert block.execute(inputs) is None
    assert "different tickets" in block.error
    assert not block.current_emissions


def test_seeded_mattes_registration_is_repeatable():
    fixed = analytic_image()
    moving = shift(fixed, [1.6, -3.0])
    inputs = {"fixed": MedicalImage(fixed), "moving": MedicalImage(moving)}
    parameters = {
        "metric": "mattes_mi",
        "histogram_bins": 24,
        "sampling": "random",
        "sampling_fraction": 0.65,
        "sampling_seed": 71,
    }
    outputs = []
    for _ in range(2):
        block = register(**parameters)
        outputs.append(block.execute(inputs).outputs)
        assert block.state == "pass", block.error
    np.testing.assert_allclose(outputs[0]["offset_xyz"], outputs[1]["offset_xyz"], atol=1e-5)
    np.testing.assert_allclose(outputs[0]["offset_xyz"], [-1.6, 3.0], atol=0.25)
    assert outputs[0]["info"]["sampling_seed"] == 71


def test_no_overlap_returns_an_error_with_no_output():
    image = MedicalImage(analytic_image())
    block = register(initialization="explicit_offset", initial_offset_xyz=[9999, 9999])
    assert block.execute({"fixed": image, "moving": image}) is None
    assert "overlapping points" in block.error or "outside moving image buffer" in block.error
    assert not block.current_emissions


def test_saved_mri_aligns_the_deliberately_shifted_labels_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    saved = tmp_path / "translation-registration.json"
    original = Graph.load(root / "translation_registration/hippocampus_001.json", registry)
    try:
        original.save(saved)
    finally:
        original.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        fit = graph.blocks["register"].last_result.outputs
        np.testing.assert_allclose(fit["offset_xyz"], [-2, 2, -1], atol=0.005)
        metrics = [graph.blocks[n].last_result.outputs["metrics"] for n in ("before", "after")]
        assert metrics[0]["dice"] == pytest.approx(0.503021, abs=0.00001)
        assert metrics[1]["dice"] == pytest.approx(1.0)
        truth = graph.blocks["truth"].last_result.outputs["image"].image
        recovered = graph.blocks["recover_labels"].last_result.outputs["image"].image
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(recovered), sitk.GetArrayFromImage(truth)
        )
        for name in ("moving_view", "aligned_view"):
            review = graph.blocks[name].last_result.outputs
            assert review["plane"]["center_xyz"] == [-18, -26, 15]
    finally:
        graph.close()
