"""Check native gradient and curvature diffusion, step limits, and the MRI example."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry

sitk = pytest.importorskip("SimpleITK")


def diffuse(**parameters):
    return builtin_registry().create("sitk.anisotropic_diffusion", parameters=parameters)


@pytest.mark.parametrize("method", ["gradient", "curvature"])
def test_matches_native_on_anisotropic_grid_with_explicit_step(method):
    values = np.linspace(0, 80, 6 * 8 * 10, dtype=np.float64).reshape(6, 8, 10)
    values[2:4, 2:6, 4:6] = 100
    source = sitk.GetImageFromArray(values)
    source.SetSpacing((0.4, 1.0, 1.5))
    source.SetOrigin((3.0, 12.0, -5.0))
    source.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    source.SetMetaData("fixture", "physical gradient")
    cls = getattr(sitk, f"{method.capitalize()}AnisotropicDiffusionImageFilter")
    native = cls()
    native.SetNumberOfIterations(4)
    native.SetTimeStep(0.02)
    native.SetConductanceParameter(2.5)
    native.SetConductanceScalingUpdateInterval(2)
    expected = sitk.GetArrayFromImage(native.Execute(source))
    tool = diffuse(
        method=method,
        time_step_mode="explicit",
        time_step=0.02,
        iterations=4,
        conductance=2.5,
        conductance_update_interval=2,
    )
    result = tool.execute({"image": MedicalImage(source)})
    assert tool.state == "pass", tool.error
    output = result.outputs["image"].image
    assert output.GetPixelID() == sitk.sitkFloat64
    assert output.GetMetaData("fixture") == "physical gradient"
    assert same_geometry(output, source, tolerance=0)
    np.testing.assert_allclose(sitk.GetArrayFromImage(output), expected, rtol=1e-12, atol=1e-12)
    assert result.outputs["info"]["time_step_limit"] == pytest.approx(0.025)
    assert result.outputs["info"]["time_step"] == 0.02


def test_unit_spacing_is_only_used_for_calculation_and_output_mask_limits_writes():
    values = np.arange(8 * 9, dtype=np.int16).reshape(8, 9) ** 2 % 320
    original = sitk.GetImageFromArray(values)
    original.SetSpacing((0.4, 1.8))
    original.SetOrigin((9, -8))
    roi = np.zeros_like(values, dtype=np.uint8)
    roi[2:5, 1:4] = 1
    mask = sitk.GetImageFromArray(roi)
    mask.CopyInformation(original)
    unit = sitk.Cast(original, sitk.sitkFloat32)
    unit.SetSpacing((1, 1))
    expected = sitk.GetArrayFromImage(sitk.GradientAnisotropicDiffusion(unit, 0.125, 3, 1, 5))
    tool = diffuse(spacing_mode="voxel")
    result = tool.execute({"image": MedicalImage(original), "output_mask": MedicalImage(mask)})
    assert tool.state == "pass", tool.error
    output = result.outputs["image"].image
    np.testing.assert_allclose(sitk.GetArrayFromImage(output), np.where(roi, expected, values))
    assert result.outputs["info"]["filtered_voxels"] == 9
    assert result.outputs["info"]["working_spacing_xyz"] == [1.0, 1.0]
    assert same_geometry(output, original, tolerance=0)
    assert original.GetSpacing() == (0.4, 1.8)


def test_step_limit_uses_smallest_spacing_and_curvature_also_caps_at_unit_grid():
    im = sitk.GetImageFromArray(np.ones((6, 6, 6), dtype=np.float32))
    im.SetSpacing((3.0, 2.0, 4.0))
    curvature = diffuse(method="curvature", time_step_mode="explicit", time_step=0.07)
    assert curvature.execute({"image": MedicalImage(im)}) is None
    assert "at most 0.0625" in curvature.error
    automatic = diffuse(method="curvature")
    result = automatic.execute({"image": MedicalImage(im)})
    assert result.outputs["info"]["time_step"] == 0.0625
    im.SetSpacing((0.3, 2.0, 4.0))
    gradient = diffuse(time_step_mode="explicit", time_step=0.02)
    assert gradient.execute({"image": MedicalImage(im)}) is None
    assert "at most 0.01875" in gradient.error
    assert not gradient.current_emissions


def test_gradient_reduces_flat_region_noise_and_preserves_abrupt_edge():
    rng = np.random.default_rng(114)
    values = np.full((64, 72), 30, np.float32)
    values[:, 36:] = 100
    values += rng.normal(0, 5, values.shape).astype(np.float32)
    source = sitk.GetImageFromArray(values)
    source.SetSpacing((0.55, 1.4))
    tool = diffuse(iterations=12, conductance=2)
    result = tool.execute({"image": MedicalImage(source)})
    assert tool.state == "pass", tool.error
    output = sitk.GetArrayFromImage(result.outputs["image"].image)
    interior = (slice(8, -8), slice(8, 27))
    assert output[interior].std() < values[interior].std() / 2
    before = (values[8:-8, 36] - values[8:-8, 35]).mean()
    after = (output[8:-8, 36] - output[8:-8, 35]).mean()
    assert after > before * 0.95


def test_saved_mri_compares_four_intensity_views_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    saved = tmp_path / "diffusion.json"
    graph = Graph.load(root / "anisotropic_diffusion/hippocampus_001.json", registry)
    try:
        graph.save(saved)
    finally:
        graph.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.set_run_profile("balanced")
        graph.filmstrip_enabled = True
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        info = graph.blocks["diffusion"].last_result.outputs["info"]
        assert info["time_step"] == 0.0625 and info["filtered_voxels"] == 62_475
        outputs = []
        for name in ("original_view", "gaussian_view", "diffusion_view", "curvature_view"):
            result = graph.blocks[name].last_result.outputs
            assert result["plane"]["center_xyz"] == [-18, -26, 15]
            outputs.append(np.asarray(result["image"]))
        original, gaussian, diffusion, curvature = outputs
        assert all(view.shape == (51, 35) for view in outputs)
        assert not np.array_equal(curvature, diffusion)
        assert graph.blocks["curvature"].last_result.outputs["info"]["method"] == "curvature"
        merged = graph.blocks["comparison"].last_result
        assert merged.outputs["image"].shape == (106, 74, 3)
        (row,) = graph.filmstrip.snapshot()
        assert row["override"].thumbnail
        assert row["ticket"] == merged.payloads["image"]["ticket"]
        assert not np.array_equal(original, diffusion)
        assert not np.array_equal(gaussian, diffusion)
    finally:
        graph.close()
