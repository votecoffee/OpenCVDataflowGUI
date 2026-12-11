"""Check calibrated medical gradients, signed Laplacians and the saved MRI replay."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def derivative(kind, **parameters):
    return builtin_registry().create(f"sitk.{kind}", parameters=parameters)


@pytest.mark.parametrize(
    "method,spacing_mode,frame,expected",
    [
        ("finite_difference", "physical", "physical", [-2, 1]),
        ("finite_difference", "voxel", "image_axes", [2, 6]),
        ("gaussian", "physical", "image_axes", [1, 2]),
    ],
)
def test_analytic_gradient_of_rotated_anisotropic_ramp(method, spacing_mode, frame, expected):
    y, x = np.indices((21, 25))
    native = sitk.GetImageFromArray((2 * x + 6 * y).astype(np.int16))
    native.SetOrigin((7.4, -3.1))
    native.SetSpacing((2.0, 3.0))
    native.SetDirection((0.0, -1.0, 1.0, 0.0))
    native.SetMetaData("fixture", "linear ramp")
    pixels = np.zeros((21, 25), np.uint8)
    pixels[10, 12] = 3
    mask = sitk.GetImageFromArray(pixels)
    mask.CopyInformation(native)
    clock = TicketClock()
    tool = derivative("gradient", method=method, spacing_mode=spacing_mode, component_frame=frame)
    result = tool.execute(
        {
            "image": ValuePacket(
                MedicalImage(native), {"ticket": clock.issue("source", "fixed", "ramp")}
            ),
            "output_mask": MedicalImage(mask),
        }
    )
    assert tool.state == "pass", tool.error
    vector, magnitude = (result.outputs[name].image for name in ("gradient", "image"))
    assert vector.GetPixelID() == sitk.sitkVectorFloat32
    assert magnitude.GetPixelID() == sitk.sitkFloat32
    for image in (vector, magnitude):
        assert same_geometry(image, native, tolerance=0)
        assert image.GetMetaData("fixture") == "linear ramp"
    samples = sitk.GetArrayFromImage(vector)
    np.testing.assert_allclose(samples[10, 12], expected, atol=1e-5)
    assert np.count_nonzero(samples[pixels == 0]) == 0
    assert magnitude[12, 10] == pytest.approx(np.linalg.norm(expected), abs=1e-5)
    assert result.payloads["gradient"]["ticket"]["value"] == "ramp"
    assert result.outputs["info"]["component_frame"] == frame
    assert native.GetSpacing() == (2.0, 3.0)


@pytest.mark.parametrize("spacing,expected", [("physical", 3.0), ("voxel", 22.0)])
def test_laplacian_of_quadratic_uses_second_derivative_spacing(spacing, expected):
    y, x = np.indices((11, 13))
    native = sitk.GetImageFromArray((2.0 * x**2 + 9.0 * y**2))
    native.SetSpacing((2.0, 3.0))
    tool = derivative("laplacian", spacing_mode=spacing)
    result = tool.execute({"image": MedicalImage(native)})
    assert tool.state == "pass", tool.error
    output = result.outputs["image"].image
    assert output.GetPixelID() == sitk.sitkFloat64
    assert output[6, 5] == pytest.approx(expected)
    assert same_geometry(output, native, tolerance=0)


def test_voxel_log_matches_native_normalized_filter_and_keeps_signed_values():
    shaped = np.zeros((7, 13, 17), np.uint8)
    shaped[2:5, 3:10, 4:13] = 90
    native = sitk.GetImageFromArray(shaped)
    native.SetSpacing((0.8, 1.3, 2.0))
    reference = sitk.Cast(native, sitk.sitkFloat32)
    reference.SetSpacing((1.0, 1.0, 1.0))
    expected = sitk.LaplacianRecursiveGaussian(reference, 1.3, True)
    tool = derivative(
        "laplacian", method="gaussian", spacing_mode="voxel", sigma=1.3, normalize_across_scale=True
    )
    result = tool.execute({"image": MedicalImage(native)})
    assert tool.state == "pass", tool.error
    output = result.outputs["image"].image
    pixels = sitk.GetArrayFromImage(output)
    assert same_geometry(output, native, tolerance=0) and output.GetPixelID() == sitk.sitkFloat32
    np.testing.assert_allclose(pixels, sitk.GetArrayFromImage(expected))
    assert pixels.min() < 0 < pixels.max()
    assert result.outputs["info"]["working_spacing_xyz"] == [1.0, 1.0, 1.0]


def test_gaussian_derivative_rejects_a_short_axis():
    tool = derivative("laplacian", method="gaussian")
    result = tool.execute({"image": MedicalImage(sitk.Image(3, 8, sitk.sitkUInt8))})
    assert result is None
    assert "at least four voxels" in tool.error
    assert not tool.current_emissions


def test_saved_mri_exports_three_responses_on_one_physical_slice(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    saved = tmp_path / "image-derivatives.json"
    original = Graph.load(root / "image_derivatives/hippocampus_001.json", registry)
    try:
        original.save(saved)
    finally:
        original.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        grad = graph.blocks["gradient"].last_result.outputs["gradient"].image
        assert grad.GetNumberOfComponentsPerPixel() == 3
        arrays = []
        for name in ("gradient_view", "laplacian_view", "log_view"):
            item = graph.blocks[name].last_result.outputs
            assert item["plane"]["center_xyz"] == [-18, -26, 15]
            arrays.append(np.asarray(item["image"]))
        assert all(array.shape == (51, 35) for array in arrays)
        magnitude, laplacian, log = arrays
        assert magnitude.min() >= 0
        assert all(array.min() < 0 < array.max() for array in (laplacian, log))
        assert not np.allclose(laplacian, log)
    finally:
        graph.close()
