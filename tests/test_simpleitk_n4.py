"""Check N4 recovery from a known gain and replay the real MRI example."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def correct(**parameters):
    return builtin_registry().create("sitk.n4_bias_correction", parameters=parameters)


def test_known_multiplicative_bias_is_reduced_at_full_resolution():
    y, x = np.mgrid[-1:1:56j, -1:1:64j]
    domain = x**2 + y**2 < 0.76
    truth = np.where(domain, 120, 0)
    gained = (truth * np.exp(0.45 * x + 0.30 * y + 0.20 * x**2)).astype(np.float32)
    image = sitk.GetImageFromArray(gained)
    image.SetSpacing((1.3, 2.0))
    image.SetOrigin((1.7, -8.4))
    image.SetDirection((0.0, -1.0, 1.0, 0.0))
    image.SetMetaData("known_gain", "synthetic test")
    mask = sitk.GetImageFromArray(np.where(domain, -17, 7).astype(np.int16))
    mask.CopyInformation(image)
    ticket = TicketClock().issue("reader", "fixed", "bias-fixture")
    block = correct(iterations_per_level=[20, 12, 8], mask_rule="equals", mask_value=-17)
    result = block.execute(
        {
            "image": ValuePacket(MedicalImage(image), {"ticket": ticket}),
            "mask": MedicalImage(mask),
        }
    )
    assert block.state == "pass", block.error
    for name in ("image", "bias", "fit_mask"):
        output = result.outputs[name].image
        assert same_geometry(image, output, tolerance=0)
        assert output.GetMetaData("known_gain") == "synthetic test"
        assert result.payloads[name]["ticket"]["value"] == "bias-fixture"
    output = sitk.GetArrayFromImage(result.outputs["image"].image)
    bias = sitk.GetArrayFromImage(result.outputs["bias"].image)
    assert output.dtype == bias.dtype == np.float32
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["fit_mask"].image), domain)
    np.testing.assert_allclose(output * bias, gained, rtol=2e-6, atol=1e-6)
    before, after = gained[domain], output[domain]
    assert after.std() / after.mean() < 0.3 * before.std() / before.mean()
    info = result.outputs["info"]
    assert info["mask_source"] == "input"
    assert info["mask_samples"] == np.count_nonzero(domain)
    assert info["fit_size_xyz"] == [32, 28]
    assert [row["level"] for row in info["levels"]] == [1, 2, 3]
    assert all(0 < row["iterations"] <= limit for row, limit in zip(info["levels"], (20, 12, 8)))


def test_otsu_auto_mask_excludes_nonpositive_samples():
    values = np.linspace(-10, 80, 24 * 18, dtype=np.float32).reshape(24, 18)
    native = sitk.GetImageFromArray(values)
    block = correct(automatic_mask="otsu", shrink_xyz=[2, 3], iterations_per_level=[3])
    result = block.execute({"image": MedicalImage(native)})
    assert block.state == "pass", block.error
    expected = (sitk.GetArrayFromImage(sitk.OtsuThreshold(native, 0, 1, 200)) != 0) & (values > 0)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(result.outputs["fit_mask"].image), expected
    )
    assert result.outputs["info"]["mask_source"] == "otsu"
    assert result.outputs["info"]["fit_size_xyz"] == [9, 8]


@pytest.mark.parametrize(
    "values,settings,error",
    [
        (np.full((12, 12), 4.0), {}, "varying positive intensities"),
        (np.full((12, 12), np.inf), {}, "finite intensities"),
        (np.ones((3, 8)), {"shrink_xyz": [2]}, "at least two samples"),
        (
            np.ones((8, 8, 8)),
            {"control_points_xyz": [28], "iterations_per_level": [1] * 4},
            "control grid is too large",
        ),
    ],
)
def test_degenerate_fits_emit_no_corrected_image(values, settings, error):
    block = correct(**settings)
    image = MedicalImage(sitk.GetImageFromArray(values))
    assert block.execute({"image": image}) is None
    assert error in block.error
    assert not block.current_emissions


def test_saved_mri_compares_intensity_at_matching_geometry_after_save_as(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    saved = tmp_path / "bias-correction.json"
    graph = Graph.load(root / "n4_bias_correction/hippocampus_001.json", registry)
    try:
        graph.save(saved)
    finally:
        graph.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        result = graph.blocks["n4"].last_result.outputs
        info = result["info"]
        assert info["fit_samples"] == 6917
        assert info["bias_range"] == pytest.approx([0.8646, 1.0566], abs=0.002)
        assert info["levels"][0]["converged"]
        for node in ("original_stats", "corrected_stats"):
            rows = graph.blocks[node].last_result.outputs["measurements"]["items"]
            assert [row["metrics"]["sample_count"] for row in rows] == [1324, 1624]
        before, after = (
            graph.blocks[node].last_result.outputs for node in ("original_view", "corrected_view")
        )
        assert before["plane"]["center_xyz"] == after["plane"]["center_xyz"] == [-18, -26, 15]
        assert np.count_nonzero(before["image"] != after["image"]) > 0
    finally:
        graph.close()
