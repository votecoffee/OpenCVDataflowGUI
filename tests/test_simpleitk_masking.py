"""Check exact scalar and vector masking and the MRI replay."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph, ValuePacket
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry
from opencv_dataflow.tickets import TicketClock

sitk = pytest.importorskip("SimpleITK")


def apply_mask(**parameters):
    return builtin_registry().create("sitk.apply_mask", parameters=parameters)


def test_uint64_image_fill_and_mask_id_are_exact():
    high = 2**64 - 1
    values = np.array([[42, high], [high - 1, 2**53 + 1]], np.uint64)
    labels = np.array([[high - 1, high], [high, 3]], np.uint64)
    source = MedicalImage(sitk.GetImageFromArray(values))
    mask = MedicalImage(sitk.GetImageFromArray(labels))
    tool = apply_mask(mask_rule="equals", mask_value=high, outside_values=[high - 2])
    result = tool.execute({"image": source, "mask": mask})
    assert tool.state == "pass", tool.error
    output = result.outputs["image"].image
    assert output.GetPixelID() == sitk.sitkUInt64
    expected = np.array([[high - 2, high], [high - 1, high - 2]], np.uint64)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(output), expected)
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(result.outputs["mask"].image), [[0, 1], [1, 0]]
    )
    assert result.outputs["info"]["outside_values"] == [high - 2]
    assert result.outputs["info"]["mask_value"] == high


@pytest.mark.parametrize("components", [1, 3])
def test_vector_fill_and_physical_metadata(components):
    shape = (2, 3, 4, components)
    values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    native = sitk.GetImageFromArray(values, isVector=True)
    native.SetSpacing((0.8, 1.5, 2.3))
    native.SetOrigin((33.1, -5.0, 20.5))
    native.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    native.SetMetaData("fixture", "volume with components")
    domain = np.zeros(shape[:-1], np.int16)
    domain[:, 1] = -15
    mask = sitk.GetImageFromArray(domain)
    mask.CopyInformation(native)
    fill = [i - 0.25 for i in range(components)]
    tool = apply_mask(mask_rule="zero", outside_values=fill)
    result = tool.execute({"image": MedicalImage(native), "mask": MedicalImage(mask)})
    assert tool.state == "pass", tool.error
    output, applied = (result.outputs[name].image for name in ("image", "mask"))
    assert output.GetPixelID() == sitk.sitkVectorFloat32
    assert output.GetNumberOfComponentsPerPixel() == components
    for image in (output, applied):
        assert image.GetMetaData("fixture") == "volume with components"
        assert same_geometry(image, native, tolerance=0)
    expected = np.where(domain[..., None] == 0, values, np.asarray(fill, np.float32))
    samples = sitk.GetArrayFromImage(output).reshape(shape)
    np.testing.assert_array_equal(samples, expected)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(applied), domain == 0)
    assert result.outputs["count"] == 16
    assert result.outputs["info"]["replaced_samples"] == 8


@pytest.mark.parametrize(
    "settings, error",
    [
        ({"outside_values": [1, 2]}, "one per image component"),
        ({"outside_values": [0.25]}, "whole fill values"),
        ({"outside_values": [-1]}, "fit the image pixel type"),
        ({"mask_rule": "equals", "mask_value": 300}, "fit the mask pixel type"),
    ],
)
def test_impossible_fill_and_mask_values_emit_nothing(settings, error):
    source = MedicalImage(sitk.Image(3, 3, sitk.sitkUInt8))
    tool = apply_mask(**settings)
    assert tool.execute({"image": source, "mask": source}) is None
    assert error in tool.error
    assert not tool.current_emissions


def test_fixed_mask_can_reuse_an_exact_grid_across_tickets():
    source = MedicalImage(sitk.GetImageFromArray(np.array([[5, 9]], np.uint16)))
    mask = MedicalImage(sitk.GetImageFromArray(np.array([[0, 1]], np.uint8)))
    clock = TicketClock()
    packets = {
        "image": ValuePacket(source, {"ticket": clock.issue("reader", "fixed", "scan")}),
        "mask": ValuePacket(mask, {"ticket": clock.issue("mask", "fixed", "fixed-region")}),
    }
    strict = apply_mask()
    assert strict.execute(packets) is None
    assert "different tickets" in strict.error
    tool = apply_mask(input_alignment="physical_grid")
    result = tool.execute(packets)
    assert result.payloads["mask"]["ticket"]["value"] == "scan"
    np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["image"].image), [[0, 9]])
    mask.image.SetOrigin((0.1, 0.0))
    assert tool.execute(packets) is None
    assert "exact reference grid" in tool.error


def test_saved_mri_replays_complementary_masks_on_intensity_volume(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    saved = tmp_path / "medical-masking.json"
    graph = Graph.load(root / "apply_mask/hippocampus_001.json", registry)
    try:
        graph.save(saved)
    finally:
        graph.close()
    graph = Graph.load(saved, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(node.state == "pass" for node in graph.processing_blocks())
        original = graph.blocks["mri"].last_result.outputs["image"].image
        source = sitk.GetArrayFromImage(original)
        pieces = []
        masks = []
        for node, count in (("inside", 1324), ("outside", 61151)):
            outputs = graph.blocks[node].last_result.outputs
            assert outputs["count"] == count
            volume = outputs["image"].image
            assert same_geometry(volume, original, tolerance=0)
            assert volume.GetPixelID() == original.GetPixelID()
            pieces.append(sitk.GetArrayFromImage(volume))
            masks.append(sitk.GetArrayFromImage(outputs["mask"].image))
        np.testing.assert_array_equal(sum(pieces), source)
        np.testing.assert_array_equal(sum(masks), 1)
        for name, expected in zip(("show_inside", "show_outside"), pieces, strict=True):
            pixels = graph.blocks[name].last_result.outputs["image"]
            np.testing.assert_array_equal(pixels, expected[14])
    finally:
        graph.close()
