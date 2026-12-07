"""Physical-grid reference checks for resampling intensities and expert labels."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import ValuePacket, frame
from opencv_dataflow.simpleitk_image import MedicalImage, same_geometry

sitk = pytest.importorskip("SimpleITK")


def test_resample_uses_reference_physical_coordinates_and_wired_affine():
    y, x = np.indices((5, 6))
    moving = sitk.GetImageFromArray((10 * y + x).astype(np.uint16))
    moving.SetOrigin((10, 20))
    moving.SetSpacing((2, 3))
    moving.SetMetaData("source-only", "raw")
    reference = sitk.Image(4, 3, sitk.sitkUInt8)
    reference.SetOrigin((10, 29))
    reference.SetSpacing((3, 2))
    reference.SetDirection((0.0, 1.0, -1.0, 0.0))
    reference.SetMetaData("reference-only", "grid")
    wrapped = MedicalImage(moving)
    packet = ValuePacket(
        wrapped,
        {"spatial": frame([6, 5], "old"), "simpleitk": {"old": True}, "sample": "part-1"},
    )

    block = builtin_registry().create(
        "sitk.resample",
        parameters={
            "output_type": "float32",
            "output_to_input": [[1, 0, 8], [0, 1, 0], [0, 0, 1]],
        },
    )
    transform = [[1, 0, 1], [0, 1, 0], [0, 0, 1]]
    result = block.execute(
        {"image": packet, "reference": MedicalImage(reference), "transform": transform}
    )
    assert block.state == "pass", block.error
    output = result.outputs["image"]
    assert same_geometry(output.image, reference)
    assert output.image.GetPixelID() == sitk.sitkFloat32
    ry, rx = np.indices((3, 4))
    np.testing.assert_allclose(sitk.GetArrayFromImage(output.image), 10 * (3 - rx) + ry + 0.5)
    assert result.outputs["info"]["output_to_input"] == transform
    assert result.payloads["image"]["sample"] == "part-1"
    assert {"spatial", "simpleitk"}.isdisjoint(result.payloads["image"])
    assert output.identity != wrapped.identity
    assert output.image.GetMetaDataKeys() == ()
    assert moving.GetMetaData("source-only") == "raw"
    assert reference.GetMetaData("reference-only") == "grid"


@pytest.mark.parametrize("outside,expected", [("constant", 9), ("nearest_edge", 5)])
def test_resample_outside_modes(outside, expected):
    moving = MedicalImage(sitk.GetImageFromArray(np.full((3, 4), 5, np.uint8)))
    reference = sitk.Image(3, 2, sitk.sitkUInt8)
    reference.SetOrigin((20, 30))
    block = builtin_registry().create(
        "sitk.resample",
        parameters={"interpolation": "nearest", "outside": outside, "outside_value": 9},
    )
    result = block.execute({"image": moving, "reference": MedicalImage(reference)})
    assert block.state == "pass", block.error
    assert np.all(sitk.GetArrayFromImage(result.outputs["image"].image) == expected)


@pytest.mark.parametrize(
    "kind,parameters,error",
    [
        (np.uint8, {"outside_value": -1}, "cannot be represented"),
        (np.uint8, {"output_to_input": [[0, 0, 0], [0, 1, 0], [0, 0, 1]]}, "invertible"),
        (np.uint8, {"output_to_input": np.eye(4).tolist()}, "dimension must match"),
        (np.uint64, {"interpolation": "nearest"}, "within ±2^53"),
    ],
)
def test_resample_rejects_invalid_settings_without_emitting(kind, parameters, error):
    values = np.zeros((4, 3), kind)
    if kind is np.uint64:
        values[0, 0] = 2**53 + 1
    image = MedicalImage(sitk.GetImageFromArray(values))
    block = builtin_registry().create("sitk.resample", parameters=parameters)
    assert block.execute({"image": image, "reference": image}) is None
    assert error in block.error
    assert not block.current_emissions
    assert not block.last_output_images


def test_saved_mri_project_preserves_exact_label_volume(tmp_path):
    root = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
    registry = builtin_registry()
    project = Graph.load(root / "reference_resampling/hippocampus_001.json", registry)
    copy = tmp_path / "saved.json"
    try:
        project.save(copy)
    finally:
        project.close()
    graph = Graph.load(copy, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        labels = graph.blocks["labels"].last_result.outputs["image"].image
        values = sitk.GetArrayFromImage(labels)
        shift = graph.blocks["shift"].last_result.outputs["image"].image
        reference = graph.blocks["mri"].last_result.outputs["image"].image
        assert shift.GetPixelID() == labels.GetPixelID()
        assert same_geometry(shift, reference)
        expected = np.zeros_like(values)
        expected[..., 2:] = values[..., :-2]
        np.testing.assert_array_equal(sitk.GetArrayFromImage(shift), expected)
        result = graph.blocks["restore"].last_result
        np.testing.assert_array_equal(sitk.GetArrayFromImage(result.outputs["image"].image), values)
        assert result.payloads["image"]["ticket"]["value"] == "hippocampus_001"
        assert graph.blocks["compare"].last_result.outputs["metrics"]["dice"] == 1.0
        assert graph.blocks["shift"].last_output_images["image"].shape == (51, 35)
    finally:
        graph.close()
