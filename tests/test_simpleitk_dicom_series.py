"""Qualify GDCM series selection, physical ordering and grid validation."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import validate_graph
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.core import Graph
from opencv_dataflow.payloads import NO_VALUE

sitk = pytest.importorskip("SimpleITK")
_ROOT = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools"
_ROW = np.array([0.6, 0.8, 0.0])
_COLUMN = np.array([-0.48, 0.36, 0.8])
_NORMAL = np.cross(_ROW, _COLUMN)
_ORIGIN = np.array([30.0, -100.0, 14.0])


def _write_stack(directory, series, *, defect=None):
    def decimals(values):
        return "\\".join(format(value, ".10g") for value in values)

    writer = sitk.ImageFileWriter()
    writer.SetImageIO("GDCMImageIO")
    writer.KeepOriginalImageUIDOn()
    for index, prefix in enumerate(("z", "k", "a")):
        values = np.arange(20, dtype=np.int16).reshape(4, 5) + index * 100
        image = sitk.GetImageFromArray(values)
        image.SetSpacing((0.9 if defect == "pixel spacing" and index == 2 else 0.8, 1.2))
        position = _ORIGIN + 2.7 * index * _NORMAL
        orientation = [*_ROW, *_COLUMN]
        if index == 2:
            if defect == "orientation":
                orientation = [1, 0, 0, 0, 1, 0]
            elif defect == "gap":
                position += _NORMAL
            elif defect == "duplicate":
                position -= 2.7 * _NORMAL
            elif defect == "drift":
                position += 0.25 * _ROW
        for key, value in {
            "0008|0018": f"{series}.{index + 1}",
            "0008|0060": "CT",
            "0008|103e": "Test stack",
            "0020|000d": "2.25.9876",
            "0020|000e": series,
            "0020|0052": "2.25.9878",
            "0020|0013": str(9 - index),
            "0020|0032": decimals(position),
            "0020|0037": decimals(orientation),
            "0018|0050": "1.9",
        }.items():
            image.SetMetaData(key, value)
        writer.SetFileName(str(directory / f"{prefix}-{series[-1]}.dcm"))
        writer.Execute(image)


def _reader(directory, **parameters):
    return builtin_registry().create(
        "input.simpleitk_dicom_series", parameters={"directory": str(directory), **parameters}
    )


def test_pick_dicom_series_and_preserve_oblique_voxel_geometry(tmp_path):
    chosen, other = "2.25.98761", "2.25.98762"
    for uid in (other, chosen):
        _write_stack(tmp_path, uid)
    block = _reader(tmp_path, extra_tags=["0008|103e"])
    result = block.execute({})
    assert block.state == "fail"
    assert result.outputs["image"] is NO_VALUE and result.outputs["slices"] is NO_VALUE
    assert result.outputs["info"]["available_series_uids"] == [chosen, other]
    assert result.fail_reasons[0]["code"] == "dicom_series_selection"

    block.parameters["series_uid"] = chosen
    result = block.execute({})
    assert block.state == "pass", block.error
    image = result.outputs["image"].image
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image)[:, 0, 0], [0, 100, 200])
    np.testing.assert_allclose(image.GetSpacing(), [0.8, 1.2, 2.7], rtol=0, atol=1e-12)
    direction = np.column_stack((_ROW, _COLUMN, _NORMAL))
    expected = _ORIGIN + direction @ np.array([3 * 0.8, 2 * 1.2, 2 * 2.7])
    np.testing.assert_allclose(image.TransformIndexToPhysicalPoint((3, 2, 2)), expected)
    slices = result.outputs["slices"]
    assert [item["filename"] for item in slices] == ["z-1.dcm", "k-1.dcm", "a-1.dcm"]
    assert [item["tags"]["0020|0013"] for item in slices] == ["9", "8", "7"]
    assert all(item["tags"]["0008|103e"] == "Test stack" for item in slices)
    assert result.payloads["image"]["medical_dicom_series"]["series_uid"] == chosen
    assert result.payloads["image"]["ticket"]["source"] == block.id


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("orientation", "different DICOM slice orientation"),
        ("gap", "irregular spacing"),
        ("duplicate", "duplicate or non-monotonic"),
        ("drift", "tilted/drifting origin"),
        ("pixel spacing", "different in-plane pixel spacing"),
    ],
)
def test_invalid_series_never_emits_volume(tmp_path, defect, message):
    _write_stack(tmp_path, "2.25.98761", defect=defect)
    block = _reader(tmp_path)
    assert block.execute({}) is None
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


def test_saved_proteas_dicom_series_replays_exact_source_voxels(tmp_path):
    registry = builtin_registry()
    original = Graph.load(_ROOT / "dicom_series/paired_series.json", registry)
    path = tmp_path / "paired.json"
    try:
        original.save(path)
    finally:
        original.close()
    graph = Graph.load(path, registry)
    try:
        assert validate_graph(graph)["valid"]
        graph.run()
        assert all(block.state == "pass" for block in graph.processing_blocks())
        for case in ("baseline", "followup"):
            result = graph.blocks[case].last_result
            source = sitk.ReadImage(str(_ROOT / "proteas_benchmark/data" / f"{case}_t1c.nii.gz"))
            reference = sitk.RegionOfInterest(source, [64, 56, 7], [16, 18, 24])
            actual = result.outputs["image"].image
            np.testing.assert_array_equal(
                sitk.GetArrayFromImage(actual), sitk.GetArrayFromImage(reference)
            )
            assert actual.GetOrigin() == reference.GetOrigin()
            assert actual.GetDirection() == reference.GetDirection()
            assert actual.GetSpacing() == reference.GetSpacing()
            assert result.outputs["info"]["modality"] == "MR"
            assert result.outputs["slices"][0]["filename"] == f"{case}-07.dcm"
    finally:
        graph.close()
