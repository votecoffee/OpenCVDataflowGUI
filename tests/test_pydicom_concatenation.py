"""Validate complete native and RLE Enhanced DICOM concatenations."""

from copy import deepcopy
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest

from opencv_dataflow import pydicom_concatenation
from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/Optional packages/pydicom"
NATIVE = EXAMPLE / "p40_two_frame_excerpt.dcm"
CONCATENATION = EXAMPLE / "enhanced_concatenation"
ORIGIN = np.array([15.0, -9.0, 40.0])
X = np.array([0.0, 1.0, 0.0])
Y = np.array([-0.6, 0.0, 0.8])
Z = np.cross(X, Y)


def _selected(path):
    uid = pydicom.dcmread(path / "part_a.dcm", stop_before_pixels=True).SeriesInstanceUID
    inventory = builtin_registry().create(
        "input.pydicom_inventory", parameters={"directory": str(path), "series_uid": str(uid)},
    )
    result = inventory.execute({})
    assert inventory.state == "pass", inventory.error
    return result.outputs["selected"]


def _assemble(path, **settings):
    block = builtin_registry().create(
        "input.pydicom_concatenation", parameters={"directory": str(path), **settings},
    )
    block.execute({"selected": _selected(path)})
    return block


def _copy_parts(path):
    for name in ("part_b.dcm", "part_a.dcm"):
        copyfile(CONCATENATION / "data" / name, path / name)


def test_saved_proteas_concatenation_matches_the_unsplit_source_after_save_as(tmp_path):
    copy = tmp_path / "concat.json"
    with ProjectSession.open(CONCATENATION / "assemble_concatenation.json") as session:
        session.save(copy)
    with ProjectSession.open(copy) as session:
        assert session.run()["passed"]
        outputs = session.graph.blocks["volume"].last_result.outputs
        native = pydicom.dcmread(NATIVE)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), native.pixel_array)
        assert outputs["info"]["concatenation_source_sop_instance_uid"] == native.SOPInstanceUID
        assert outputs["info"]["part_count"] == 2
        assert outputs["info"]["grid"]["origin_xyz"] == [116, -123, 82]
        assert [plane["filename"] for plane in outputs["planes"]] == ["part_b.dcm", "part_a.dcm"]
        assert [plane["transfer_syntax_uid"] for plane in outputs["planes"]] == [
            pydicom.uid.ExplicitVRLittleEndian, pydicom.uid.RLELossless,
        ]
        assert session.graph.blocks["review"].state == "pass"
        catalog = session.graph.blocks["inventory"].last_result.outputs["catalog"]
        assert catalog["series"][0]["concatenation_uids"] == [outputs["info"]["concatenation_uid"]]


@pytest.mark.parametrize("compressed_part", [1, 2])
def test_concatenation_maps_local_frames_and_reorders_oblique_planes(tmp_path, compressed_part):
    values = np.arange(18, dtype=np.int16).reshape(3, 2, 3) - 1024
    first = pydicom.dcmread(CONCATENATION / "data/part_b.dcm")
    frame_template = first.PerFrameFunctionalGroupsSequence[0]
    first.Rows, first.Columns = 2, 3
    shared = first.SharedFunctionalGroupsSequence[0]
    shared.PixelMeasuresSequence[0].PixelSpacing = [0.7, 0.4]
    shared.PlaneOrientationSequence[0].ImageOrientationPatient = [*X, *Y]
    for part_number, name, source_indices, offset in (
        (1, "part_b.dcm", [2, 0], 0), (2, "part_a.dcm", [1], 2),
    ):
        part = deepcopy(first)
        part.SOPInstanceUID = f"2.25.1736457.{part_number}"
        part.InConcatenationNumber = part_number
        part.ConcatenationFrameOffsetNumber = offset
        part.NumberOfFrames = len(source_indices)
        frames = []
        for source in source_indices:
            frame = deepcopy(frame_template)
            frame.PlanePositionSequence[0].ImagePositionPatient = (ORIGIN + source * 2.5 * Z).tolist()
            frame.FrameContentSequence[0].InStackPositionNumber = source + 1
            frames.append(frame)
        part.PerFrameFunctionalGroupsSequence = frames
        part.PixelData = values[source_indices].astype("<i2").tobytes()
        if part_number == compressed_part:
            part.compress(pydicom.uid.RLELossless, encoding_plugin="pydicom", generate_instance_uid=False)
        pydicom.dcmwrite(tmp_path / name, part, enforce_file_format=True)

    block = _assemble(tmp_path)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    volume = outputs["image"].image
    np.testing.assert_array_equal(sitk.GetArrayFromImage(volume), values)
    assert volume.GetSpacing() == pytest.approx((0.4, 0.7, 2.5))
    assert volume.TransformIndexToPhysicalPoint((2, 1, 2)) == pytest.approx(
        ORIGIN + 2 * 0.4 * X + 0.7 * Y + 5 * Z
    )
    assert [plane["frame_number"] for plane in outputs["planes"]] == [2, 1, 1]
    assert [plane["concatenation_frame_number"] for plane in outputs["planes"]] == [2, 3, 1]


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("gap", "missing, duplicate or overlapping parts"),
        ("overlap", "missing, duplicate or overlapping parts"),
        ("duplicate", "missing, duplicate or overlapping parts"),
        ("total", "part totals disagree"),
        ("frame_total", "frame totals disagree"),
        ("source", "mixed source identities"),
        ("shared", "inconsistent shared groups"),
        ("time", "inconsistent TemporalPositionIndex"),
    ],
)
def test_invalid_concatenations_do_not_reach_pixel_decoding(tmp_path, monkeypatch, defect, message):
    _copy_parts(tmp_path)
    path = tmp_path / "part_a.dcm"
    dataset = pydicom.dcmread(path)
    if defect == "gap":
        dataset.ConcatenationFrameOffsetNumber = 2
    elif defect == "overlap":
        dataset.ConcatenationFrameOffsetNumber = 0
    elif defect == "duplicate":
        dataset.InConcatenationNumber = 1
    elif defect == "total":
        dataset.InConcatenationTotalNumber = 3
    elif defect == "frame_total":
        dataset.add_new((0x0020, 0x9168), "UL", 3)
    elif defect == "source":
        dataset.SOPInstanceUIDOfConcatenationSource = "2.25.123"
    elif defect == "shared":
        dataset.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].SliceThickness = 5
    elif defect == "time":
        dataset.PerFrameFunctionalGroupsSequence[0].FrameContentSequence[0].TemporalPositionIndex = 2
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)

    def unexpected(*args):
        pytest.fail("An invalid concatenation reached pixel decoding")

    monkeypatch.setattr(pydicom_concatenation, "_write_part", unexpected)
    block = _assemble(tmp_path)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


def test_optional_part_total_can_use_an_explicit_count_or_the_declared_frame_total(tmp_path):
    _copy_parts(tmp_path)
    for name in ("part_b.dcm", "part_a.dcm"):
        path = tmp_path / name
        dataset = pydicom.dcmread(path)
        del dataset.InConcatenationTotalNumber
        pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    invalid = _assemble(tmp_path)
    assert invalid.state == "error" and "Set Expected parts" in invalid.error
    assert _assemble(tmp_path, expected_parts=2).state == "pass"
    assert _assemble(tmp_path, expected_parts=3).state == "error"

    path = tmp_path / "part_b.dcm"
    dataset = pydicom.dcmread(path)
    # Check the implicit VR fallback for a tag missing from older pydicom dictionaries.
    dataset.add_new((0x0020, 0x9168), "UL", 2)
    dataset.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    assert _assemble(tmp_path).state == "pass"


def test_multiple_concatenations_in_one_series_require_an_explicit_uid(tmp_path):
    _copy_parts(tmp_path)
    first = pydicom.dcmread(tmp_path / "part_b.dcm", stop_before_pixels=True)
    for index, name in enumerate(("part_b.dcm", "part_a.dcm"), start=1):
        dataset = pydicom.dcmread(tmp_path / name)
        dataset.ConcatenationUID = "2.25.3151736"
        dataset.SOPInstanceUID = f"2.25.91567.{index}"
        dataset.InstanceNumber = 2
        pydicom.dcmwrite(tmp_path / f"other_{name}", dataset, enforce_file_format=True)
    required = _assemble(tmp_path)
    assert required.state == "error" and "Choose one Concatenation UID" in required.error
    selected = _assemble(tmp_path, concatenation_uid=str(first.ConcatenationUID))
    assert selected.state == "pass", selected.error
    assert [row["filename"] for row in selected.last_result.outputs["planes"]] == ["part_b.dcm", "part_a.dcm"]