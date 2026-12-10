"""Verify pydicom series assembly against saved and synthetic slice sources."""

import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow import pydicom_series
from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/Optional packages/pydicom"
DATA = ROOT / "examples/SimpleITK Tools/dicom_series/data"
BASELINE = "2.25.312635768893582507217573511969156430838"
FOLLOWUP = "2.25.40190568475022329037174587885669660052"
ORIGIN = np.array([2.0, -3.0, 4.0])
X, Y = np.array([0.0, 1.0, 0.0]), np.array([-0.6, 0.0, 0.8])
Z = np.cross(X, Y)


def _selected(path, uid=BASELINE):
    block = builtin_registry().create(
        "input.pydicom_inventory", parameters={"directory": str(path), "series_uid": uid},
    )
    result = block.execute({})
    assert block.state == "pass", block.error
    return result.outputs["selected"]


def _assemble(path, selection, **settings):
    block = builtin_registry().create(
        "input.pydicom_series", parameters={"directory": str(path), **settings},
    )
    block.execute({"selected": selection})
    return block


def _synthetic(path, defect=None):
    template = pydicom.dcmread(DATA / "baseline-01.dcm")
    values = []
    for i, name in enumerate(("z.dcm", "a", "m.dcm")):
        dataset = deepcopy(template)
        dataset.Rows, dataset.Columns = (512, 512) if defect == "size" else (2, 3)
        dataset.PixelSpacing = [0.7, 0.4]
        dataset.ImageOrientationPatient = [*X, *Y]
        position = ORIGIN + 2 * i * Z
        if defect == "mixed_geometry" and i == 1:
            position += 0.1 * X
        dataset.ImagePositionPatient = position.tolist()
        dataset.SOPInstanceUID = f"{BASELINE}.{i + 1}"
        dataset.RescaleSlope, dataset.RescaleIntercept = i + 1, -1024
        if defect == "mixed_reference" and i == 1:
            dataset.FrameOfReferenceUID = "2.25.3456"
        elif defect == "mixed_layout" and i == 1:
            dataset.BitsStored, dataset.HighBit = 12, 11
        elif defect == "mixed_time" and i == 1:
            dataset.TemporalPositionIdentifier = 2
        pixels = np.arange(6, dtype="<i2").reshape(2, 3) - 5 + i * 100
        values.append(pixels)
        dataset.PixelData = pixels.tobytes()
        pydicom.dcmwrite(path / name, dataset, enforce_file_format=True)
    return np.stack(values)


def test_saved_proteas_series_switches_via_inventory_and_matches_original_slices(tmp_path):
    copy = tmp_path / "stored.json"
    with ProjectSession.open(EXAMPLE / "assemble_stored_series.json") as session:
        session.save(copy)
    with ProjectSession.open(copy) as session:
        for case, uid in (("baseline", BASELINE), ("followup", FOLLOWUP)):
            session.graph.blocks["inventory"].parameters["series_uid"] = uid
            assert session.run()["passed"]
            outputs = session.graph.blocks["volume"].last_result.outputs
            assert outputs["info"]["series_uid"] == uid
            assert outputs["info"]["grid"]["size_xyz"] == [64, 56, 7]
            assert outputs["info"]["sample_domain"] == "stored"
            order = [f"{case}-{i:02}.dcm" for i in range(7, 0, -1)]
            assert [plane["filename"] for plane in outputs["planes"]] == order
            expected = [pydicom.pixels.pixel_array(DATA / name, raw=True) for name in order]
            np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)
            assert session.graph.blocks["review"].state == "pass"


def test_oblique_series_verifies_member_set_and_retains_per_file_rescale_metadata(tmp_path):
    expected = _synthetic(tmp_path)
    selected = _selected(tmp_path)
    assert [member["filename"] for member in selected["members"]] == ["a", "m.dcm", "z.dcm"]
    block = _assemble(tmp_path, selected)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    image = outputs["image"]
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image.image), expected)
    assert image.image.GetOrigin() == tuple(ORIGIN)
    assert image.image.GetSpacing() == pytest.approx((0.4, 0.7, 2.0))
    assert image.image.TransformIndexToPhysicalPoint((2, 1, 2)) == pytest.approx(
        ORIGIN + 2 * 0.4 * X + 0.7 * Y + 4 * Z
    )
    assert [plane["attributes"]["RescaleSlope"] for plane in outputs["planes"]] == [1, 2, 3]
    assert [plane["filename"] for plane in outputs["planes"]] == ["z.dcm", "a", "m.dcm"]
    assert image.metadata["medical_dicom_series"] == outputs["info"]


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("mixed_reference", "mixed reference frames"),
        ("mixed_layout", "mixed reference frames or stored sample layouts"),
        ("mixed_time", "mixed temporal or echo indices"),
        ("mixed_geometry", "drifting origins"),
        ("size", "exceeds Maximum volume MiB"),
    ],
)
def test_dicom_stack_rejects_incompatible_or_overbudget_series_before_decoding(
    tmp_path, defect, message, monkeypatch,
):
    def unexpected(*args, **kwargs):
        pytest.fail("Unqualified stack reached pixel decoding")

    monkeypatch.setattr(pydicom_series, "_decode_slice", unexpected)
    _synthetic(tmp_path, defect)
    block = _assemble(tmp_path, _selected(tmp_path), maximum_volume_mib=1)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


def test_forged_duplicate_and_stale_manifest_members_are_rejected(tmp_path):
    _synthetic(tmp_path)
    selection = _selected(tmp_path)
    forged = deepcopy(selection)
    forged["members"][1]["filename"] = "../other.dcm"
    block = _assemble(tmp_path, forged)
    assert block.state == "error" and "must be a filename" in block.error

    duplicate = deepcopy(selection)
    duplicate["members"][1] = deepcopy(duplicate["members"][0])
    block = _assemble(tmp_path, duplicate)
    assert block.state == "error" and "duplicate filenames or SOP" in block.error

    path = tmp_path / selection["members"][0]["filename"]
    dataset = pydicom.dcmread(path)
    dataset.SOPInstanceUID = "2.25.12345"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    block = _assemble(tmp_path, selection)
    assert block.state == "error" and "does not match the selected DICOM identity" in block.error
    assert not block.current_emissions


def test_file_changed_after_its_slice_was_read_invalidates_the_whole_volume(tmp_path, monkeypatch):
    _synthetic(tmp_path)
    selection = _selected(tmp_path)
    read = pydicom_series._decode_slice
    names = []

    def changed(section, shape):
        pixels = read(section, shape)
        names.append(section.path.name)
        if len(names) == 1:
            meta = section.path.stat()
            os.utime(section.path, ns=(meta.st_atime_ns, meta.st_mtime_ns + 10_000_000_000))
        return pixels

    monkeypatch.setattr(pydicom_series, "_decode_slice", changed)
    block = _assemble(tmp_path, selection)
    assert len(names) == 3
    assert block.state == "error" and "changed during acquisition" in block.error
    assert not block.current_emissions

def test_saved_mixed_series_replays_after_save_as_and_matches_native_voxels(tmp_path):
    copy = tmp_path / "mixed.json"
    original = EXAMPLE / "mixed_classic_series/assemble_mixed_series.json"
    with ProjectSession.open(original) as session:
        session.save(copy)
    with ProjectSession.open(copy) as session:
        assert session.run()["passed"]
        outputs = session.graph.blocks["volume"].last_result.outputs
        names = [f"baseline-{number:02}.dcm" for number in (6, 5, 4)]
        assert [plane["filename"] for plane in outputs["planes"]] == names
        assert [plane["transfer_syntax_uid"] for plane in outputs["planes"]] == [
            pydicom.uid.RLELossless, pydicom.uid.RLELossless, pydicom.uid.ImplicitVRLittleEndian,
        ]
        expected = [pydicom.pixels.pixel_array(DATA / name, raw=True) for name in names]
        np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)
        assert session.graph.blocks["review"].state == "pass"


@pytest.mark.parametrize(
    ("sizes", "limits", "message"),
    [
        ((1_048_578, 66), {"maximum_encoded_frame_mib": 1}, "Maximum encoded frame MiB"),
        ((614_400, 614_400), {"maximum_encoded_volume_mib": 1}, "Maximum encoded volume MiB"),
    ],
)
def test_mixed_series_checks_rle_limits_before_decoding_any_slice(
    tmp_path, monkeypatch, sizes, limits, message,
):
    _synthetic(tmp_path)
    for filename, size in zip(("a", "m.dcm"), sizes, strict=True):
        path = tmp_path / filename
        dataset = pydicom.dcmread(path)
        dataset.file_meta.TransferSyntaxUID = pydicom.uid.RLELossless
        dataset.PixelData = pydicom.encaps.encapsulate([bytes(size)])
        dataset["PixelData"].VR = "OB"
        pydicom.dcmwrite(path, dataset, enforce_file_format=True)

    def unexpected(*args, **kwargs):
        pytest.fail("A slice was decoded before the compressed byte limits were checked")

    monkeypatch.setattr(pydicom_series, "_decode_slice", unexpected)
    block = _assemble(tmp_path, _selected(tmp_path), **limits)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


def test_malformed_rle_slice_does_not_emit_a_partial_mixed_series(tmp_path, monkeypatch):
    _synthetic(tmp_path)
    path = tmp_path / "a"
    dataset = pydicom.dcmread(path)
    dataset.compress(pydicom.uid.RLELossless, encoding_plugin="pydicom", generate_instance_uid=False)
    fragment, = pydicom.encaps.generate_frames(dataset.PixelData)
    # A 128-byte repeated run cannot fit the three-pixel row.
    dataset.PixelData = pydicom.encaps.encapsulate([fragment[:64] + b"\x81\x03" + fragment[66:]])
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    decode = pydicom_series._decode_slice
    attempts = []

    def observe(section, shape):
        attempts.append(section.path.name)
        return decode(section, shape)

    monkeypatch.setattr(pydicom_series, "_decode_slice", observe)
    block = _assemble(tmp_path, _selected(tmp_path))
    assert attempts == ["z.dcm", "a"]
    assert block.state == "error" and "run exceeds its declared row width" in block.error
    assert not block.current_emissions