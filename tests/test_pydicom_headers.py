import sys
from pathlib import Path

import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry

pydicom = pytest.importorskip("pydicom")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/Optional packages/pydicom"


def _block(path, **settings):
    return builtin_registry().create(
        "input.pydicom_header", parameters={"path": str(path), **settings}
    )


def test_real_dicom_headers_resolve_classic_shared_and_per_frame_values_after_save_as(tmp_path):
    copy_path = tmp_path / "compare_headers.json"
    with ProjectSession.open(EXAMPLE / "compare_headers.json") as session:
        session.save(copy_path)
    with ProjectSession.open(copy_path) as session:
        result = session.run()
        assert result["passed"]
        classic = session.graph.blocks["classic"].last_result.outputs
        enhanced = session.graph.blocks["selected"].last_result.outputs
        assert classic["frame"]["attributes"]["ImagePositionPatient"] == [116, -123, 82]
        assert classic["frame"]["provenance"]["ImagePositionPatient"] == "dataset"
        assert classic["header"]["transfer_syntax"]["name"] == "Implicit VR Little Endian"
        assert enhanced["header"]["transfer_syntax"]["name"] == "Explicit VR Little Endian"
        assert classic["header"]["stored_samples"] == enhanced["header"]["stored_samples"]
        assert enhanced["header"]["stored_samples"]["PixelRepresentation"] == 1
        assert enhanced["frame"]["frame_count"] == 2
        assert enhanced["frame"]["frame_number"] == 2
        attributes = enhanced["frame"]["attributes"]
        assert attributes["ImagePositionPatient"] == [116, -123, 83]
        assert attributes["InStackPositionNumber"] == 2
        assert attributes["PixelSpacing"] == [1, 1]
        assert enhanced["frame"]["provenance"]["ImagePositionPatient"] == "per_frame"
        assert enhanced["frame"]["provenance"]["PixelSpacing"] == "shared"
        assert "PatientName" not in enhanced["header"]["instance"]


def test_header_limit_stops_before_pixel_values_and_rejects_excess_metadata(tmp_path):
    path = tmp_path / "header_only"
    dataset = pydicom.dcmread(EXAMPLE / "p40_two_frame_excerpt.dcm")
    dataset.PatientName = "Fixture^Name"
    dataset.PixelData = bytes(2 * 1024**2)
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    block = _block(path, maximum_header_mib=1)
    block.execute({})
    assert block.state == "pass"
    assert "Fixture" not in str(block.last_result.outputs)
    assert "PixelData" not in str(block.last_result.outputs)

    dataset.add_new((0x0042, 0x0011), "OB", bytes(2 * 1024**2))
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    block.execute({})
    assert block.state == "error" and "Maximum header MiB" in block.error
    assert not any(block.current_emissions.values())


def test_conflicting_groups_frame_count_and_file_meta_are_diagnosed(tmp_path):
    original = EXAMPLE / "p40_two_frame_excerpt.dcm"
    selection = _block(original, frame_number=3)
    selection.execute({})
    assert selection.state == "error" and "1–2" in selection.error

    dataset = pydicom.dcmread(original)
    path = tmp_path / "altered.dcm"
    changed = _block(path)
    dataset.NumberOfFrames = 3
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    changed.execute({})
    assert changed.state == "error" and "Per-frame groups" in changed.error

    dataset.NumberOfFrames = 2
    shared = dataset.SharedFunctionalGroupsSequence[0]
    dataset.PerFrameFunctionalGroupsSequence[0].PixelMeasuresSequence = shared.PixelMeasuresSequence
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    changed.execute({})
    assert changed.state == "error" and "both shared and per-frame groups" in changed.error

    # Write a mismatched media storage identity in place without invoking the writer's UID sync.
    old = str(dataset.SOPInstanceUID).encode("ascii")
    other_uid = old[:-1] + (b"8" if old[-1:] == b"9" else b"9")
    path.write_bytes(path.read_bytes().replace(old, other_uid, 1))
    changed.execute({})
    assert changed.state == "error" and "must match its file meta" in changed.error


def test_dataset_deflate_requires_a_different_read_path(tmp_path):
    path = tmp_path / "deflated.dcm"
    dataset = pydicom.dcmread(EXAMPLE / "p40_two_frame_excerpt.dcm")
    dataset.file_meta.TransferSyntaxUID = pydicom.uid.DeflatedExplicitVRLittleEndian
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    block = _block(path)
    block.execute({})
    assert block.state == "error" and "Deflated datasets" in block.error


def test_registry_loads_and_the_missing_package_has_a_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pydicom", None)
    block = _block(EXAMPLE / "p40_two_frame_excerpt.dcm")
    block.execute({})
    assert block.state == "error" and 'pip install ".[pydicom]"' in block.error
