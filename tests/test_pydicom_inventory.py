from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.payloads import NO_VALUE

pydicom = pytest.importorskip("pydicom")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/Optional packages/pydicom"
SERIES = ROOT / "examples/SimpleITK Tools/dicom_series/data"
BASELINE = "2.25.312635768893582507217573511969156430838"
FOLLOWUP = "2.25.40190568475022329037174587885669660052"


def _inventory(path, **parameters):
    block = builtin_registry().create(
        "input.pydicom_inventory", parameters={"directory": str(path), **parameters}
    )
    return block, block.execute({})


def test_saved_project_inventory_uid_drives_gdcm_and_preserves_pixel_values(tmp_path):
    sitk = pytest.importorskip("SimpleITK")
    copy = tmp_path / "inventory.json"
    with ProjectSession.open(EXAMPLE / "inventory_series.json") as session:
        session.save(copy)
    with ProjectSession.open(copy) as session:
        assert session.run()["passed"]
        inventory = session.graph.blocks["inventory"].last_result.outputs
        assert [(row["series_uid"], row["instance_count"], row["frame_count"])
                for row in inventory["catalog"]["series"]] == [(BASELINE, 7, 7), (FOLLOWUP, 7, 7)]
        assert inventory["series_uid"] == BASELINE
        assert [row["filename"] for row in inventory["selected"]["members"]] == [
            f"baseline-{number:02}.dcm" for number in range(1, 8)
        ]
        result = session.graph.blocks["volume"].last_result.outputs
        assert result["info"]["series_uid"] == BASELINE
        # The reader applies physical order, which is the reverse of filename order here.
        expected = np.stack([
            pydicom.pixels.pixel_array(SERIES / f"baseline-{number:02}.dcm", raw=True)
            for number in range(7, 0, -1)
        ])
        np.testing.assert_array_equal(sitk.GetArrayFromImage(result["image"].image), expected)
        assert session.graph.blocks["review"].state == "pass"

        session.graph.blocks["inventory"].parameters["series_uid"] = FOLLOWUP
        session.graph.blocks["volume"].parameters["series_uid"] = BASELINE
        assert session.run()["passed"]
        assert session.graph.blocks["volume"].last_result.outputs["info"]["series_uid"] == FOLLOWUP


def test_flat_inventory_admits_extensionless_multiframe_and_rejects_bad_headers(tmp_path):
    dataset = pydicom.dcmread(EXAMPLE / "p40_two_frame_excerpt.dcm")
    uid = str(dataset.SeriesInstanceUID)
    dataset.PatientName = "Test^Ignored"
    # Pixel values exceed the header budget. Inventory never interprets or validates their length.
    dataset.PixelData = bytes(2 * 1024**2)
    pydicom.dcmwrite(tmp_path / "instance", dataset, enforce_file_format=True)
    (tmp_path / "notes.txt").write_text("unrelated", encoding="utf-8")
    (tmp_path / "broken").write_bytes(bytes(128) + b"DICM")
    (tmp_path / "nested").mkdir()
    copyfile(SERIES / "baseline-01.dcm", tmp_path / "nested" / "excluded.dcm")

    block, result = _inventory(tmp_path, maximum_header_mib=1)
    assert block.state == "pass", block.error
    assert result.outputs["selected"] is NO_VALUE and result.outputs["series_uid"] is NO_VALUE
    catalog = result.outputs["catalog"]
    assert catalog["counts"] == {
        "entries": 4, "skipped": 1, "non_dicom": 1, "rejected": 1, "image_instances": 1,
    }
    assert catalog["rejected_examples"][0]["filename"] == "broken"
    assert catalog["series"][0]["series_uid"] == uid
    assert catalog["series"][0]["frame_count"] == 2
    assert catalog["series"][0]["multi_frame_instances"] == 1
    assert "Ignored" not in str(catalog)

    block, result = _inventory(tmp_path, maximum_entries=3)
    assert result is None and "Maximum entries" in block.error
    assert not block.current_emissions

    block, result = _inventory(tmp_path, series_uid=BASELINE)
    assert block.state == "fail" and result.outputs["catalog"]["series"]
    assert result.fail_reasons[0]["code"] == "dicom_series_not_found"
    assert result.outputs["series_uid"] is NO_VALUE


def test_duplicate_sop_identity_and_reused_series_uid_block_selection(tmp_path):
    first = SERIES / "baseline-01.dcm"
    copyfile(first, tmp_path / "first")
    copyfile(first, tmp_path / "copy")
    other = pydicom.dcmread(SERIES / "followup-01.dcm")
    other.SeriesInstanceUID = BASELINE
    pydicom.dcmwrite(tmp_path / "other_study.dcm", other, enforce_file_format=True)

    block, result = _inventory(tmp_path, series_uid=BASELINE)
    assert block.state == "fail"
    assert result.fail_reasons[0]["code"] == "dicom_series_identity_conflict"
    assert result.outputs["selected"] is NO_VALUE and result.outputs["series_uid"] is NO_VALUE
    record = result.outputs["catalog"]["series"][0]
    assert len(record["study_uids"]) == 2 and record["selectable"] is False
    assert record["repeated_sop_instance_uids"] == [
        str(pydicom.dcmread(first, stop_before_pixels=True).SOPInstanceUID)
    ]

def test_cancelled_scan_does_not_emit_a_partial_catalog():
    block = builtin_registry().create(
        "input.pydicom_inventory", parameters={"directory": str(SERIES)}
    )
    callbacks = iter([False, False, True])
    result = block.execute({}, cancelled=lambda: next(callbacks, True))
    assert block.state == "waiting"
    assert result.outputs["catalog"] is NO_VALUE
    assert result.outputs["series_uid"] is NO_VALUE
