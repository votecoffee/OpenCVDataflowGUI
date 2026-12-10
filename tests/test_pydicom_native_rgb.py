"""Qualify native DICOM RGB planes, endianness, padding, and budgets."""

from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/Optional packages/pydicom/native_rgb"
VOLUME = EXAMPLE / "native_planar_rgb_volume.dcm"


def _frame(path, **settings):
    block = builtin_registry().create("input.pydicom_frame", parameters={"path": str(path), **settings})
    block.execute({})
    return block


def _plain_samples(values, planar):
    return (values if planar == 0 else values.transpose(0, 3, 1, 2)).tobytes()


def _write_frame_fixture(path, syntax, vr, planar):
    dataset = pydicom.dcmread(VOLUME, stop_before_pixels=True)
    dataset.Rows, dataset.Columns, dataset.NumberOfFrames = 1, 3, 3
    dataset.PlanarConfiguration = planar
    dataset.file_meta.TransferSyntaxUID = syntax
    dataset.PerFrameFunctionalGroupsSequence.append(dataset.PerFrameFunctionalGroupsSequence[0])
    values = np.arange(27, dtype=np.uint8).reshape(3, 1, 3, 3) * 7
    pixel_data = _plain_samples(values, planar)
    if syntax == pydicom.uid.ExplicitVRBigEndian and vr == "OW":
        words = np.frombuffer(pixel_data + b"\0", dtype="<u2").byteswap()
        pixel_data = words.tobytes()
    dataset.PixelData = pixel_data
    dataset["PixelData"].VR = vr
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    return values


@pytest.mark.parametrize("planar", [0, 1])
@pytest.mark.parametrize(
    ("syntax", "vr"),
    [
        (pydicom.uid.ExplicitVRLittleEndian, "OB"),
        (pydicom.uid.ImplicitVRLittleEndian, "OW"),
        (pydicom.uid.ExplicitVRBigEndian, "OB"),
        (pydicom.uid.ExplicitVRBigEndian, "OW"),
    ],
)
def test_selected_native_rgb_odd_frame_handles_channel_and_word_layout(tmp_path, syntax, vr, planar):
    path = tmp_path / "native.dcm"
    values = _write_frame_fixture(path, syntax, vr, planar)
    for number in (1, 2, 3):
        block = _frame(path, frame_number=number)
        assert block.state == "pass", block.error
        out = block.last_result.outputs
        np.testing.assert_array_equal(sitk.GetArrayFromImage(out["image"].image)[0], values[number - 1])
        assert out["frame"]["sample_domain"] == "stored"
        assert out["frame"]["source_planar_configuration"] == planar


def test_saved_native_rgb_volume_replays_planar_bytes_exactly(tmp_path):
    path = tmp_path / "copy.json"
    with ProjectSession.open(EXAMPLE / "review_native_rgb_volume.json") as session:
        session.save(path)
    with ProjectSession.open(path) as session:
        assert session.run()["passed"]
        result = session.graph.blocks["volume"].last_result.outputs
        review = session.graph.blocks["review"].last_result.outputs
        dataset = pydicom.dcmread(VOLUME)
        exact = np.frombuffer(dataset.PixelData, dtype=np.uint8).reshape(2, 3, 51, 75)
        expected = exact[::-1].transpose(0, 2, 3, 1)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(result["image"].image), expected)
        np.testing.assert_array_equal(review["image"], expected[0])
        assert review["image"].color_format == "rgb"
        assert result["info"]["sample_domain"] == "stored"
        assert result["info"]["source_planar_configuration"] == 1
        assert result["info"]["grid"]["origin_xyz"] == [40, -25, 12]
        assert result["info"]["grid"]["spacing_xyz"] == [0.5, 0.75, 2.5]
        assert [plane["frame_number"] for plane in result["planes"]] == [2, 1]


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("missing_planar", "Planar Configuration 0 or 1"),
        ("bad_planar", "Planar Configuration 0 or 1"),
        ("unsupported_color", "unsigned 8-bit RGB"),
        ("signed_color", "unsigned 8-bit RGB"),
        ("wrong_pixel_length", "does not match the declared frame layout"),
        ("byte_budget", "exceeds Maximum frame MiB"),
    ],
)
def test_invalid_native_color_does_not_reach_pixel_decoder(tmp_path, monkeypatch, defect, message):
    def unexpected(*args):
        pytest.fail("Invalid native RGB metadata reached the pixel decoder")

    monkeypatch.setattr(pydicom.pixels, "get_decoder", unexpected)
    dataset = pydicom.dcmread(VOLUME)
    if defect == "missing_planar":
        del dataset.PlanarConfiguration
    elif defect == "bad_planar":
        dataset.PlanarConfiguration = 2
    elif defect == "unsupported_color":
        dataset.PhotometricInterpretation = "YBR_FULL"
    elif defect == "signed_color":
        dataset.PixelRepresentation = 1
    elif defect == "wrong_pixel_length":
        dataset.PixelData = dataset.PixelData[:-2]
    else:
        dataset.Rows, dataset.Columns = 600, 600
    path = tmp_path / "invalid.dcm"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    block = _frame(path, maximum_frame_mib=1)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions
