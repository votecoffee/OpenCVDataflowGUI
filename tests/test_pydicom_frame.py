import struct
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/Optional packages/pydicom"
CLASSIC = ROOT / "examples/SimpleITK Tools/dicom_series/data/baseline-06.dcm"


def _decode(path, **settings):
    block = builtin_registry().create(
        "input.pydicom_frame", parameters={"path": str(path), **settings}
    )
    block.execute({})
    return block


def test_real_slice_matches_enhanced_frame_and_runs_after_save_as(tmp_path):
    copy = tmp_path / "decode.json"
    with ProjectSession.open(EXAMPLE / "decode_frame.json") as session:
        session.save(copy)
    with ProjectSession.open(copy) as session:
        assert session.run()["passed"]
        outputs = session.graph.blocks["selected"].last_result.outputs
        expected = pydicom.pixels.pixel_array(CLASSIC, raw=True)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image)[0], expected)
        frame = outputs["frame"]
        assert frame["sample_domain"] == "stored"
        assert frame["grid"]["origin_xyz"] == [116, -123, 83]
        assert frame["provenance"]["ImagePositionPatient"] == "per_frame"
        assert frame["provenance"]["PixelSpacing"] == "shared"
        preview = session.graph.blocks["review"].last_result.outputs["preview"]
        assert preview.shape[:2] == expected.shape and np.ptp(preview) > 0
    classic = _decode(CLASSIC)
    assert classic.state == "pass", classic.error
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(classic.last_result.outputs["image"].image)[0], expected
    )


def test_selected_native_frame_preserves_signed_samples_and_oblique_grid(tmp_path, monkeypatch):
    from pydicom.pixels.decoders.base import DecodeRunner

    dataset = pydicom.dcmread(CLASSIC)
    dataset.Rows, dataset.Columns = 2, 3
    dataset.NumberOfFrames = 257
    dataset.PhotometricInterpretation = "MONOCHROME1"
    dataset.BitsStored, dataset.HighBit = 12, 11
    dataset.PixelSpacing = [0.7, 0.4]
    dataset.ImagePositionPatient = [15, -9, 40]
    dataset.ImageOrientationPatient = [0, 1, 0, -0.6, 0, 0.8]
    dataset.SliceThickness = 6
    if "SpacingBetweenSlices" in dataset:
        del dataset.SpacingBetweenSlices
    dataset.RescaleSlope, dataset.RescaleIntercept = 2, -1024
    dataset.WindowCenter, dataset.WindowWidth = 50, 120
    expected = np.array([[-2048, -7, 0], [1, 800, 2047]], dtype=np.int16)
    stored = np.bitwise_and(expected, 0xFFF).astype("<u2").tobytes()
    dataset.PixelData = bytes(256 * len(stored)) + stored
    path = tmp_path / "oblique.dcm"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)

    reads = []
    get_data = DecodeRunner.get_data

    def observe(runner, source, offset, length):
        reads.append((offset - source.tell(), length))
        return get_data(runner, source, offset, length)

    monkeypatch.setattr(DecodeRunner, "get_data", observe)
    block = _decode(path, frame_number=257)
    assert block.state == "pass", block.error
    assert reads == [(256 * len(stored), len(stored))]
    outputs = block.last_result.outputs
    image, frame = outputs["image"], outputs["frame"]
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image.image), expected[None, ...])
    assert image.image.GetSize() == (3, 2, 1)
    assert image.image.GetSpacing() == (0.4, 0.7, 1.0)
    assert frame["z_spacing_source"] == "singleton_1_mm"
    assert frame["attributes"]["SliceThickness"] == 6
    assert frame["attributes"]["RescaleSlope"] == 2
    assert frame["attributes"]["RescaleIntercept"] == -1024
    assert frame["attributes"]["WindowCenter"] == 50
    assert image.metadata["medical_dicom_frame"] == frame
    np.testing.assert_allclose(image.image.TransformIndexToPhysicalPoint((2, 1, 0)),
                               (14.58, -8.2, 40.56))


def test_big_endian_odd_frame_uses_word_order_and_value_padding(tmp_path):
    dataset = pydicom.dcmread(CLASSIC)
    dataset.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRBigEndian
    dataset.Rows, dataset.Columns = 1, 3
    dataset.NumberOfFrames = 3
    dataset.BitsAllocated, dataset.BitsStored, dataset.HighBit = 8, 8, 7
    dataset.PixelRepresentation = 0
    dataset.PixelData = b"\x02\x01\x04\x03\x06\x05\x08\x07\x00\x09"
    dataset["PixelData"].VR = "OW"
    path = tmp_path / "big.dcm"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    for number in (1, 2, 3):
        block = _decode(path, frame_number=number)
        assert block.state == "pass", block.error
        assert sitk.GetArrayFromImage(block.last_result.outputs["image"].image).tolist() == [
            [[number * 3 - 2, number * 3 - 1, number * 3]]
        ]


def test_incomplete_unsafe_or_unsupported_frame_has_no_emissions(tmp_path):
    dataset = pydicom.dcmread(CLASSIC)
    path = tmp_path / "bad.dcm"

    def rejected(message, **settings):
        block = _decode(path, **settings)
        assert block.state == "error" and message in block.error
        assert not any(block.current_emissions.values())

    raw = CLASSIC.read_bytes()
    path.write_bytes(raw[:-1])
    rejected("Pixel Data is truncated")

    offset = raw.index(b"\xe0\x7f\x10\x00")
    length, = struct.unpack_from("<I", raw, offset + 4)
    path.write_bytes(raw[:offset + 4] + struct.pack("<I", length - 2) + raw[offset + 8:])
    rejected("does not match the declared frame layout")

    dataset.Rows, dataset.Columns = 1024, 1024
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    rejected("Maximum frame MiB", maximum_frame_mib=1)

    dataset = pydicom.dcmread(CLASSIC)
    del dataset.ImagePositionPatient
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    rejected("requires position, orientation and pixel spacing")

    dataset.file_meta.TransferSyntaxUID = pydicom.uid.JPEGLSNearLossless
    dataset.PixelData = pydicom.encaps.encapsulate([b"dummy rle"])
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    rejected("supports native, RLE Lossless or JPEG-LS Lossless transfer syntax")
