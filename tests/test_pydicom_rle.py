"""Qualify selected DICOM RLE decoding and bounds before codec execution."""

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
NATIVE = EXAMPLE / "p40_two_frame_excerpt.dcm"
RLE = EXAMPLE / "p40_two_frame_rle.dcm"
CLASSIC = ROOT / "examples/SimpleITK Tools/dicom_series/data/baseline-06.dcm"


def _decode(path, **settings):
    block = builtin_registry().create(
        "input.pydicom_frame", parameters={"path": str(path), **settings}
    )
    block.execute({})
    return block


def _write_rle(path, dataset, fragments, table="basic"):
    if table == "extended":
        dataset.PixelData, dataset.ExtendedOffsetTable, dataset.ExtendedOffsetTableLengths = (
            pydicom.encaps.encapsulate_extended(fragments)
        )
        dataset.EncapsulatedPixelDataValueTotalLength = sum(map(len, fragments))
    else:
        dataset.PixelData = pydicom.encaps.encapsulate(fragments, has_bot=table == "basic")
    dataset["PixelData"].VR = "OB"
    dataset.file_meta.TransferSyntaxUID = pydicom.uid.RLELossless
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)


def test_real_proteas_rle_matches_both_native_frames_and_replays_after_save_as(tmp_path):
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True)
    for n in (1, 2):
        block = _decode(RLE, frame_number=n)
        assert block.state == "pass", block.error
        result = block.last_result.outputs
        assert result["header"]["transfer_syntax"]["uid"] == pydicom.uid.RLELossless
        assert result["frame"]["grid"]["origin_xyz"] == [116, -123, 81 + n]
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(result["image"].image)[0], expected[n - 1]
        )

    destination = tmp_path / "rle_review.json"
    with ProjectSession.open(EXAMPLE / "decode_rle_frame.json") as session:
        session.save(destination)
    with ProjectSession.open(destination) as session:
        assert session.run()["passed"]
        block = session.graph.blocks["review"]
        preview = block.last_result.outputs["preview"]
        assert preview.shape[:2] == (56, 64) and np.ptp(preview) > 0


@pytest.mark.parametrize("table", ["basic", "empty", "extended"])
def test_each_offset_mode_can_select_a_signed_frame_without_decoding_its_neighbors(tmp_path, table):
    dataset = pydicom.dcmread(NATIVE)
    dataset.Rows, dataset.Columns = 2, 3
    expected = np.array([[-2048, -7, 0], [1, 800, 2047]], dtype="<i2")
    packed = ((expected & 0xFFF) | 0x6000).astype("<i2")
    dataset.PixelData = np.stack((packed, packed)).tobytes()
    dataset.compress(
        pydicom.uid.RLELossless, encoding_plugin="pydicom", generate_instance_uid=False
    )
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    dataset.BitsStored, dataset.HighBit = 12, 11
    path = tmp_path / "selected.dcm"
    _write_rle(path, dataset, [bytes(len(first)), second], table)
    block = _decode(path, frame_number=2)
    assert block.state == "pass", block.error
    actual = sitk.GetArrayFromImage(block.last_result.outputs["image"].image)
    np.testing.assert_array_equal(actual[0], expected)


def test_unsigned_byte_frame_handles_run_padding(tmp_path):
    dataset = pydicom.dcmread(CLASSIC)
    dataset.Rows, dataset.Columns = 1, 4
    dataset.BitsAllocated, dataset.BitsStored, dataset.HighBit = 8, 8, 7
    dataset.PixelRepresentation = 0
    dataset.PixelData = bytes([3, 15, 70, 255])
    dataset.compress(pydicom.uid.RLELossless, encoding_plugin="pydicom")
    path = tmp_path / "eight_bit.dcm"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    block = _decode(path)
    assert block.state == "pass", block.error
    assert sitk.GetArrayFromImage(block.last_result.outputs["image"].image).tolist() == [
        [[3, 15, 70, 255]]
    ]


@pytest.mark.parametrize(
    ("fragment", "message"),
    [
        (struct.pack("<16I", 1, 66, *([0] * 14)) + b"\0\x09", "segment offsets"),
        (struct.pack("<16I", 1, 64, *([0] * 14)) + b"\x81\x09", "row width"),
        (struct.pack("<16I", 1, 64, *([0] * 14)) + b"\x01\x09", "truncated run"),
        (struct.pack("<16I", 1, 64, *([0] * 14)) + b"\0\x09\0\x08", "trailing runs"),
        (bytes(1024**2 + 2), "Maximum encoded MiB"),
    ],
)
def test_malformed_or_excessive_rle_never_reaches_decoder(tmp_path, monkeypatch, fragment, message):
    from pydicom.pixels.decoders.base import Decoder

    def unexpected(*args, **kwargs):
        pytest.fail("Malformed RLE reached the decoder")

    monkeypatch.setattr(Decoder, "as_array", unexpected)
    dataset = pydicom.dcmread(CLASSIC)
    dataset.Rows, dataset.Columns = 1, 1
    dataset.BitsAllocated, dataset.BitsStored, dataset.HighBit = 8, 8, 7
    path = tmp_path / "bad.dcm"
    _write_rle(path, dataset, [fragment])
    block = _decode(path, maximum_encoded_mib=1)
    assert block.state == "error" and message in block.error
    assert not any(block.current_emissions.values())


def test_conflicting_frame_offset_and_truncated_encapsulation_are_rejected(tmp_path):
    raw = RLE.read_bytes()
    pixel_header = b"\xe0\x7f\x10\x00OB\0\0\xff\xff\xff\xff"
    second_offset = raw.index(pixel_header) + len(pixel_header) + 8 + 4
    bad_offset = raw[:second_offset] + b"\0\0\0\0" + raw[second_offset + 4:]
    path = tmp_path / "bad.dcm"
    path.write_bytes(bad_offset)
    assert "offset does not match" in _decode(path, frame_number=2).error
    path.write_bytes(raw[:-1])
    assert "truncated" in _decode(path, frame_number=2).error