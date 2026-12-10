"""Qualify DICOM JPEG-LS sample fidelity, encapsulation and pre-decode limits."""

import runpy
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/Optional packages/pydicom"
JPEG_LS = EXAMPLE / "jpeg_ls/p40_two_frame_jpegls.dcm"
PROJECT = EXAMPLE / "jpeg_ls/decode_jpegls_frame.json"
NATIVE = EXAMPLE / "p40_two_frame_excerpt.dcm"
CLASSIC = ROOT / "examples/SimpleITK Tools/dicom_series/data/baseline-06.dcm"


def _decode(path, **settings):
    block = builtin_registry().create(
        "input.pydicom_frame", parameters={"path": str(path), **settings},
    )
    block.execute({})
    return block


def _write(path, source, fragments, *, table="basic", parts=1):
    dataset = pydicom.dcmread(source)
    dataset.file_meta.TransferSyntaxUID = pydicom.uid.JPEGLSLossless
    if table == "extended":
        dataset.PixelData, dataset.ExtendedOffsetTable, dataset.ExtendedOffsetTableLengths = (
            pydicom.encaps.encapsulate_extended(fragments)
        )
    else:
        dataset.PixelData = pydicom.encaps.encapsulate(
            fragments, fragments_per_frame=parts, has_bot=table == "basic",
        )
    dataset["PixelData"].VR = "OB"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)


def test_saved_jpegls_project_preserves_both_original_frames_after_save_as(tmp_path):
    pytest.importorskip("gdcm")
    copy = tmp_path / "review.json"
    with ProjectSession.open(PROJECT) as session:
        session.save(copy)
    with ProjectSession.open(copy) as session:
        expected = pydicom.pixels.pixel_array(NATIVE, raw=True)
        block = session.graph.blocks["selected"]
        for frame in (2, 1):
            block.parameters["frame_number"] = frame
            assert session.run()["passed"]
            outputs = block.last_result.outputs
            np.testing.assert_array_equal(
                sitk.GetArrayFromImage(outputs["image"].image)[0], expected[frame - 1]
            )
            assert outputs["header"]["transfer_syntax"]["uid"] == pydicom.uid.JPEGLSLossless
            assert outputs["frame"]["grid"]["origin_xyz"] == [116, -123, 81 + frame]
            assert session.graph.blocks["review"].state == "pass"


@pytest.mark.parametrize(("signed", "stored"), [(False, 8), (True, 12)])
def test_jpegls_round_trips_unsigned_byte_and_signed_narrow_samples(tmp_path, signed, stored):
    pytest.importorskip("gdcm")
    encode = runpy.run_path(str(EXAMPLE / "make_jpegls_fixture.py"))["encode_fragments"]
    native = tmp_path / "native.dcm"
    encoded = tmp_path / "compressed.dcm"
    dataset = pydicom.dcmread(CLASSIC)
    dataset.BitsAllocated = 16 if signed else 8
    dataset.BitsStored, dataset.HighBit = stored, stored - 1
    dataset.PixelRepresentation = int(signed)
    if signed:
        samples = np.array([[-2048, -7, 0], [1, 800, 2047]], dtype=np.int16)
        expected = samples.repeat(8, axis=0).repeat(8, axis=1)
        packed = (expected & 0xFFF).astype("<u2")
        dataset.PixelData = packed.tobytes()
        # pyjpegls==1.5.1: jpeg_ls.encode_array(packed) writes a 12-bit codestream.
        # GDCM's encoder writes a 16-bit header for this narrow native layout.
        fragments = [bytes.fromhex(
            "ffd8fff7000b0c0010001801011100ffda0008010100000000000000001ffd810410842000"
            "0000003fe1028140a05028140a17fc0e60660f105c3a4270e1078e10f1c21e3843c60ffc"
            "8282828282828000000000336505050101010100000000007ff20202020202040805389ce"
            "11e708f38479c23ce11e708f3ffd9"
        )]
    else:
        expected = np.array([[0, 1, 15], [128, 254, 255]], dtype=np.uint8)
        dataset.PixelData = expected.tobytes()
    dataset.Rows, dataset.Columns = expected.shape
    pydicom.dcmwrite(native, dataset, enforce_file_format=True)
    if not signed:
        fragments = encode(native)
    _write(encoded, native, fragments, table="empty", parts=2)
    block = _decode(encoded)
    assert block.state == "pass", block.error
    np.testing.assert_array_equal(sitk.GetArrayFromImage(block.last_result.outputs["image"].image)[0], expected)


@pytest.mark.parametrize(("table", "parts"), [("basic", 2), ("extended", 1), ("empty", 1)])
def test_selects_only_requested_frame_with_each_index_mode(tmp_path, table, parts):
    pytest.importorskip("gdcm")
    dataset = pydicom.dcmread(JPEG_LS)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    path = tmp_path / "selected.dcm"
    # Neighboring frames need a valid envelope only. Their codestreams are skipped.
    _write(path, JPEG_LS, [bytes(len(first)), second], table=table, parts=parts)
    block = _decode(path, frame_number=2)
    assert block.state == "pass", block.error
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True, index=1)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(block.last_result.outputs["image"].image)[0], expected)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("shape", "dimensions or precision differ"),
        ("near", "one lossless monochrome scan"),
        ("extra_scan", "one complete scan and end marker"),
        ("size", "exceeds Maximum encoded MiB"),
        ("table", "split frames need a populated offset table"),
    ],
)
def test_bad_jpegls_frames_never_reach_gdcm(tmp_path, monkeypatch, defect, message):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid JPEG-LS data reached GDCM")

    monkeypatch.setattr(
        decoders, "JPEGLSLosslessDecoder",
        SimpleNamespace(available_plugins=("gdcm",), as_array=unexpected),
    )
    dataset = pydicom.dcmread(JPEG_LS)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    if defect == "shape":
        prefix = second.index(b"\xff\xf7") + 5
        second = second[:prefix] + struct.pack(">H", 32768) + second[prefix + 2:]
    elif defect == "near":
        index = second.index(b"\xff\xda") + 7
        second = second[:index] + b"\x02" + second[index + 1:]
    elif defect == "extra_scan":
        second = second[:-2] + b"\xff\xf7" + second[-2:]
    elif defect == "size":
        second = bytes(1024**2 + 2)
    path = tmp_path / "malformed.dcm"
    if defect == "table":
        _write(path, JPEG_LS, [first, second], table="empty", parts=2)
    else:
        _write(path, JPEG_LS, [first, second])
    block = _decode(path, frame_number=2, maximum_encoded_mib=1)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


def test_missing_jpegls_codec_has_an_actionable_error(monkeypatch):
    from pydicom.pixels import decoders

    monkeypatch.setattr(decoders, "JPEGLSLosslessDecoder", SimpleNamespace(available_plugins=()))
    block = _decode(JPEG_LS)
    assert block.state == "error" and 'pip install ".[dicom-jpegls]"' in block.error


def _assemble_volume(path, **settings):
    block = builtin_registry().create(
        "input.pydicom_volume", parameters={"path": str(path), **settings},
    )
    block.execute({})
    return block


def _assemble_series(type_id, path, series_uid):
    registry = builtin_registry()
    inventory = registry.create(
        "input.pydicom_inventory", parameters={"directory": str(path), "series_uid": str(series_uid)},
    )
    receipt = inventory.execute({})
    assert inventory.state == "pass", inventory.error
    block = registry.create(type_id, parameters={"directory": str(path)})
    block.execute({"selected": receipt.outputs["selected"]})
    assert block.state == "pass", block.error
    return block.last_result.outputs


def test_saved_jpegls_volume_replays_after_save_as_and_matches_native_voxels(tmp_path):
    pytest.importorskip("gdcm")
    copy = tmp_path / "volume.json"
    original = EXAMPLE / "jpeg_ls/assemble_jpegls_volume.json"
    with ProjectSession.open(original) as session:
        session.save(copy)
    with ProjectSession.open(copy) as session:
        assert session.run()["passed"]
        outputs = session.graph.blocks["volume"].last_result.outputs
        expected = pydicom.pixels.pixel_array(NATIVE, raw=True)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)
        assert outputs["info"]["grid"]["size_xyz"] == [64, 56, 2]
        assert [plane["frame_number"] for plane in outputs["planes"]] == [1, 2]


def test_jpegls_volume_reorders_split_fragment_frames_by_patient_position(tmp_path):
    pytest.importorskip("gdcm")
    path = tmp_path / "split.dcm"
    dataset = pydicom.dcmread(JPEG_LS)
    frames = list(pydicom.encaps.generate_frames(dataset.PixelData))
    _write(path, JPEG_LS, frames, parts=2)
    reordered = pydicom.dcmread(path)
    frame_groups = reordered.PerFrameFunctionalGroupsSequence
    reordered.PerFrameFunctionalGroupsSequence = [frame_groups[1], frame_groups[0]]
    pydicom.dcmwrite(path, reordered, enforce_file_format=True)
    block = _assemble_volume(path)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True)[::-1]
    np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)
    assert [plane["frame_number"] for plane in outputs["planes"]] == [2, 1]


def test_classic_series_mixes_native_and_jpegls_without_changing_samples(tmp_path):
    pytest.importorskip("gdcm")
    baseline = CLASSIC.with_name("baseline-07.dcm")
    first, _ = pydicom.encaps.generate_frames(pydicom.dcmread(JPEG_LS).PixelData)
    _write(tmp_path / "encoded.dcm", baseline, [first], table="empty", parts=2)
    (tmp_path / "native.dcm").write_bytes(CLASSIC.read_bytes())
    series_uid = pydicom.dcmread(CLASSIC, stop_before_pixels=True).SeriesInstanceUID
    outputs = _assemble_series("input.pydicom_series", tmp_path, series_uid)
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)
    assert [plane["transfer_syntax_uid"] for plane in outputs["planes"]] == [
        pydicom.uid.JPEGLSLossless, pydicom.uid.ImplicitVRLittleEndian,
    ]


def test_enhanced_concatenation_mixes_jpegls_and_rle_parts(tmp_path):
    pytest.importorskip("gdcm")
    parts = EXAMPLE / "enhanced_concatenation/data"
    first, _ = pydicom.encaps.generate_frames(pydicom.dcmread(JPEG_LS).PixelData)
    _write(tmp_path / "part_b.dcm", parts / "part_b.dcm", [first], parts=3)
    (tmp_path / "part_a.dcm").write_bytes((parts / "part_a.dcm").read_bytes())
    series_uid = pydicom.dcmread(parts / "part_a.dcm", stop_before_pixels=True).SeriesInstanceUID
    outputs = _assemble_series("input.pydicom_concatenation", tmp_path, series_uid)
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)
    assert [plane["concatenation_frame_number"] for plane in outputs["planes"]] == [1, 2]
    assert [plane["transfer_syntax_uid"] for plane in outputs["planes"]] == [
        pydicom.uid.JPEGLSLossless, pydicom.uid.RLELossless,
    ]


@pytest.mark.parametrize(
    ("sizes", "limits", "message"),
    [
        ((1_048_578, 66), {"maximum_encoded_frame_mib": 1}, "Maximum encoded frame MiB"),
        ((614_400, 614_400), {"maximum_encoded_volume_mib": 1}, "Maximum encoded volume MiB"),
    ],
)
def test_jpegls_stack_caps_encoded_bytes_across_fragments_before_decoding(
    tmp_path, monkeypatch, sizes, limits, message,
):
    from opencv_dataflow import pydicom_volume
    from pydicom.pixels import decoders

    def unexpected(*args):
        pytest.fail("A fragment was decoded before the compressed byte limits were checked")

    monkeypatch.setattr(
        decoders, "JPEGLSLosslessDecoder", SimpleNamespace(available_plugins=("gdcm",)),
    )
    monkeypatch.setattr(pydicom_volume, "read_compressed_frame", unexpected)
    path = tmp_path / "over_budget.dcm"
    _write(path, JPEG_LS, [bytes(size) for size in sizes], parts=2)
    block = _assemble_volume(path, **limits)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


def test_malformed_later_jpegls_scan_does_not_emit_a_partial_volume(tmp_path):
    pytest.importorskip("gdcm")
    path = tmp_path / "bad.dcm"
    first, second = pydicom.encaps.generate_frames(pydicom.dcmread(JPEG_LS).PixelData)
    _write(path, JPEG_LS, [first, second[:-2] + b"\xff\xf7"])
    block = _assemble_volume(path)
    assert block.state == "error" and "one complete scan and end marker" in block.error
    assert not block.current_emissions
