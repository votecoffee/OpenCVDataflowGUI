"""Verify first-order JPEG Lossless DICOM ingress against exact stored samples."""

import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")
gdcm = pytest.importorskip("gdcm")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/Optional packages/pydicom"
CLASSIC = EXAMPLE.parent.parent / "SimpleITK Tools/dicom_series/data"
SRC = EXAMPLE / "p40_two_frame_excerpt.dcm"
LOSSLESS = EXAMPLE / "jpeg_lossless_sv1/p40_two_frame_jpeg_lossless_sv1.dcm"
SYNTAX = pydicom.uid.JPEGLosslessSV1


def _write(path, dataset, frames):
    dataset.file_meta.TransferSyntaxUID = SYNTAX
    dataset.PixelData = pydicom.encaps.encapsulate(frames, fragments_per_frame=2)
    dataset["PixelData"].VR = "OB"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)


def _frame(path, **settings):
    block = builtin_registry().create("input.pydicom_frame", parameters={"path": str(path), **settings})
    block.execute({})
    return block


def _first_order_jpeg(samples, precision):
    """Create a tiny monochrome SOF3 test stream at its declared precision."""
    rows, cols = samples.shape
    previous = None
    bits = []
    for row in samples.astype(np.int32):
        left = 1 << (precision - 1) if previous is None else int(previous[0])
        for sample in row:
            diff = int(sample) - left
            left = int(sample)
            category = abs(diff).bit_length()
            bits.append(f"{category:05b}")
            if category:
                value = diff if diff > 0 else diff + (1 << category) - 1
                bits.append(f"{value:0{category}b}")
        previous = row
    joined = "".join(bits)
    joined += "1" * (-len(joined) % 8)
    payload = int(joined, 2).to_bytes(len(joined) // 8).replace(b"\xff", b"\xff\0")
    sof = b"\xff\xc3" + struct.pack(">HBHHBBBB", 11, precision, rows, cols, 1, 1, 0x11, 0)
    table = b"\x00" + bytes(4) + bytes((17,)) + bytes(11) + bytes(range(17))
    dht = b"\xff\xc4" + struct.pack(">H", len(table) + 2) + table
    scan = b"\xff\xda\x00\x08\x01\x01\x00\x01\x00\x00"
    return b"\xff\xd8" + sof + dht + scan + payload + b"\xff\xd9"


def test_saved_jpeg_lossless_volume_replays_exact_samples_and_grid(tmp_path):
    saved = tmp_path / "review.json"
    project = EXAMPLE / "jpeg_lossless_sv1/assemble_jpeg_lossless_sv1_volume.json"
    with ProjectSession.open(project) as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        assert session.run()["passed"]
        output = session.graph.blocks["volume"].last_result.outputs
        expected = pydicom.pixels.pixel_array(SRC, raw=True)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(output["image"].image), expected)
        assert output["header"]["transfer_syntax"]["uid"] == SYNTAX
        assert output["info"]["grid"]["origin_xyz"] == [116, -123, 82]
        assert output["info"]["grid"]["spacing_xyz"] == [1, 1, 1]
        assert output["info"]["sample_domain"] == "stored"
        assert session.graph.blocks["review"].state == "pass"


@pytest.mark.parametrize("kind", ["series", "concatenation"])
def test_jpeg_lossless_can_join_matching_native_or_rle_slices(tmp_path, kind):
    if kind == "series":
        source = pydicom.dcmread(CLASSIC / "baseline-07.dcm")
        other = CLASSIC / "baseline-06.dcm"
    else:
        parts = EXAMPLE / "enhanced_concatenation/data"
        source = pydicom.dcmread(parts / "part_b.dcm")
        other = parts / "part_a.dcm"
    first = next(pydicom.encaps.generate_frames(pydicom.dcmread(LOSSLESS).PixelData))
    _write(tmp_path / "selected.dcm", source, [first])
    (tmp_path / other.name).write_bytes(other.read_bytes())
    registry = builtin_registry()
    parameters = {"directory": str(tmp_path)}
    inventory = registry.create(
        "input.pydicom_inventory", parameters={**parameters, "series_uid": str(source.SeriesInstanceUID)},
    )
    selected = inventory.execute({}).outputs["selected"]
    block = registry.create(f"input.pydicom_{kind}", parameters=parameters)
    block.execute({"selected": selected})
    assert block.state == "pass", block.error
    output = block.last_result.outputs
    expected = pydicom.pixels.pixel_array(SRC, raw=True)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(output["image"].image), expected)
    assert output["planes"][0]["transfer_syntax_uid"] == SYNTAX
    assert output["info"]["grid"]["origin_xyz"] == [116, -123, 82]


@pytest.mark.parametrize(("precision", "signed"), [(8, False), (12, False), (12, True)])
def test_selected_jpeg_lossless_uses_declared_precision_and_signedness(tmp_path, precision, signed):
    dataset = pydicom.dcmread(SRC)
    dataset.Rows, dataset.Columns = 2, 3
    dataset.PhotometricInterpretation = "MONOCHROME1"
    dataset.BitsAllocated = 8 if precision == 8 else 16
    dataset.BitsStored, dataset.HighBit, dataset.PixelRepresentation = precision, precision - 1, int(signed)
    mask = (1 << precision) - 1
    words = np.array([[5, mask, 112], [88, 206, (mask + 1) // 2]], dtype=np.uint16)
    expected = words.astype(np.int16 if signed else (np.uint8 if precision == 8 else np.uint16))
    if signed:
        negative = words > mask // 2
        expected[negative] -= mask + 1
    frame = _first_order_jpeg(words, precision)
    path = tmp_path / "selected.dcm"
    _write(path, dataset, [bytes(len(frame)), frame])
    block = _frame(path, frame_number=2)
    assert block.state == "pass", block.error
    output = block.last_result.outputs
    actual = sitk.GetArrayFromImage(output["image"].image)[0]
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    assert output["frame"]["frame_number"] == 2


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("predictor", "predictor 1 and zero point transform"),
        ("point_transform", "predictor 1 and zero point transform"),
        ("sof_type", "unsupported marker"),
        ("precision", "dimensions or precision differ"),
        ("sampling", "1×1 sampling"),
        ("category", "difference categories"),
        ("table_selector", "defined DC table"),
        ("missing_end", "one complete scan and end marker"),
    ],
)
def test_lossless_profile_is_checked_before_gdcm(tmp_path, monkeypatch, defect, message):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("An invalid JPEG Lossless frame reached GDCM")

    monkeypatch.setattr(
        decoders, "JPEGLosslessSV1Decoder",
        SimpleNamespace(available_plugins=("gdcm",), as_array=unexpected),
    )
    dataset = pydicom.dcmread(LOSSLESS)
    source = list(pydicom.encaps.generate_frames(dataset.PixelData))
    encoded = bytearray(source[0].rstrip(b"\0"))
    sof = encoded.index(b"\xff\xc3")
    scan = encoded.index(b"\xff\xda")
    if defect == "predictor":
        encoded[scan + 7] = 2
    elif defect == "point_transform":
        encoded[scan + 9] = 1
    elif defect == "sof_type":
        encoded[sof + 1] = 0xC0
    elif defect == "precision":
        encoded[sof + 4] = 8
    elif defect == "sampling":
        encoded[sof + 11] = 0x21
    elif defect == "category":
        encoded[encoded.index(b"\xff\xc4") + 21] = 17
    elif defect == "table_selector":
        encoded[scan + 6] = 0x01
    else:
        del encoded[-2:]
    path = tmp_path / "invalid.dcm"
    _write(path, dataset, [bytes(encoded), source[1]])
    block = _frame(path)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions
