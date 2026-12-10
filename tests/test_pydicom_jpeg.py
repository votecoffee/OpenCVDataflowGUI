"""Qualify unsigned DICOM JPEG Baseline samples and malformed-frame handling."""

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/Optional packages/pydicom"
BASELINE = EXAMPLE / "jpeg_baseline/p40_two_frame_jpeg_baseline.dcm"
COLOR = EXAMPLE / "jpeg_baseline/color_swatches.dcm"
ORIGINAL = EXAMPLE / "p40_two_frame_excerpt.dcm"
CLASSIC = ROOT / "examples/SimpleITK Tools/dicom_series/data/baseline-06.dcm"
SYNTAX = pydicom.uid.JPEGBaseline8Bit


def _write_jpeg(path, dataset, frames, *, fragments=1):
    dataset.file_meta.TransferSyntaxUID = SYNTAX
    dataset.PixelData = pydicom.encaps.encapsulate(frames, fragments_per_frame=fragments)
    dataset["PixelData"].VR = "OB"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)


def _frame(path, **parameters):
    block = builtin_registry().create("input.pydicom_frame", parameters={"path": str(path), **parameters})
    block.execute({})
    return block


def _eight_bit(dataset):
    dataset.BitsAllocated = dataset.BitsStored = 8
    dataset.HighBit, dataset.PixelRepresentation = 7, 0


def _color_jpeg(photometric, subsampling, *, markers="default"):
    with BytesIO() as buffer:
        Image.new("RGB", (31, 19), (219, 33, 87)).save(
            buffer, "JPEG", quality=95, subsampling=subsampling, keep_rgb=photometric == "RGB",
        )
        encoded = buffer.getvalue()
    if markers == "markerless":
        first_segment_length = int.from_bytes(encoded[4:6], "big")
        assert encoded[2:4] in (b"\xff\xe0", b"\xff\xee")
        encoded = encoded[:2] + encoded[4 + first_segment_length:]
    if markers == "adobe_rgb_numeric":
        assert encoded[2:4] == b"\xff\xee"
        encoded = bytearray(encoded)
        sof = encoded.index(b"\xff\xc0")
        sos = encoded.index(b"\xff\xda")
        encoded[sof + 10:sof + 19:3] = b"\x01\x02\x03"
        encoded[sos + 5:sos + 11:2] = b"\x01\x02\x03"
        encoded = bytes(encoded)
    return encoded


def test_saved_color_frame_preserves_rgb_and_grid_on_save_as(tmp_path):
    import cv2

    saved = tmp_path / "replay.json"
    with ProjectSession.open(EXAMPLE / "jpeg_baseline/review_color_jpeg_baseline.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        assert session.run()["passed"]
        decoded = session.graph.blocks["frame"].last_result.outputs
        review = session.graph.blocks["review"].last_result.outputs
        dataset = pydicom.dcmread(COLOR)
        encoded, = pydicom.encaps.generate_frames(dataset.PixelData)
        expected = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR_RGB)
        assert review["image"].color_format == "rgb"
        np.testing.assert_array_equal(np.asarray(review["image"]), expected)
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(decoded["image"].image)[0], expected,
        )
        assert decoded["frame"]["grid"]["size_xyz"] == [75, 51, 1]
        assert decoded["frame"]["grid"]["origin_xyz"] == [40, -25, 12]
        assert decoded["frame"]["grid"]["spacing_xyz"] == [0.5, 0.75, 1]
        assert decoded["frame"]["grid"]["components"] == 3
        assert review["metadata"]["image"]["origin_xyz"] == [40, -25, 12]
        assert decoded["header"]["stored_samples"]["PhotometricInterpretation"] == "YBR_FULL_422"
        assert decoded["frame"]["decoded_photometric_interpretation"] == "RGB"
        assert decoded["frame"]["sample_domain"] == "decoded_rgb"
        compression = decoded["header"]["compression_history"]
        assert compression["LossyImageCompressionMethod"] == "ISO_10918_1"


@pytest.mark.parametrize(
    ("photometric", "subsampling", "markers"),
    [
        ("RGB", 0, "default"), ("RGB", 0, "markerless"), ("RGB", 0, "adobe_rgb_numeric"),
        ("YBR_FULL_422", "4:4:4", "default"), ("YBR_FULL_422", "4:2:2", "default"),
        ("YBR_FULL_422", "4:2:0", "markerless"),
    ],
)
def test_selected_color_jpeg_with_split_fragments(tmp_path, photometric, subsampling, markers):
    dataset = pydicom.dcmread(COLOR)
    dataset.Rows, dataset.Columns, dataset.NumberOfFrames = 19, 31, 2
    dataset.PhotometricInterpretation = photometric
    encoded = _color_jpeg(photometric, subsampling, markers=markers)
    path = tmp_path / "color.dcm"
    _write_jpeg(path, dataset, [bytes(len(encoded)), encoded], fragments=2)
    block = _frame(path, frame_number=2)
    assert block.state == "pass", block.error
    output = block.last_result.outputs
    samples = sitk.GetArrayFromImage(output["image"].image)[0]
    assert samples.shape == (19, 31, 3)
    # An RGB/YCbCr mixup or an RGB/BGR swap moves these channels far outside the tolerance.
    assert np.abs(samples.astype(np.int16) - [219, 33, 87]).max() <= 2
    assert output["frame"]["frame_number"] == 2


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("planar", "Planar Configuration 0"),
        ("swapped_photometric", "disagree with DICOM"),
        ("adobe_rgb", "disagree with DICOM"),
        ("component_count", "does not match the DICOM component count"),
        ("component_order", "needs one sequential scan"),
        ("sampling", "needs 4:4:4, 4:2:2 or 4:2:0"),
        ("decoded_budget", "exceeds Maximum frame MiB"),
    ],
)
def test_color_jpeg_validates_layout_and_budget_before_decoding(
    tmp_path, monkeypatch, defect, message,
):
    from opencv_dataflow import pydicom_jpeg

    def unexpected(*args):
        pytest.fail("Invalid color frame reached Pillow")

    monkeypatch.setattr(pydicom_jpeg, "_read_rgb", unexpected)
    dataset = pydicom.dcmread(COLOR)
    encoded = bytearray(next(pydicom.encaps.generate_frames(dataset.PixelData)))
    sof = encoded.index(b"\xff\xc0")
    if defect == "planar":
        dataset.PlanarConfiguration = 1
    elif defect == "swapped_photometric":
        dataset.PhotometricInterpretation = "RGB"
        dataset.Rows, dataset.Columns = 19, 31
        encoded = _color_jpeg("YBR_FULL_422", "4:4:4")
    elif defect == "adobe_rgb":
        encoded = _color_jpeg("RGB", 0)
        dataset.Rows, dataset.Columns = 19, 31
    elif defect == "component_count":
        encoded = next(pydicom.encaps.generate_frames(pydicom.dcmread(BASELINE).PixelData))
    elif defect == "component_order":
        scan = encoded.index(b"\xff\xda")
        encoded[scan + 5], encoded[scan + 7] = encoded[scan + 7], encoded[scan + 5]
    elif defect == "sampling":
        encoded[sof + 11] = 0x31
    else:
        dataset.Rows, dataset.Columns = 500, 800
    path = tmp_path / "invalid_color.dcm"
    _write_jpeg(path, dataset, [bytes(encoded)])
    block = _frame(path, maximum_frame_mib=1)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


def test_saved_jpeg_baseline_volume_preserves_samples_and_geometry_after_save_as(tmp_path):
    copy = tmp_path / "replay.json"
    source = EXAMPLE / "jpeg_baseline/assemble_jpeg_baseline_volume.json"
    with ProjectSession.open(source) as session:
        session.save(copy)
    with ProjectSession.open(copy) as session:
        assert session.run()["passed"]
        outputs = session.graph.blocks["volume"].last_result.outputs
        actual = sitk.GetArrayFromImage(outputs["image"].image)
        expected = pydicom.pixels.pixel_array(BASELINE, raw=True, decoding_plugin="pillow")
        np.testing.assert_array_equal(actual, expected)
        native = pydicom.pixels.pixel_array(ORIGINAL, raw=True).astype(np.int32)
        intended = ((native + 2) // 4).clip(0, 255)
        delta = np.abs(actual.astype(np.int32) - intended)
        assert 0 < delta.mean() < 2 and delta.max() <= 12
        assert outputs["header"]["transfer_syntax"]["uid"] == SYNTAX
        assert outputs["info"]["grid"]["size_xyz"] == [64, 56, 2]
        assert outputs["info"]["grid"]["origin_xyz"] == [116, -123, 82]
        assert all(plane["attributes"]["RescaleSlope"] == 4 for plane in outputs["planes"])
        assert outputs["header"]["compression_history"]["LossyImageCompressionMethod"] == "ISO_10918_1"
        assert session.graph.blocks["review"].state == "pass"


def test_selected_jpeg_baseline_frame_can_span_fragments(tmp_path):
    dataset = pydicom.dcmread(BASELINE)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    path = tmp_path / "selected.dcm"
    _write_jpeg(path, dataset, [bytes(len(first)), second], fragments=2)
    block = _frame(path, frame_number=2)
    assert block.state == "pass", block.error
    output = block.last_result.outputs
    expected = pydicom.pixels.pixel_array(BASELINE, raw=True, decoding_plugin="pillow", index=1)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(output["image"].image)[0], expected)
    assert output["frame"]["grid"]["origin_xyz"] == [116, -123, 83]


def test_monochrome1_keeps_sample_polarity_with_jpeg_restart_intervals(tmp_path):
    samples = np.random.default_rng(93).integers(0, 256, size=(40, 56), dtype=np.uint8)
    with BytesIO() as buffer:
        Image.fromarray(samples).save(buffer, "JPEG", quality=95, restart_marker_blocks=2)
        encoded = buffer.getvalue()
    assert b"\xff\xdd" in encoded and b"\xff\xd0" in encoded
    with Image.open(BytesIO(encoded)) as image:
        expected = np.array(image)
    dataset = pydicom.dcmread(CLASSIC)
    _eight_bit(dataset)
    dataset.Rows, dataset.Columns = samples.shape
    dataset.PhotometricInterpretation = "MONOCHROME1"
    path = tmp_path / "restart.dcm"
    _write_jpeg(path, dataset, [encoded])
    block = _frame(path)
    assert block.state == "pass", block.error
    np.testing.assert_array_equal(sitk.GetArrayFromImage(block.last_result.outputs["image"].image)[0], expected)


def test_classic_series_mixes_native_and_jpeg_stored_bytes(tmp_path):
    first_instance = pydicom.dcmread(CLASSIC.with_name("baseline-07.dcm"))
    second_instance = pydicom.dcmread(CLASSIC)
    for dataset in (first_instance, second_instance):
        _eight_bit(dataset)
    first, _ = pydicom.encaps.generate_frames(pydicom.dcmread(BASELINE).PixelData)
    _write_jpeg(tmp_path / "jpeg.dcm", first_instance, [first])
    samples = pydicom.pixels.pixel_array(BASELINE, raw=True, decoding_plugin="pillow")
    second_instance.PixelData = (samples[1] // 2).tobytes()
    second_instance["PixelData"].VR = "OB"
    pydicom.dcmwrite(tmp_path / "native.dcm", second_instance, enforce_file_format=True)
    registry = builtin_registry()
    inventory = registry.create(
        "input.pydicom_inventory",
        parameters={"directory": str(tmp_path), "series_uid": str(first_instance.SeriesInstanceUID)},
    )
    selected = inventory.execute({}).outputs["selected"]
    block = registry.create("input.pydicom_series", parameters={"directory": str(tmp_path)})
    block.execute({"selected": selected})
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    expected = np.stack((samples[0], samples[1] // 2))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("signed_metadata", "requires unsigned 8-bit samples"),
        ("bad_size", "dimensions or precision differ"),
        ("progressive", "contains an unsupported marker"),
        ("missing_quantizer", "references missing coding tables"),
        ("bad_huffman", "Huffman code lengths"),
        ("bad_scan", "needs one sequential scan"),
        ("missing_end", "needs one complete scan and end marker"),
    ],
)
def test_jpeg_frame_validation_precedes_native_decoder(tmp_path, monkeypatch, defect, message):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid JPEG data reached Pillow")

    monkeypatch.setattr(
        decoders, "JPEGBaseline8BitDecoder",
        SimpleNamespace(available_plugins=("pillow",), as_array=unexpected),
    )
    dataset = pydicom.dcmread(BASELINE)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    encoded = bytearray(second.rstrip(b"\0"))
    sof = encoded.index(b"\xff\xc0")
    if defect == "signed_metadata":
        dataset.PixelRepresentation = 1
    elif defect == "bad_size":
        encoded[sof + 6] += 1
    elif defect == "progressive":
        encoded[sof + 1] = 0xC2
    elif defect == "missing_quantizer":
        encoded[sof + 12] = 1
    elif defect == "bad_huffman":
        start = encoded.index(b"\xff\xc4") + 5
        count = sum(encoded[start:start + 16])
        encoded[start:start + 16] = bytes((2,)) + bytes(14) + bytes((count - 2,))
    elif defect == "bad_scan":
        encoded[encoded.index(b"\xff\xda") + 9] = 1
    else:
        del encoded[-2:]
    path = tmp_path / "invalid_jpeg.dcm"
    _write_jpeg(path, dataset, [first, bytes(encoded)])
    block = _frame(path, frame_number=2)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions
