"""Verify DICOM JPEG Lossless and SV1 against exact stored samples."""

import runpy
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
GENERAL = pydicom.uid.JPEGLossless
PREDICTOR4 = EXAMPLE / "jpeg_lossless_sv1/p40_two_frame_jpeg_lossless_predictor4.dcm"
RESTARTS = EXAMPLE / "jpeg_lossless_sv1/p40_two_frame_jpeg_lossless_restarts.dcm"
RGB = EXAMPLE / "jpeg_lossless_sv1/rgb_two_frame_jpeg_lossless_sv1.dcm"
NATIVE_RGB = EXAMPLE / "native_rgb/native_planar_rgb_volume.dcm"
RGB16 = EXAMPLE / "jpeg_lossless_sv1/rgb16_two_frame_jpeg_lossless.dcm"
NATIVE_RGB16 = EXAMPLE / "native_rgb/native_planar_rgb16_volume.dcm"
encode_samples = runpy.run_path(str(EXAMPLE / "make_jpeg_lossless_fixture.py"))["encode_samples"]


def _write(path, dataset, frames, *, syntax=SYNTAX):
    dataset.file_meta.TransferSyntaxUID = syntax
    dataset.PixelData = pydicom.encaps.encapsulate(frames, fragments_per_frame=2)
    dataset["PixelData"].VR = "OB"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)


def _frame(path, **settings):
    block = builtin_registry().create("input.pydicom_frame", parameters={"path": str(path), **settings})
    block.execute({})
    return block


@pytest.mark.parametrize(
    ("project_name", "syntax"),
    [
        ("assemble_jpeg_lossless_sv1_volume.json", SYNTAX),
        ("assemble_jpeg_lossless_predictor4_volume.json", GENERAL),
        ("assemble_jpeg_lossless_restarts_volume.json", GENERAL),
    ],
)
def test_saved_jpeg_lossless_volume_replays_exact_samples_and_grid(tmp_path, project_name, syntax):
    saved = tmp_path / "review.json"
    project = EXAMPLE / "jpeg_lossless_sv1" / project_name
    with ProjectSession.open(project) as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        assert session.run()["passed"]
        output = session.graph.blocks["volume"].last_result.outputs
        expected = pydicom.pixels.pixel_array(SRC, raw=True)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(output["image"].image), expected)
        assert output["header"]["transfer_syntax"]["uid"] == syntax
        assert output["info"]["grid"]["origin_xyz"] == [116, -123, 82]
        assert output["info"]["grid"]["spacing_xyz"] == [1, 1, 1]
        assert output["info"]["sample_domain"] == "stored"
        assert session.graph.blocks["review"].state == "pass"


@pytest.mark.parametrize("kind", ["series", "concatenation"])
@pytest.mark.parametrize(("fixture", "syntax"), [(LOSSLESS, SYNTAX), (PREDICTOR4, GENERAL)])
def test_jpeg_lossless_can_join_matching_native_or_rle_slices(tmp_path, kind, fixture, syntax):
    if kind == "series":
        source = pydicom.dcmread(CLASSIC / "baseline-07.dcm")
        other = CLASSIC / "baseline-06.dcm"
    else:
        parts = EXAMPLE / "enhanced_concatenation/data"
        source = pydicom.dcmread(parts / "part_b.dcm")
        other = parts / "part_a.dcm"
    first = next(pydicom.encaps.generate_frames(pydicom.dcmread(fixture).PixelData))
    _write(tmp_path / "selected.dcm", source, [first], syntax=syntax)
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
    assert output["planes"][0]["transfer_syntax_uid"] == syntax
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
    frame = encode_samples(words, precision, 1)
    path = tmp_path / "selected.dcm"
    _write(path, dataset, [bytes(len(frame)), frame])
    block = _frame(path, frame_number=2)
    assert block.state == "pass", block.error
    output = block.last_result.outputs
    actual = sitk.GetArrayFromImage(output["image"].image)[0]
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    assert output["frame"]["frame_number"] == 2


@pytest.mark.parametrize("predictor", range(1, 8))
@pytest.mark.parametrize(("precision", "signed"), [(8, False), (12, True), (16, False)])
def test_general_lossless_preserves_samples_for_each_predictor(tmp_path, predictor, precision, signed):
    dataset = pydicom.dcmread(SRC)
    dataset.Rows, dataset.Columns = 3, 4
    dataset.BitsAllocated = 8 if precision == 8 else 16
    dataset.BitsStored, dataset.HighBit = precision, precision - 1
    dataset.PixelRepresentation = int(signed)
    rng = np.random.default_rng(2172)
    dtype = np.int16 if signed else (np.uint8 if precision == 8 else np.uint16)
    lower = -(1 << (precision - 1)) if signed else 0
    expected = rng.integers(lower, lower + (1 << precision), size=(3, 4), dtype=dtype)
    encoded = encode_samples(expected, precision, predictor)
    path = tmp_path / "general.dcm"
    _write(path, dataset, [bytes(len(encoded)), encoded], syntax=GENERAL)
    block = _frame(path, frame_number=2)
    assert block.state == "pass", block.error
    output = block.last_result.outputs
    actual = sitk.GetArrayFromImage(output["image"].image)[0]
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("syntax", "predictor", "precision", "restart_rows"),
    [
        (SYNTAX, 1, 8, 1),
        (SYNTAX, 1, 12, 3),
        (SYNTAX, 1, 16, 20),
        (GENERAL, 2, 8, 1),
        (GENERAL, 3, 12, 3),
        (GENERAL, 4, 16, 5),
        (GENERAL, 5, 12, 1),
        (GENERAL, 6, 16, 4),
        (GENERAL, 7, 8, 3),
    ],
)
def test_restart_intervals_reset_prediction_across_rows(
    tmp_path, syntax, predictor, precision, restart_rows,
):
    dataset = pydicom.dcmread(SRC)
    dataset.Rows, dataset.Columns = 11, 4
    dtype = np.uint8 if precision == 8 else np.int16
    dataset.BitsAllocated = 8 if precision == 8 else 16
    dataset.BitsStored, dataset.HighBit = precision, precision - 1
    dataset.PixelRepresentation = int(precision > 8)
    lower = -(1 << (precision - 1)) if precision > 8 else 0
    expected = np.random.default_rng(723).integers(
        lower, lower + (1 << precision), (11, 4), dtype=dtype,
    )
    encoded = encode_samples(expected, precision, predictor, restart_rows=restart_rows)
    path = tmp_path / "restarts.dcm"
    _write(path, dataset, [bytes(len(encoded)), encoded], syntax=syntax)
    block = _frame(path, frame_number=2)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    actual = sitk.GetArrayFromImage(outputs["image"].image)[0]
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("partial_row", "span whole scan rows"),
        ("bad_dri_size", "two-byte restart interval"),
        ("no_dri", "unexpected restart marker"),
        ("wrong_sequence", "unexpected restart marker"),
        ("missing_marker", "restart marker count"),
        ("extra_marker", "empty or extra restart interval"),
        ("empty_interval", "empty or extra restart interval"),
    ],
)
def test_restart_errors_are_caught_before_gdcm(tmp_path, monkeypatch, defect, message):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("A JPEG Lossless frame with invalid restarts reached GDCM")

    monkeypatch.setattr(
        decoders, "JPEGLosslessDecoder",
        SimpleNamespace(available_plugins=("gdcm",), as_array=unexpected),
    )
    dataset = pydicom.dcmread(RESTARTS)
    frames = list(pydicom.encaps.generate_frames(dataset.PixelData))
    encoded = bytearray(frames[0])
    dri = encoded.index(b"\xff\xdd")
    start = encoded.index(b"\xff\xda") + 10
    first = encoded.index(b"\xff\xd0", start)
    if defect == "partial_row":
        encoded[dri + 5] += 1
    elif defect == "bad_dri_size":
        encoded[dri + 3] = 3
        del encoded[dri + 5]
    elif defect == "no_dri":
        del encoded[dri:dri + 6]
    elif defect == "wrong_sequence":
        encoded[first + 1] = 0xD1
    elif defect == "missing_marker":
        last = max(encoded.rfind(bytes((0xFF, marker))) for marker in range(0xD0, 0xD8))
        del encoded[last:last + 2]
    elif defect == "extra_marker":
        encoded[dri + 4:dri + 6] = (dataset.Rows * dataset.Columns).to_bytes(2, "big")
    else:
        del encoded[first:first + 2]
        encoded[start:start] = b"\xff\xd0"
    path = tmp_path / "invalid.dcm"
    _write(path, dataset, [bytes(encoded), frames[1]], syntax=GENERAL)
    block = _frame(path)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


@pytest.mark.parametrize(
    ("project_name", "native", "bits"),
    [
        ("review_rgb_jpeg_lossless_volume.json", NATIVE_RGB, 8),
        ("review_rgb16_jpeg_lossless_volume.json", NATIVE_RGB16, 16),
    ],
)
def test_saved_lossless_rgb_volume_keeps_native_samples_and_grid(tmp_path, project_name, native, bits):
    saved = tmp_path / "rgb.json"
    project = EXAMPLE / "jpeg_lossless_sv1" / project_name
    with ProjectSession.open(project) as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        assert session.run()["passed"]
        outputs = session.graph.blocks["volume"].last_result.outputs
        review = session.graph.blocks["review"].last_result.outputs
        expected = pydicom.pixels.pixel_array(native, raw=True)[::-1]
        np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)
        np.testing.assert_array_equal(review["image"], expected[0])
        assert review["image"].dtype == expected.dtype
        assert review["image"].color_format == "rgb"
        assert outputs["info"]["sample_domain"] == "stored"
        assert outputs["info"]["source_planar_configuration"] == 0
        assert outputs["info"]["source_bits_stored"] == bits
        assert outputs["info"]["grid"]["origin_xyz"] == [40, -25, 12]
        assert outputs["info"]["grid"]["spacing_xyz"] == [0.5, 0.75, 2.5]
        assert [plane["frame_number"] for plane in outputs["planes"]] == [2, 1]


@pytest.mark.parametrize(
    ("syntax", "predictor", "restart_rows", "components", "adobe"),
    [
        (SYNTAX, 1, 1, b"RGB", False),
        (SYNTAX, 1, 0, b"\x01\x02\x03", False),
        (GENERAL, 4, 1, b"rgb", False),
        (GENERAL, 7, 2, b"\x01\x02\x03", True),
    ],
)
def test_selected_lossless_rgb_preserves_channels(
    tmp_path, syntax, predictor, restart_rows, components, adobe,
):
    dataset = pydicom.dcmread(RGB)
    dataset.Rows, dataset.Columns = 11, 5
    expected = np.random.default_rng(357).integers(0, 256, size=(11, 5, 3), dtype=np.uint8)
    encoded = bytearray(encode_samples(expected, 8, predictor, restart_rows=restart_rows))
    sof = encoded.index(b"\xff\xc3")
    scan = encoded.index(b"\xff\xda")
    encoded[sof + 10:sof + 19:3] = components
    encoded[scan + 5:scan + 11:2] = components
    if adobe:
        encoded[2:2] = b"\xff\xee\x00\x0eAdobe\x00\x64\x00\x00\x00\x00\x00"
    path = tmp_path / "color.dcm"
    _write(path, dataset, [bytes(len(encoded)), bytes(encoded)], syntax=syntax)
    block = _frame(path, frame_number=2)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    actual = sitk.GetArrayFromImage(outputs["image"].image)[0]
    np.testing.assert_array_equal(actual, expected)
    assert outputs["frame"]["sample_domain"] == "stored"
    assert outputs["frame"]["source_photometric_interpretation"] == "RGB"


@pytest.mark.parametrize(
    ("syntax", "predictor", "bits", "precision", "restart_rows"),
    [
        (SYNTAX, 1, 9, 9, 0),
        (SYNTAX, 1, 12, 16, 2),
        (SYNTAX, 1, 16, 16, 3),
        (GENERAL, 4, 12, 12, 1),
        (GENERAL, 7, 15, 16, 3),
        (GENERAL, 6, 16, 16, 0),
    ],
)
def test_lossless_rgb_at_word_precision_preserves_stored_bits(
    tmp_path, syntax, predictor, bits, precision, restart_rows,
):
    dataset = pydicom.dcmread(RGB16)
    dataset.Rows, dataset.Columns = 11, 7
    dataset.BitsStored, dataset.HighBit = bits, bits - 1
    expected = np.random.default_rng(653).integers(0, 1 << bits, (11, 7, 3), dtype=np.uint16)
    unused = ((1 << precision) - 1) ^ ((1 << bits) - 1)
    encoded = encode_samples(expected | unused, precision, predictor, restart_rows=restart_rows)
    path = tmp_path / "rgb_words.dcm"
    _write(path, dataset, [bytes(len(encoded)), encoded], syntax=syntax)
    block = _frame(path, frame_number=2)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    actual = sitk.GetArrayFromImage(outputs["image"].image)[0]
    assert actual.dtype == np.uint16
    np.testing.assert_array_equal(actual, expected)
    assert outputs["frame"]["source_bits_allocated"] == 16
    assert outputs["frame"]["source_bits_stored"] == bits


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("planar", "Planar Configuration 0"),
        ("ycbcr", "needs unsigned RGB"),
        ("signed", "needs unsigned RGB"),
        ("word", "9–16 stored bits in words"),
        ("high_bit", "matching High Bit"),
        ("component_ids", "needs RGB components in channel order"),
        ("scan_order", "needs one scan"),
        ("sampling", "1×1 sampling"),
        ("dc_table", "defined DC table"),
        ("jfif", "color marker conflicts with RGB"),
        ("adobe", "color marker conflicts with RGB"),
    ],
)
def test_lossless_rgb_validates_color_layout_before_decoder(tmp_path, monkeypatch, defect, message):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid lossless RGB reached GDCM")

    monkeypatch.setattr(
        decoders, "JPEGLosslessSV1Decoder",
        SimpleNamespace(available_plugins=("gdcm",), as_array=unexpected),
    )
    dataset = pydicom.dcmread(RGB)
    frames = list(pydicom.encaps.generate_frames(dataset.PixelData))
    encoded = bytearray(frames[0])
    sof = encoded.index(b"\xff\xc3")
    scan = encoded.index(b"\xff\xda")
    if defect == "planar":
        dataset.PlanarConfiguration = 1
    elif defect == "ycbcr":
        dataset.PhotometricInterpretation = "YBR_FULL"
    elif defect == "signed":
        dataset.PixelRepresentation = 1
    elif defect == "word":
        dataset.BitsAllocated = 16
    elif defect == "high_bit":
        dataset.BitsAllocated, dataset.BitsStored, dataset.HighBit = 16, 12, 12
    elif defect == "component_ids":
        encoded[sof + 10] = ord("B")
    elif defect == "scan_order":
        encoded[scan + 5], encoded[scan + 7] = encoded[scan + 7], encoded[scan + 5]
    elif defect == "sampling":
        encoded[sof + 11] = 0x21
    elif defect == "dc_table":
        encoded[scan + 10] = 0x01
    elif defect == "jfif":
        encoded[2:2] = b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    else:
        encoded[2:2] = b"\xff\xee\x00\x0eAdobe\x00\x64\x00\x00\x00\x00\x01"
    path = tmp_path / "invalid_rgb.dcm"
    _write(path, dataset, [bytes(encoded), frames[1]])
    block = _frame(path)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


@pytest.mark.parametrize("selection", [0, 8])
def test_general_lossless_rejects_an_invalid_predictor_before_decoding(tmp_path, monkeypatch, selection):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("An invalid JPEG Lossless predictor reached GDCM")

    monkeypatch.setattr(
        decoders, "JPEGLosslessDecoder",
        SimpleNamespace(available_plugins=("gdcm",), as_array=unexpected),
    )
    dataset = pydicom.dcmread(PREDICTOR4)
    frames = list(pydicom.encaps.generate_frames(dataset.PixelData))
    encoded = bytearray(frames[0])
    encoded[encoded.index(b"\xff\xda") + 7] = selection
    path = tmp_path / "invalid.dcm"
    _write(path, dataset, [bytes(encoded), frames[1]], syntax=GENERAL)
    block = _frame(path)
    assert block.state == "error" and "needs one scan with predictor" in block.error
    assert not block.current_emissions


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
