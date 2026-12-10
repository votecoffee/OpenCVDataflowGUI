"""Check stored-sample fidelity and pre-decode bounds for DICOM JPEG 2000."""

import struct
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.parameter_validation import ValidationError
from opencv_dataflow.pydicom_jpeg2000 import _check_codestream

pydicom = pytest.importorskip("pydicom")
sitk = pytest.importorskip("SimpleITK")
ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/Optional packages/pydicom"
JPEG2000 = EXAMPLE / "jpeg_2000/p40_two_frame_jpeg2000.dcm"
TILED = EXAMPLE / "jpeg_2000/p40_two_frame_jpeg2000_tiled.dcm"
TILE_PARTS = EXAMPLE / "jpeg_2000/p40_two_frame_jpeg2000_tiled_parts.dcm"
LAYERED = EXAMPLE / "jpeg_2000/p40_two_frame_jpeg2000_tiled_parts_layers.dcm"
LOSSY = EXAMPLE / "jpeg_2000/p40_two_frame_jpeg2000_tiled_lossy.dcm"
NATIVE = EXAMPLE / "p40_two_frame_excerpt.dcm"
CLASSIC = ROOT / "examples/SimpleITK Tools/dicom_series/data/baseline-06.dcm"
SYNTAX = pydicom.uid.JPEG2000Lossless
GENERAL_SYNTAX = pydicom.uid.JPEG2000


def _write(path, dataset, frames, *, encoding="basic", fragments=1, syntax=SYNTAX):
    dataset.file_meta.TransferSyntaxUID = syntax
    if encoding == "extended":
        dataset.PixelData, dataset.ExtendedOffsetTable, dataset.ExtendedOffsetTableLengths = (
            pydicom.encaps.encapsulate_extended(frames)
        )
    else:
        dataset.PixelData = pydicom.encaps.encapsulate(
            frames, fragments_per_frame=fragments, has_bot=encoding == "basic",
        )
    dataset["PixelData"].VR = "OB"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)


def _run(type_id, path, **settings):
    block = builtin_registry().create(type_id, parameters={"path": str(path), **settings})
    block.execute({})
    return block


@pytest.mark.parametrize(
    ("project", "key"),
    [
        ("decode_jpeg2000_frame", "selected"),
        ("assemble_jpeg2000_volume", "volume"),
        ("assemble_tiled_jpeg2000_volume", "volume"),
        ("assemble_jpeg2000_tile_parts", "volume"),
        ("assemble_jpeg2000_quality_layers", "volume"),
    ],
)
def test_saved_jpeg2000_projects_preserve_samples_and_geometry_after_save_as(tmp_path, project, key):
    pytest.importorskip("gdcm")
    saved = tmp_path / "saved.json"
    with ProjectSession.open(EXAMPLE / "jpeg_2000" / f"{project}.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        assert session.run()["passed"]
        outputs = session.graph.blocks[key].last_result.outputs
        assert outputs["header"]["transfer_syntax"]["uid"] == SYNTAX
        assert session.graph.blocks["review"].state == "pass"
        expected = pydicom.pixels.pixel_array(NATIVE, raw=True)
        if key == "selected":
            expected = expected[1:]
            assert outputs["frame"]["grid"]["origin_xyz"] == [116, -123, 83]
        else:
            assert outputs["info"]["grid"]["size_xyz"] == [64, 56, 2]
            assert [plane["frame_number"] for plane in outputs["planes"]] == [1, 2]
        np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)


@pytest.mark.parametrize("signed", [False, True])
def test_decodes_unsigned_byte_and_signed_twelve_bit_samples(tmp_path, signed):
    pytest.importorskip("gdcm")
    dataset = pydicom.dcmread(CLASSIC)
    if signed:
        samples = np.array([[-2048, -7, 0], [1, 800, 2047]], dtype=np.int16)
        expected = samples.repeat(16, axis=0).repeat(16, axis=1)
        # pylibjpeg-openjpeg 2.6.0: openjpeg.encode(expected, bits_stored=12,
        # photometric_interpretation=2), using OpenJPEG 2.5.2.
        encoded = bytes.fromhex(
            "ff4fff5100290000000000300000002000000000000000000000003000000020000000000000000000018b0101"
            "ff52000c00000001000504040001ff5c00134060686870686870686870686870686870ff640025000143726561"
            "746564206279204f70656e4a5045472076657273696f6e20322e352e32ff90000a0000000001520001ff93cfe4"
            "100562504fc0fc00a3f90483f6020187032215070561c7f2171fc8540fcc24079e2aec033388f11d1273078ee"
            "a3edbe06bdd153f0560516dfbe445f005c7f2311fc8a40fcc3c1711fb6926e913e4b57ce0f095ee9b1c286a11"
            "5e590fa3790c64cbc2a82fd801004a82a03b1111db3180bd7f15eee416ec5d55bb1983925238cff5c7f2531"
            "fc9040fcc40216e0fa361c0a8816cf668acedaae5738f9e5643960a50dd7ed35d7058a6db94917d42a8b0cba"
            "4828f00c99e972a716afd6ab63612c2d549862f2180625f11d86c762b19b6afd9bddf24c642b4ab492295ef8"
            "96baf20e2d2dfc7f2531fc92c0fcc208b829cb668c5214945e95e4c93e4000f9d983ef4fc67f2c90da4be"
            "36fb4400419a30379b28d065ef7f840a9ec013f11fa8568e3539c000da573357d2f158b5f95cc796d85995e"
            "294dab4b77156bf8b7f43ff3688d07fffd9"
        )
    else:
        samples = np.array([[0, 1, 15], [128, 254, 255]], dtype=np.uint8)
        expected = samples.repeat(16, axis=0).repeat(16, axis=1)
        with BytesIO() as buffer:
            Image.fromarray(expected).save(
                buffer, "JPEG2000", no_jp2=True, irreversible=False, num_resolutions=3,
                tile_size=(20, 12),
            )
            encoded = buffer.getvalue()
    dataset.Rows, dataset.Columns = expected.shape
    dataset.BitsAllocated = 16 if signed else 8
    dataset.BitsStored = 12 if signed else 8
    dataset.HighBit = dataset.BitsStored - 1
    dataset.PixelRepresentation = int(signed)
    path = tmp_path / "samples.dcm"
    _write(path, dataset, [encoded], encoding="empty", fragments=2)
    block = _run("input.pydicom_frame", path)
    assert block.state == "pass", block.error
    np.testing.assert_array_equal(sitk.GetArrayFromImage(block.last_result.outputs["image"].image)[0], expected)


def test_decodes_all_quality_layers_from_one_tile_part(tmp_path):
    pytest.importorskip("gdcm")
    dataset = pydicom.dcmread(CLASSIC)
    samples = np.random.default_rng(36).integers(0, 256, size=(56, 64), dtype=np.uint8)
    with BytesIO() as buffer:
        Image.fromarray(samples).save(
            buffer, "JPEG2000", no_jp2=True, irreversible=False, num_resolutions=4,
            quality_mode="rates", quality_layers=[12, 4, 1],
        )
        encoded = buffer.getvalue()
    coding = encoded.index(b"\xff\x52")
    assert struct.unpack_from(">H", encoded, coding + 6) == (3,)
    dataset.Rows, dataset.Columns = samples.shape
    dataset.BitsAllocated = dataset.BitsStored = 8
    dataset.HighBit, dataset.PixelRepresentation = 7, 0
    path = tmp_path / "single_tile_part.dcm"
    _write(path, dataset, [encoded])
    block = _run("input.pydicom_frame", path)
    assert block.state == "pass", block.error
    np.testing.assert_array_equal(sitk.GetArrayFromImage(block.last_result.outputs["image"].image)[0], samples)


def test_decodes_rectangular_custom_precincts_on_partial_tiles(tmp_path):
    pytest.importorskip("gdcm")
    dataset = pydicom.dcmread(CLASSIC)
    samples = np.random.default_rng(37).integers(0, 256, size=(55, 73), dtype=np.uint8)
    with BytesIO() as buffer:
        Image.fromarray(samples).save(
            buffer, "JPEG2000", no_jp2=True, irreversible=False, num_resolutions=3,
            tile_size=(27, 21), codeblock_size=(4, 4), precinct_size=(8, 16), progression="RPCL",
        )
        encoded = buffer.getvalue()
    coding = encoded.index(b"\xff\x52")
    assert encoded[coding + 4] & 1
    dataset.Rows, dataset.Columns = samples.shape
    dataset.BitsAllocated = dataset.BitsStored = 8
    dataset.HighBit, dataset.PixelRepresentation = 7, 0
    path = tmp_path / "custom_precincts.dcm"
    _write(path, dataset, [encoded])
    block = _run("input.pydicom_frame", path)
    assert block.state == "pass", block.error
    np.testing.assert_array_equal(sitk.GetArrayFromImage(block.last_result.outputs["image"].image)[0], samples)


@pytest.mark.parametrize(("encoding", "fragments"), [("basic", 2), ("extended", 1)])
def test_reads_selected_jpeg2000_frame_without_decoding_its_neighbor(tmp_path, encoding, fragments):
    pytest.importorskip("gdcm")
    dataset = pydicom.dcmread(JPEG2000)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    path = tmp_path / "selected.dcm"
    _write(path, dataset, [bytes(len(first)), second], encoding=encoding, fragments=fragments)
    block = _run("input.pydicom_frame", path, frame_number=2)
    assert block.state == "pass", block.error
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True, index=1)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(block.last_result.outputs["image"].image)[0], expected)


@pytest.mark.parametrize(("fixture", "syntax"), [(JPEG2000, SYNTAX), (LOSSY, GENERAL_SYNTAX)])
def test_assembles_jpeg2000_and_rle_concatenation_parts(tmp_path, fixture, syntax):
    pytest.importorskip("gdcm")
    parts = EXAMPLE / "enhanced_concatenation/data"
    dataset = pydicom.dcmread(parts / "part_b.dcm")
    first, _ = pydicom.encaps.generate_frames(pydicom.dcmread(fixture).PixelData)
    _write(tmp_path / "part_b.dcm", dataset, [first], fragments=2, syntax=syntax)
    part_a = tmp_path / "part_a.dcm"
    part_a.write_bytes((parts / part_a.name).read_bytes())
    registry = builtin_registry()
    inventory = registry.create(
        "input.pydicom_inventory",
        parameters={"directory": str(tmp_path), "series_uid": str(dataset.SeriesInstanceUID)},
    )
    selected = inventory.execute({}).outputs["selected"]
    block = registry.create("input.pydicom_concatenation", parameters={"directory": str(tmp_path)})
    block.execute({"selected": selected})
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True)
    if syntax == GENERAL_SYNTAX:
        expected = expected.copy()
        expected[0] = pydicom.pixels.pixel_array(fixture, raw=True, index=0, decoding_plugin="gdcm")
    np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)
    assert [plane["transfer_syntax_uid"] for plane in outputs["planes"]] == [syntax, pydicom.uid.RLELossless]


@pytest.mark.parametrize(
    ("marker", "offset", "value", "message"),
    [
        (b"\xff\x51", 6, struct.pack(">I", 32768), "dimensions differ"),
        (b"\xff\x51", 40, b"\x0f", "precision or signedness differs"),
        (b"\xff\x51", 22, struct.pack(">I", 0), "Invalid JPEG 2000 tile dimensions"),
        (b"\xff\x52", 13, b"\0", "needs reversible monochrome coding"),
        (b"\xff\x52", 6, struct.pack(">H", 0), "needs 1–32 quality layers"),
        (b"\xff\x52", 6, struct.pack(">H", 33), "needs 1–32 quality layers"),
        (b"\xff\x5c", 4, b"\x41", "requires unquantized wavelet coefficients"),
        (b"\xff\x90", 6, struct.pack(">I", 100_000), "tile-part length exceeds its bounds"),
        (b"\xff\x93", 2, b"\xff\x90", "packet data contains an unexpected marker"),
    ],
)
def test_inconsistent_codestreams_never_reach_the_decoder(tmp_path, monkeypatch, marker, offset, value, message):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid JPEG 2000 data reached GDCM")

    monkeypatch.setattr(
        decoders, "JPEG2000LosslessDecoder",
        SimpleNamespace(available_plugins=("gdcm",), as_array=unexpected),
    )
    dataset = pydicom.dcmread(JPEG2000)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    changed = second.index(marker) + offset
    second = second[:changed] + value + second[changed + len(value):]
    path = tmp_path / "inconsistent.dcm"
    _write(path, dataset, [first, second])
    block = _run("input.pydicom_frame", path, frame_number=2)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("duplicate", "tile parts are duplicated or out of sequence"),
        ("bad_index", "tile index is out of range"),
        ("missing", "does not contain every declared tile"),
        ("past_extent", "tile-part length exceeds its bounds"),
        ("hidden_tile", "packet data contains an unexpected marker"),
        ("incomplete_parts", "does not contain every declared tile part"),
        ("override", "coding parameters are truncated"),
    ],
)
def test_tiled_codestream_requires_consistent_tile_parts_before_decoding(tmp_path, monkeypatch, defect, message):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid JPEG 2000 tile layout reached GDCM")

    monkeypatch.setattr(
        decoders, "JPEG2000LosslessDecoder",
        SimpleNamespace(available_plugins=("gdcm",), as_array=unexpected),
    )
    dataset = pydicom.dcmread(TILED)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    encoded = bytearray(second.rstrip(b"\0"))
    start = encoded.index(b"\xff\x90")
    next_tile = start + struct.unpack_from(">I", encoded, start + 6)[0]
    if defect == "duplicate":
        struct.pack_into(">H", encoded, next_tile + 4, 0)
    elif defect == "bad_index":
        struct.pack_into(">H", encoded, next_tile + 4, 9)
    elif defect == "missing":
        encoded[next_tile:] = b"\xff\xd9"
    elif defect == "past_extent":
        struct.pack_into(">I", encoded, next_tile + 6, len(encoded))
    elif defect == "hidden_tile":
        struct.pack_into(">I", encoded, start + 6, 0)
    elif defect == "incomplete_parts":
        encoded[next_tile + 11] = 2
    else:
        packet_lengths = encoded.index(b"\xff\x58", next_tile)
        encoded[packet_lengths + 1] = 0x52  # Override the main coding defaults.
    path = tmp_path / "invalid_tiles.dcm"
    _write(path, dataset, [first, bytes(encoded)])
    block = _run("input.pydicom_frame", path, frame_number=2)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


def test_jpeg2000_rejects_excessive_tile_grid_before_processing_tile_headers():
    first, _ = pydicom.encaps.generate_frames(pydicom.dcmread(TILED).PixelData)
    encoded = bytearray(first)
    size = encoded.index(b"\xff\x51") + 6
    struct.pack_into(">6I", encoded, size, 128, 128, 0, 0, 1, 1)
    with pytest.raises(ValidationError, match="exceeds 4096 tiles per frame"):
        _check_codestream(bytes(encoded), {"columns": 128, "rows": 128})


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("short_table", "precinct count does not match"),
        ("invalid_high_resolution", "Invalid JPEG 2000 precinct size above the coarsest resolution"),
        ("excessive_packets", "exceed 1,048,576 packets per frame"),
    ],
)
def test_rejects_invalid_custom_precinct_headers(defect, message):
    first, _ = pydicom.encaps.generate_frames(pydicom.dcmread(JPEG2000).PixelData)
    encoded = bytearray(first)
    coding = encoded.index(b"\xff\x52")
    encoded[coding + 4] |= 1
    levels = encoded[coding + 9]
    width, height = 64, 56
    precincts = b"\x11" * (levels + 1)
    if defect == "short_table":
        precincts = precincts[:-1]
    elif defect == "invalid_high_resolution":
        precincts = precincts[:-1] + b"\x10"
    else:
        width = height = 2048
        size = encoded.index(b"\xff\x51") + 6
        struct.pack_into(">6I", encoded, size, width, height, 0, 0, width, height)
    struct.pack_into(">H", encoded, coding + 2, 12 + len(precincts))
    encoded[coding + 14:coding + 14] = precincts
    if encoded.endswith(b"\xff\xd9\0"):
        encoded.pop()
    options = {"columns": width, "rows": height, "bits_stored": 16, "pixel_representation": 1}
    with pytest.raises(ValidationError, match=message):
        _check_codestream(bytes(encoded), options)


def _tile_part_offsets(encoded):
    position = encoded.index(b"\xff\x90")
    offsets = {}
    while encoded[position:position + 2] == b"\xff\x90":
        tile, size, part, _ = struct.unpack_from(">HIBB", encoded, position + 4)
        assert size > 0
        offsets[tile, part] = (position, position + size)
        position += size
    return offsets


def _main_segment(encoded, marker):
    start = encoded.index(marker)
    size = int.from_bytes(encoded[start + 2:start + 4], "big")
    return encoded[start:start + size + 2]


def _with_tile_header(part, *segments):
    header = b"".join(segments)
    first = bytearray(part[:12])
    struct.pack_into(">I", first, 6, len(part) + len(header))
    return bytes(first) + header + part[12:]


def test_decodes_tiles_with_different_coding_and_quantization_defaults(tmp_path):
    pytest.importorskip("gdcm")
    dataset = pydicom.dcmread(CLASSIC)
    samples = np.random.default_rng(38).integers(0, 256, size=(55, 73), dtype=np.uint8)
    streams = []
    for options in (
        {"num_resolutions": 2},
        {"num_resolutions": 3, "precinct_size": (8, 16), "codeblock_size": (4, 4), "progression": "RPCL"},
    ):
        with BytesIO() as buffer:
            Image.fromarray(samples).save(
                buffer, "JPEG2000", no_jp2=True, irreversible=False, tile_size=(27, 21), **options,
            )
            streams.append(buffer.getvalue())
    default, custom = streams
    defaults = _tile_part_offsets(default)
    alternate = _tile_part_offsets(custom)
    overrides = (_main_segment(custom, b"\xff\x52"), _main_segment(custom, b"\xff\x5c"))
    assert overrides != (_main_segment(default, b"\xff\x52"), _main_segment(default, b"\xff\x5c"))
    start, end = defaults[4, 0]
    alt_start, alt_end = alternate[4, 0]
    mixed = default[:start] + _with_tile_header(custom[alt_start:alt_end], *overrides) + default[end:]
    dataset.Rows, dataset.Columns = samples.shape
    dataset.BitsAllocated = dataset.BitsStored = 8
    dataset.HighBit, dataset.PixelRepresentation = 7, 0
    path = tmp_path / "tile_coding.dcm"
    _write(path, dataset, [mixed])
    block = _run("input.pydicom_frame", path)
    assert block.state == "pass", block.error
    np.testing.assert_array_equal(sitk.GetArrayFromImage(block.last_result.outputs["image"].image)[0], samples)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("irreversible", "needs reversible monochrome coding"),
        ("quantized", "requires unquantized wavelet coefficients"),
        ("duplicate", "duplicate, or misplaced JPEG 2000 tile-header marker"),
        ("later_part", "duplicate, or misplaced JPEG 2000 tile-header marker"),
        ("missing_matching_quantization", "requires unquantized wavelet coefficients"),
    ],
)
def test_invalid_tile_overrides_are_rejected_before_decoding(tmp_path, monkeypatch, defect, message):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid JPEG 2000 tile override reached GDCM")

    monkeypatch.setattr(
        decoders, "JPEG2000LosslessDecoder",
        SimpleNamespace(available_plugins=("gdcm",), as_array=unexpected),
    )
    dataset = pydicom.dcmread(TILE_PARTS)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    second = second.rstrip(b"\0")
    coding = bytearray(_main_segment(second, b"\xff\x52"))
    quantization = bytearray(_main_segment(second, b"\xff\x5c"))
    start, end = _tile_part_offsets(second)[3, int(defect == "later_part")]
    if defect == "irreversible":
        coding[13] = 0
        segments = (coding,)
    elif defect == "quantized":
        quantization[4] |= 1
        segments = (quantization,)
    elif defect == "duplicate":
        segments = (coding, coding)
    else:
        if defect == "missing_matching_quantization":
            coding[9] -= 1
        segments = (coding,)
    rewritten = second[:start] + _with_tile_header(second[start:end], *segments) + second[end:]
    path = tmp_path / "invalid_tile_override.dcm"
    _write(path, dataset, [first, rewritten])
    block = _run("input.pydicom_frame", path, frame_number=2)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


def test_custom_packet_limit_accumulates_tile_overrides_across_a_frame():
    first, _ = pydicom.encaps.generate_frames(pydicom.dcmread(TILED).PixelData)
    offsets = _tile_part_offsets(first)
    coding = bytearray(_main_segment(first, b"\xff\x52"))
    coding[4] |= 1
    coding.extend(b"\x11" * (coding[9] + 1))
    struct.pack_into(">H", coding, 2, len(coding) - 2)
    encoded = bytearray(first[:offsets[0, 0][0]])
    size = encoded.index(b"\xff\x51") + 6
    struct.pack_into(">6I", encoded, size, 2048, 2048, 0, 0, 1024, 1024)
    for tile in range(4):
        start, end = offsets[tile, 0]
        encoded.extend(_with_tile_header(first[start:end], coding))
    encoded.extend(b"\xff\xd9")
    options = {"columns": 2048, "rows": 2048, "bits_stored": 16, "pixel_representation": 1}
    with pytest.raises(ValidationError, match="exceed 1,048,576 packets per frame"):
        _check_codestream(bytes(encoded), options)


def test_missing_quality_layer_tile_part_does_not_emit_partial_result(tmp_path):
    pytest.importorskip("gdcm")
    dataset = pydicom.dcmread(LAYERED)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    second = second.rstrip(b"\0")
    offsets = _tile_part_offsets(second)
    assert len(offsets) == 27
    start, end = offsets[8, 2]
    path = tmp_path / "missing_final_layer.dcm"
    _write(path, dataset, [first, second[:start] + second[end:]])
    block = _run("input.pydicom_volume", path)
    assert block.state == "error" and "every declared tile part" in block.error
    assert not block.current_emissions


def _tlm(entries, *, sequence=0, flags=0x50):
    index_bytes = (flags >> 4) & 3
    length_bytes = 4 if flags & 0x40 else 2
    body = bytes((sequence, flags)) + b"".join(
        tile.to_bytes(index_bytes, "big") + length.to_bytes(length_bytes, "big")
        if index_bytes else length.to_bytes(length_bytes, "big")
        for tile, length in entries
    )
    return b"\xff\x55" + struct.pack(">H", len(body) + 2) + body


@pytest.mark.parametrize("flags", [0x00, 0x10, 0x60])
def test_decodes_complete_tile_length_tables(tmp_path, flags):
    pytest.importorskip("gdcm")
    dataset = pydicom.dcmread(TILED if flags == 0 else TILE_PARTS)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    first = first.rstrip(b"\0")
    offsets = _tile_part_offsets(first)
    entries = [(tile, end - start) for (tile, _), (start, end) in offsets.items()]
    boundary = offsets[0, 0][0]
    if flags:
        data = bytearray(first)
        for start, _ in offsets.values():
            data[start + 11] = 0  # The main-header table supplies the counts.
        first = bytes(data)
    table = _tlm(entries[:4], flags=flags) + _tlm(entries[4:], sequence=1, flags=flags)
    encoded = first[:boundary] + table + first[boundary:]
    path = tmp_path / "table.dcm"
    _write(path, dataset, [encoded, second], fragments=2)
    block = _run("input.pydicom_frame", path)
    assert block.state == "pass", block.error
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True, index=0)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(block.last_result.outputs["image"].image)[0], expected)


@pytest.mark.parametrize(
    ("defect", "error"),
    [
        ("wrong_length", "does not match the tile part"),
        ("wrong_tile", "does not match the tile part"),
        ("missing_entry", "does not match the tile part"),
        ("extra_entry", "lists absent tile parts"),
        ("segment_gap", "must start at zero and be consecutive"),
        ("duplicate_segment", "empty, truncated, or duplicated"),
        ("malformed_flags", "Invalid JPEG 2000 tile-length table flags"),
        ("truncated_entry", "has an incomplete entry"),
        ("count_conflict", "Invalid or inconsistent JPEG 2000 tile-part count"),
    ],
)
def test_inconsistent_tile_length_tables_do_not_reach_gdcm(tmp_path, monkeypatch, defect, error):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid JPEG 2000 tile-length table reached GDCM")

    monkeypatch.setattr(
        decoders, "JPEG2000LosslessDecoder",
        SimpleNamespace(available_plugins=("gdcm",), as_array=unexpected),
    )
    dataset = pydicom.dcmread(TILE_PARTS)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    second = second.rstrip(b"\0")
    offsets = _tile_part_offsets(second)
    entries = [(tile, end - start) for (tile, _), (start, end) in offsets.items()]
    tile, length = entries[0]
    sequence = 0
    boundary = offsets[0, 0][0]
    if defect in ("missing_entry", "extra_entry"):
        last_tile = entries[-1][0]
        mutated = bytearray(second)
        for (index, _), (start, _) in offsets.items():
            if index == last_tile:
                mutated[start + 11] = 0  # Isolate the table completeness check.
        second = bytes(mutated)
    if defect == "wrong_length":
        entries[0] = (tile, length + 1)
    elif defect == "wrong_tile":
        entries[0] = (tile + 1, length)
    elif defect == "missing_entry":
        entries.pop()
    elif defect == "extra_entry":
        entries.append(entries[-1])
    elif defect == "segment_gap":
        sequence = 1
    elif defect == "count_conflict":
        mutated = bytearray(second)
        mutated[boundary + 11] = 3
        second = bytes(mutated)
    table = _tlm(entries, sequence=sequence)
    if defect == "duplicate_segment":
        table += table
    if defect == "malformed_flags":
        table = table[:5] + b"\x51" + table[6:]
    if defect == "truncated_entry":
        table = table[:2] + struct.pack(">H", len(table) - 3) + table[4:-1]
    path = tmp_path / "bad_table.dcm"
    _write(path, dataset, [first, second[:boundary] + table + second[boundary:]])
    block = _run("input.pydicom_frame", path, frame_number=2)
    assert block.state == "error" and error in block.error
    assert not block.current_emissions


def test_decodes_interleaved_tile_parts_with_implicit_final_length(tmp_path):
    pytest.importorskip("gdcm")
    dataset = pydicom.dcmread(TILE_PARTS)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    offsets = _tile_part_offsets(first)
    assert len(offsets) == 36
    start = offsets[0, 0][0]
    end = offsets[8, 3][1]
    ordered = sorted(offsets, key=lambda key: (key[1], key[0]))
    parts = [first[part_start:part_end] for part_start, part_end in (offsets[key] for key in ordered)]
    final_part = bytearray(parts[-1])
    struct.pack_into(">I", final_part, 6, 0)
    interleaved = first[:start] + b"".join(parts[:-1]) + final_part + first[end:]
    path = tmp_path / "interleaved.dcm"
    _write(path, dataset, [interleaved, second], fragments=3)
    block = _run("input.pydicom_frame", path)
    assert block.state == "pass", block.error
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True, index=0)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(block.last_result.outputs["image"].image)[0], expected)


@pytest.mark.parametrize(
    ("defect", "error"),
    [
        ("skipped_part", "duplicated or out of sequence"),
        ("duplicate_part", "duplicated or out of sequence"),
        ("missing_last_part", "does not contain every declared tile part"),
        ("different_count", "Invalid or inconsistent JPEG 2000 tile-part count"),
        ("unspecified_count", "Invalid or inconsistent JPEG 2000 tile-part count"),
        ("exceeds_cap", "exceeds 32 parts per tile"),
    ],
)
def test_invalid_multipart_layout_does_not_reach_gdcm(tmp_path, monkeypatch, defect, error):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid JPEG 2000 tile parts reached GDCM")

    monkeypatch.setattr(
        decoders, "JPEG2000LosslessDecoder",
        SimpleNamespace(available_plugins=("gdcm",), as_array=unexpected),
    )
    dataset = pydicom.dcmread(TILE_PARTS)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    encoded = bytearray(second.rstrip(b"\0"))
    offsets = _tile_part_offsets(encoded)
    part_start, part_end = offsets[2, 1]
    if defect == "skipped_part":
        del encoded[part_start:part_end]
    elif defect == "duplicate_part":
        encoded[part_start + 10] = 0
    elif defect == "missing_last_part":
        start, end = offsets[2, 3]
        del encoded[start:end]
    elif defect == "different_count":
        encoded[part_start + 11] = 3
    elif defect == "unspecified_count":
        encoded[part_start + 11] = 0
    else:
        encoded[part_start + 11] = 33
    path = tmp_path / "invalid_parts.dcm"
    _write(path, dataset, [first, bytes(encoded)])
    block = _run("input.pydicom_frame", path, frame_number=2)
    assert block.state == "error" and error in block.error
    assert not block.current_emissions


def test_missing_gdcm_has_an_actionable_message(monkeypatch):
    from pydicom.pixels import decoders

    monkeypatch.setattr(decoders, "JPEG2000LosslessDecoder", SimpleNamespace(available_plugins=()))
    block = _run("input.pydicom_frame", JPEG2000)
    assert block.state == "error" and 'pip install ".[dicom-compression]"' in block.error


def test_selected_encoded_byte_limit_applies_to_all_fragments(tmp_path, monkeypatch):
    from pydicom.pixels import decoders

    monkeypatch.setattr(decoders, "JPEG2000LosslessDecoder", SimpleNamespace(available_plugins=("gdcm",)))
    dataset = pydicom.dcmread(JPEG2000)
    first, _ = pydicom.encaps.generate_frames(dataset.PixelData)
    path = tmp_path / "over_budget.dcm"
    _write(path, dataset, [first, bytes(1024**2 + 2)], fragments=2)
    block = _run("input.pydicom_frame", path, frame_number=2, maximum_encoded_mib=1)
    assert block.state == "error" and "Maximum encoded MiB" in block.error
    assert not block.current_emissions


def test_malformed_later_codestream_does_not_emit_partial_volume(tmp_path):
    pytest.importorskip("gdcm")
    dataset = pydicom.dcmread(JPEG2000)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    path = tmp_path / "incomplete.dcm"
    _write(path, dataset, [first, second[:second.rindex(b"\xff\xd9")]])
    block = _run("input.pydicom_volume", path)
    assert block.state == "error" and "missing its end marker" in block.error
    assert not block.current_emissions


def test_general_jpeg2000_syntax_preserves_a_reversible_fixture(tmp_path):
    pytest.importorskip("gdcm")
    dataset = pydicom.dcmread(JPEG2000)
    frames = list(pydicom.encaps.generate_frames(dataset.PixelData))
    path = tmp_path / "general_reversible.dcm"
    _write(path, dataset, frames, syntax=GENERAL_SYNTAX)
    block = _run("input.pydicom_volume", path)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    assert outputs["header"]["transfer_syntax"]["uid"] == GENERAL_SYNTAX
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)


def test_saved_lossy_jpeg2000_volume_preserves_decoded_samples_and_history(tmp_path):
    pytest.importorskip("gdcm")
    saved = tmp_path / "lossy.json"
    with ProjectSession.open(EXAMPLE / "jpeg_2000/assemble_jpeg2000_lossy_volume.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        assert session.run()["passed"]
        outputs = session.graph.blocks["volume"].last_result.outputs
        actual = sitk.GetArrayFromImage(outputs["image"].image)
        decoded = pydicom.pixels.pixel_array(LOSSY, raw=True, decoding_plugin="gdcm")
        original = pydicom.pixels.pixel_array(NATIVE, raw=True)
        np.testing.assert_array_equal(actual, decoded)
        error = np.abs(actual.astype(np.int32) - original.astype(np.int32))
        assert 0 < error.mean() < 8 and error.max() <= 48
        assert outputs["info"]["grid"]["origin_xyz"] == [116, -123, 82]
        assert outputs["header"]["transfer_syntax"]["uid"] == GENERAL_SYNTAX
        history = outputs["header"]["compression_history"]
        assert history["LossyImageCompression"] == "01"
        assert history["LossyImageCompressionMethod"] == "ISO_15444_1"
        assert 5 < float(history["LossyImageCompressionRatio"]) < 6
        assert all(plane["compression_history"] == history for plane in outputs["planes"])


def test_selects_a_lossy_jpeg2000_frame_from_split_fragments(tmp_path):
    pytest.importorskip("gdcm")
    dataset = pydicom.dcmread(LOSSY)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    path = tmp_path / "selected_lossy.dcm"
    _write(path, dataset, [bytes(len(first)), second], syntax=GENERAL_SYNTAX, fragments=2)
    block = _run("input.pydicom_frame", path, frame_number=2)
    assert block.state == "pass", block.error
    expected = pydicom.pixels.pixel_array(LOSSY, raw=True, index=1, decoding_plugin="gdcm")
    np.testing.assert_array_equal(sitk.GetArrayFromImage(block.last_result.outputs["image"].image)[0], expected)


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("irreversible_under_lossless_uid", "needs reversible monochrome coding"),
        ("inconsistent_quantization", "requires an explicit quantization step for each sub-band"),
    ],
)
def test_rejects_inconsistent_lossy_jpeg2000_before_decoding(tmp_path, monkeypatch, defect, message):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid JPEG 2000 codestream reached GDCM")

    fake = SimpleNamespace(available_plugins=("gdcm",), as_array=unexpected)
    monkeypatch.setattr(decoders, "JPEG2000LosslessDecoder", fake)
    monkeypatch.setattr(decoders, "JPEG2000Decoder", fake)
    dataset = pydicom.dcmread(LOSSY)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    syntax = SYNTAX
    if defect == "inconsistent_quantization":
        syntax = GENERAL_SYNTAX
        start = second.index(b"\xff\x5c") + 4
        second = second[:start] + b"\x41" + second[start + 1:]
    path = tmp_path / "invalid_lossy_j2k.dcm"
    _write(path, dataset, [first, second], syntax=syntax)
    block = _run("input.pydicom_frame", path, frame_number=2)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions
