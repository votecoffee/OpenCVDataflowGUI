"""Check the bounded monochrome DICOM HTJ2K Lossless profile."""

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
NATIVE = EXAMPLE / "p40_two_frame_excerpt.dcm"
HTJ2K = EXAMPLE / "htj2k/p40_two_frame_htj2k.dcm"
SYNTAX = pydicom.uid.HTJ2KLossless
RPCL = EXAMPLE / "htj2k/p40_two_frame_htj2k_rpcl.dcm"
RPCL_SYNTAX = pydicom.uid.HTJ2KLosslessRPCL
LOSSY = EXAMPLE / "htj2k/p40_two_frame_htj2k_lossy.dcm"
GENERAL_SYNTAX = pydicom.uid.HTJ2K


def _require_decoder(syntax=SYNTAX):
    from pydicom.pixels import get_decoder

    if "pylibjpeg" not in get_decoder(syntax).available_plugins:
        pytest.skip("Install the dicom-htj2k extra for native decoder tests")


def _write(path, dataset, frames, *, syntax=SYNTAX, fragments=1):
    dataset.file_meta.TransferSyntaxUID = syntax
    dataset.PixelData = pydicom.encaps.encapsulate(frames, fragments_per_frame=fragments)
    dataset["PixelData"].VR = "OB"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)


def _run(type_id, path, **settings):
    block = builtin_registry().create(type_id, parameters={"path": str(path), **settings})
    block.execute({})
    return block


@pytest.mark.parametrize(
    ("project", "syntax"),
    [("assemble_htj2k_volume", SYNTAX), ("assemble_htj2k_rpcl_volume", RPCL_SYNTAX)],
)
def test_saved_htj2k_volume_preserves_the_original_mri_after_save_as(tmp_path, project, syntax):
    _require_decoder(syntax)
    saved = tmp_path / "saved.json"
    with ProjectSession.open(EXAMPLE / "htj2k" / f"{project}.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        assert session.run()["passed"]
        assert session.graph.blocks["review"].state == "pass"
        outputs = session.graph.blocks["volume"].last_result.outputs
        assert outputs["header"]["transfer_syntax"]["uid"] == syntax
        assert outputs["info"]["grid"]["size_xyz"] == [64, 56, 2]
        assert outputs["info"]["grid"]["origin_xyz"] == [116, -123, 82]
        expected = pydicom.pixels.pixel_array(NATIVE, raw=True)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)


def test_legacy_split_htj2k_frame_stays_readable_without_decoding_its_neighbor(tmp_path):
    _require_decoder()
    dataset = pydicom.dcmread(HTJ2K)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    path = tmp_path / "selected.dcm"
    _write(path, dataset, [bytes(len(first)), second], fragments=2)
    block = _run("input.pydicom_frame", path, frame_number=2)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    assert outputs["frame"]["grid"]["origin_xyz"] == [116, -123, 83]
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True, index=1)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image)[0], expected)


def test_selects_an_rpcl_frame_without_decoding_its_neighbor(tmp_path):
    _require_decoder(RPCL_SYNTAX)
    dataset = pydicom.dcmread(RPCL)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    path = tmp_path / "selected.dcm"
    _write(path, dataset, [bytes(len(first)), second], syntax=RPCL_SYNTAX)
    block = _run("input.pydicom_frame", path, frame_number=2)
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    assert outputs["frame"]["grid"]["origin_xyz"] == [116, -123, 83]
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True, index=1)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image)[0], expected)


@pytest.mark.parametrize(
    ("type_id", "source", "first_file", "second_file"),
    [
        ("input.pydicom_series", "classic", "baseline-07.dcm", "baseline-06.dcm"),
        ("input.pydicom_concatenation", "enhanced", "part_b.dcm", "part_a.dcm"),
    ],
)
@pytest.mark.parametrize(("fixture", "syntax", "fragments"), [(HTJ2K, SYNTAX, 2), (RPCL, RPCL_SYNTAX, 1)])
def test_assembles_stacks_with_mixed_transfer_syntaxes(
    tmp_path, type_id, source, first_file, second_file, fixture, syntax, fragments,
):
    _require_decoder(syntax)
    if source == "classic":
        directory = ROOT / "examples/SimpleITK Tools/dicom_series/data"
    else:
        directory = EXAMPLE / "enhanced_concatenation/data"
    first_instance = pydicom.dcmread(directory / first_file)
    first, _ = pydicom.encaps.generate_frames(pydicom.dcmread(fixture).PixelData)
    _write(tmp_path / first_file, first_instance, [first], syntax=syntax, fragments=fragments)
    (tmp_path / second_file).write_bytes((directory / second_file).read_bytes())
    registry = builtin_registry()
    inventory = registry.create(
        "input.pydicom_inventory",
        parameters={"directory": str(tmp_path), "series_uid": str(first_instance.SeriesInstanceUID)},
    )
    selected = inventory.execute({}).outputs["selected"]
    block = registry.create(type_id, parameters={"directory": str(tmp_path)})
    block.execute({"selected": selected})
    assert block.state == "pass", block.error
    outputs = block.last_result.outputs
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)
    assert outputs["planes"][0]["transfer_syntax_uid"] == syntax


@pytest.mark.parametrize("signed", [False, True])
def test_decodes_unsigned_byte_and_signed_twelve_bit_samples(tmp_path, signed):
    _require_decoder()
    # OpenJPH 0.32.0 raw input, reversible LRCP, three decomposition levels.
    if signed:
        samples = np.array([[-2048, -7, 0], [1, 800, 2047]], dtype=np.int16)
        samples = samples.repeat(8, axis=0).repeat(8, axis=1)
        encoded = bytes.fromhex(
            "ff4fff51002940000000001800000010000000000000000000000018000000100000000000000000"
            "00018b0101ff500008000200000006ff52000c00000001000304044001ff5c000d20687070707070"
            "70686868ff64001700014f70656e4a50482056657220302e33322e302eff90000a0000000000f800"
            "01ff93c002bcdf1876b1a703b5c2c90085037b3600c0015d0005740015a0813926f74e346afc0024"
            "037b360089516714711428d60064017b360093a8226d1de5fa00220178b600c0016dc0016d400169"
            "80f7d88d3fc5012f4c37d78608306c30b272ce07305cde1200227900ff3838e7c4faf989f883228a"
            "60023600f216b38c3119002759000fad40acac0355f002161168c21d108037db00c002e860016fc0"
            "02acf7df5ff79f444192bb8e0dd14dc78edd74f39f14e53989c28111ca388b82827f00ff7fff7f67"
            "e277c99289c2eebfff7ef7800005281efd90807bf662819cb0016bd4fcf878001014405800ffd9"
        )
    else:
        samples = np.arange(96, dtype=np.uint8).reshape(8, 12)
        encoded = bytes.fromhex(
            "ff4fff51002940000000000c0000000800000000000000000000000c000000080000000000000000"
            "0001070101ff500008000200000002ff52000c00000001000304044001ff5c000d20485050505050"
            "50484848ff64001700014f70656e4a50482056657220302e33322e302eff90000a00000000004400"
            "01ff93c026c7b500423400a009806cf600223400c012401380fa9b730034a50024775500c0258055"
            "80f0d80be400d6ccccfee00cf7c9ecb700ffd9"
        )
    classic = ROOT / "examples/SimpleITK Tools/dicom_series/data/baseline-06.dcm"
    dataset = pydicom.dcmread(classic)
    dataset.Rows, dataset.Columns = samples.shape
    dataset.BitsAllocated, dataset.BitsStored = (16, 12) if signed else (8, 8)
    dataset.HighBit = dataset.BitsStored - 1
    dataset.PixelRepresentation = int(signed)
    path = tmp_path / "samples.dcm"
    _write(path, dataset, [encoded])
    block = _run("input.pydicom_frame", path)
    assert block.state == "pass", block.error
    np.testing.assert_array_equal(sitk.GetArrayFromImage(block.last_result.outputs["image"].image)[0], samples)


@pytest.mark.parametrize(
    ("marker", "offset", "value", "message"),
    [
        (b"\xff\x50", 1, b"\x64", "requires a Part 15 capability marker"),
        (b"\xff\x50", 8, b"\x20", "requires reversible HT-only, single-set capabilities"),
        (b"\xff\x50", 8, b"\x80", "requires reversible HT-only, single-set capabilities"),
        (b"\xff\x50", 9, b"\x2a", "requires reversible HT-only, single-set capabilities"),
        (b"\xff\x52", 12, b"\0", "requires single-layer HT code-blocks"),
        (b"\xff\x52", 13, b"\0", "needs reversible monochrome coding"),
        (b"\xff\x90", 11, b"\x02", "requires a single tile part"),
    ],
)
def test_inconsistent_ht_profile_is_rejected_before_decoder(tmp_path, monkeypatch, marker, offset, value, message):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("Unqualified HTJ2K codestream reached the decoder")

    monkeypatch.setattr(
        decoders, "HTJ2KLosslessDecoder",
        SimpleNamespace(available_plugins=("pylibjpeg",), as_array=unexpected),
    )
    dataset = pydicom.dcmread(HTJ2K)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    start = second.index(marker) + offset
    mutated = second[:start] + value + second[start + len(value):]
    path = tmp_path / "invalid.dcm"
    _write(path, dataset, [first, mutated])
    block = _run("input.pydicom_frame", path, frame_number=2)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


def test_missing_htj2k_plugin_names_the_optional_extra(monkeypatch):
    from pydicom.pixels import decoders

    monkeypatch.setattr(decoders, "HTJ2KLosslessDecoder", SimpleNamespace(available_plugins=()))
    result = _run("input.pydicom_frame", HTJ2K)
    assert result.state == "error" and 'pip install ".[dicom-htj2k]"' in result.error


def test_general_htj2k_also_decodes_a_reversible_codestream(tmp_path):
    _require_decoder(GENERAL_SYNTAX)
    dataset = pydicom.dcmread(HTJ2K)
    frames = list(pydicom.encaps.generate_frames(dataset.PixelData))
    path = tmp_path / "other_uid.dcm"
    _write(path, dataset, frames, syntax=GENERAL_SYNTAX)
    result = _run("input.pydicom_volume", path)
    assert result.state == "pass", result.error
    outputs = result.last_result.outputs
    expected = pydicom.pixels.pixel_array(NATIVE, raw=True)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(outputs["image"].image), expected)
    assert "compression_history" not in outputs["header"]


def test_saved_lossy_htj2k_example_preserves_decoder_values_and_compression_history(tmp_path):
    _require_decoder(GENERAL_SYNTAX)
    saved = tmp_path / "lossy.json"
    with ProjectSession.open(EXAMPLE / "htj2k/assemble_htj2k_lossy_volume.json") as session:
        session.save(saved)
    with ProjectSession.open(saved) as session:
        assert session.run()["passed"]
        outputs = session.graph.blocks["volume"].last_result.outputs
        reconstructed = sitk.GetArrayFromImage(outputs["image"].image)
        encoded = pydicom.pixels.pixel_array(LOSSY, raw=True, decoding_plugin="pylibjpeg")
        original = pydicom.pixels.pixel_array(NATIVE, raw=True)
        np.testing.assert_array_equal(reconstructed, encoded)
        error = np.abs(reconstructed.astype(np.int32) - original.astype(np.int32))
        assert 0 < error.mean() < 12 and error.max() <= 64
        assert outputs["info"]["grid"]["origin_xyz"] == [116, -123, 82]
        assert outputs["header"]["transfer_syntax"]["uid"] == GENERAL_SYNTAX
        history = outputs["header"]["compression_history"]
        assert history["LossyImageCompression"] == "01"
        assert history["LossyImageCompressionMethod"] == "ISO_15444_15"
        assert 10 < float(history["LossyImageCompressionRatio"]) < 11
        assert all(plane["compression_history"] == history for plane in outputs["planes"])


def test_reports_ordered_lossy_history_on_a_native_dicom(tmp_path):
    dataset = pydicom.dcmread(NATIVE)
    dataset.LossyImageCompression = "01"
    dataset.LossyImageCompressionMethod = ["ISO_10918_1", "ISO_15444_15"]
    dataset.LossyImageCompressionRatio = ["6.50", "10.25"]
    path = tmp_path / "native_history.dcm"
    pydicom.dcmwrite(path, dataset, enforce_file_format=True)
    block = _run("input.pydicom_header", path)
    assert block.state == "pass", block.error
    history = block.last_result.outputs["header"]["compression_history"]
    assert history == {
        "LossyImageCompression": "01",
        "LossyImageCompressionMethod": ["ISO_10918_1", "ISO_15444_15"],
        "LossyImageCompressionRatio": ["6.50", "10.25"],
    }


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("no_irreversible_capability", "needs reversible monochrome coding"),
        ("wrong_quantization", "requires an explicit quantization step for each sub-band"),
        ("lossy_in_lossless_syntax", "requires reversible HT-only, single-set capabilities"),
        ("split_fragment", "requires one DICOM fragment per frame"),
    ],
)
def test_rejects_inconsistent_lossy_htj2k_before_decoding(tmp_path, monkeypatch, defect, message):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("Unqualified HTJ2K data reached the decoder")

    fake = SimpleNamespace(available_plugins=("pylibjpeg",), as_array=unexpected)
    monkeypatch.setattr(decoders, "HTJ2KDecoder", fake)
    monkeypatch.setattr(decoders, "HTJ2KLosslessDecoder", fake)
    dataset = pydicom.dcmread(LOSSY)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    encoded = bytearray(second)
    if defect == "no_irreversible_capability":
        encoded[encoded.index(b"\xff\x50") + 9] &= ~0x20
    if defect == "wrong_quantization":
        encoded[encoded.index(b"\xff\x5c") + 4] = 0x21
    syntax = SYNTAX if defect == "lossy_in_lossless_syntax" else GENERAL_SYNTAX
    path = tmp_path / "invalid_lossy.dcm"
    _write(path, dataset, [first, bytes(encoded)], syntax=syntax, fragments=2 if defect == "split_fragment" else 1)
    block = _run("input.pydicom_frame", path, frame_number=2)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("order", "requires resolution-position-component-layer progression"),
        ("missing_table", "requires a tile-length table"),
        ("inconsistent_table", "does not match the tile part"),
        ("oversized_base", "needs a base-resolution width or height of at most 64"),
        ("split_fragment", "requires one DICOM fragment per frame"),
    ],
)
def test_rejects_rpcl_profile_mismatches_before_decoding(tmp_path, monkeypatch, defect, message):
    from pydicom.pixels import decoders

    def unexpected(*args, **kwargs):
        pytest.fail("Unqualified HTJ2K RPCL data reached the decoder")

    monkeypatch.setattr(
        decoders, "HTJ2KLosslessRPCLDecoder",
        SimpleNamespace(available_plugins=("pylibjpeg",), as_array=unexpected),
    )
    dataset = pydicom.dcmread(RPCL)
    first, second = pydicom.encaps.generate_frames(dataset.PixelData)
    encoded = bytearray(second.rstrip(b"\0"))
    table = encoded.index(b"\xff\x55")
    if defect == "order":
        encoded[encoded.index(b"\xff\x52") + 5] = 0
    elif defect == "missing_table":
        length = int.from_bytes(encoded[table + 2:table + 4], "big")
        del encoded[table:table + 2 + length]
    elif defect == "inconsistent_table":
        length = struct.unpack_from(">I", encoded, table + 8)[0]
        struct.pack_into(">I", encoded, table + 8, length + 1)
    elif defect == "oversized_base":
        dataset.Rows = dataset.Columns = 513
        size = encoded.index(b"\xff\x51") + 6
        struct.pack_into(">6I", encoded, size, 513, 513, 0, 0, 513, 513)
    path = tmp_path / "invalid_rpcl.dcm"
    _write(path, dataset, [first, bytes(encoded)], syntax=RPCL_SYNTAX, fragments=2 if defect == "split_fragment" else 1)
    block = _run("input.pydicom_frame", path, frame_number=2)
    assert block.state == "error" and message in block.error
    assert not block.current_emissions
