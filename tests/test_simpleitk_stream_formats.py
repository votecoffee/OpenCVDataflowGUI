import math
import struct
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.assistant_api import ProjectSession
from opencv_dataflow.blocks import builtin_registry

sitk = pytest.importorskip("SimpleITK")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples/SimpleITK Tools/cryo_em_tiles"


@pytest.mark.parametrize(
    ("extension", "format_name", "unit"),
    [
        ("mrc", "MRC", "angstrom"),
        ("vtk", "VTK", "unspecified"),
    ],
)
def test_real_cryo_em_tiles_assemble_exact_density(tmp_path, extension, format_name, unit):
    original = sitk.ReadImage(str(EXAMPLE / "emd_1894_crop.mrc"))
    copied = tmp_path / "replay.json"
    with ProjectSession.open(EXAMPLE / f"cryo_em_{extension}_tiles.json") as session:
        session.save(copied)
    with ProjectSession.open(copied) as session:
        receipt = session.run(all_images=True)
        assert receipt["passed"] and receipt["stop_reason"] == "sources_exhausted"
        assert len(receipt["runs"]) == 8
        source = session.graph.blocks["tiles"].last_result.outputs["info"]["source"]
        assert source["format"] == format_name and source["coordinate_unit"] == unit
        result = session.graph.blocks["assembled"].last_result
        assert result.outputs["info"]["coordinate_unit"] == unit
        rebuilt = result.outputs["image"].image
        assert rebuilt.GetPixelID() == original.GetPixelID()
        assert np.array_equal(
            sitk.GetArrayViewFromImage(rebuilt), sitk.GetArrayViewFromImage(original)
        )
        assert rebuilt.GetOrigin() == pytest.approx(original.GetOrigin(), abs=1e-5)
        assert rebuilt.GetSpacing() == pytest.approx(original.GetSpacing(), abs=1e-6)
        assert rebuilt.GetDirection() == original.GetDirection()


def _mrc_header(shape, endian="<", extended=0):
    header = bytearray(1024)
    struct.pack_into(endian + "10i", header, 0, *shape, 1, 0, 0, 0, *shape)
    struct.pack_into(endian + "6f", header, 40, *shape, 90, 90, 90)
    struct.pack_into(endian + "3i", header, 64, 1, 2, 3)
    struct.pack_into(endian + "2i", header, 88, 1, extended)
    struct.pack_into(endian + "3f", header, 196, 2, 3, 5)
    header[208:216] = b"MAP " + (b"DD\0\0" if endian == "<" else b"\x11\x11\0\0")
    return bytes(header)


def _vtk_header(shape, components=1, point_count=None, encoding="BINARY"):
    x, y, z = shape
    count = math.prod(shape) if point_count is None else point_count
    return (
        "# vtk DataFile Version 3.0\nstreaming test volume\n"
        f"{encoding}\nDATASET STRUCTURED_POINTS\nDIMENSIONS {x} {y} {z}\n"
        f"ORIGIN 2 3 5\nSPACING 1 1 1\nPOINT_DATA {count}\n"
        f"SCALARS density short {components}\nLOOKUP_TABLE default\n"
    ).encode("ascii")


@pytest.mark.parametrize("suffix", [".mrc", ".vtk"])
def test_large_volume_decodes_one_tile_inside_sample_budget(tmp_path, suffix):
    shape = (16384, 1024, 2)
    path = tmp_path / f"large{suffix}"
    header = _mrc_header(shape) if suffix == ".mrc" else _vtk_header(shape)
    with path.open("wb") as stream:
        stream.write(header)
        stream.write(struct.pack("<h" if suffix == ".mrc" else ">h", 419))
        stream.truncate(len(header) + math.prod(shape) * 2)
    source = builtin_registry().create(
        "input.simpleitk_tiles",
        parameters={
            "path": str(path),
            "tile_size_xyz": [4096, 64, 1],
            "maximum_tile_mib": 1,
        },
    )
    source.execute({})
    assert source.state == "pass"
    outputs = source.last_result.outputs
    assert outputs["image"].image[0, 0, 0] == 419
    assert outputs["info"]["decoded_bytes"] == 524_288
    assert outputs["info"]["source"]["size_xyz"] == list(shape)


def test_big_endian_rec_with_extended_header(tmp_path):
    shape = (6, 5, 4)
    path = tmp_path / "density.rec"
    data = np.arange(math.prod(shape), dtype=">i2").reshape(4, 5, 6)
    path.write_bytes(_mrc_header(shape, ">", extended=128) + bytes(128) + data.tobytes())
    source = builtin_registry().create(
        "input.simpleitk_tiles",
        parameters={
            "path": str(path),
            "tile_size_xyz": [3, 5, 4],
        },
    )
    source.execute({})
    source.execute({})
    assert source.state == "pass"
    output = source.last_result.outputs["image"].image
    assert output.GetOrigin() == (5, 3, 5)
    assert np.array_equal(sitk.GetArrayViewFromImage(output), data[:, :, 3:])


def test_vtk_reads_interleaved_components_without_treating_them_as_voxels(tmp_path):
    shape = (6, 5, 4)
    pixels = np.arange(3 * math.prod(shape), dtype=">i2").reshape(4, 5, 6, 3)
    path = tmp_path / "vector.vtk"
    path.write_bytes(_vtk_header(shape, components=3) + pixels.tobytes())
    source = builtin_registry().create(
        "input.simpleitk_tiles",
        parameters={
            "path": str(path),
            "tile_size_xyz": [4, 3, 2],
        },
    )
    source.execute({})
    assert source.state == "pass"
    output = source.last_result.outputs["image"].image
    assert output.GetNumberOfComponentsPerPixel() == 3
    assert np.array_equal(sitk.GetArrayViewFromImage(output), pixels[:2, :3, :4, :])


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("permuted_mrc", "XYZ axis order"),
        ("missing_mrc_pixels", "shorter"),
        ("huge_mrc_extension", "extended header"),
        ("ascii_vtk", "binary legacy VTK"),
        ("bad_vtk_count", "point count"),
        ("missing_vtk_pixels", "shorter"),
        ("ambiguous_vtk_attribute", "binary SCALARS"),
    ],
)
def test_unsupported_layout_stops_before_emitting(tmp_path, kind, message):
    shape = (6, 5, 4)
    suffix = ".map" if kind.endswith("mrc") or "_mrc_" in kind else ".vtk"
    path = tmp_path / f"invalid{suffix}"
    data = bytes(math.prod(shape) * 2)
    if kind == "permuted_mrc":
        header = bytearray(_mrc_header(shape))
        struct.pack_into("<3i", header, 64, 2, 1, 3)
    elif kind == "missing_mrc_pixels":
        header, data = _mrc_header(shape), data[:-2]
    elif kind == "huge_mrc_extension":
        header = _mrc_header(shape, extended=1024**2 + 1)
    elif kind == "ascii_vtk":
        header = _vtk_header(shape, encoding="ASCII")
    elif kind == "bad_vtk_count":
        header = _vtk_header(shape, point_count=1)
    elif kind == "missing_vtk_pixels":
        header, data = _vtk_header(shape), data[:-2]
    else:
        header = _vtk_header(shape).replace(b"SCALARS density", b"VECTORS density")
    path.write_bytes(header + data)
    reader = builtin_registry().create("input.simpleitk_tiles", parameters={"path": str(path)})
    reader.execute({})
    assert reader.state == "error" and message in reader.error
    assert reader.replay_stalled and not any(reader.current_emissions.values())
