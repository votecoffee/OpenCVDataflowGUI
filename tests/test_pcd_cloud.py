"""Exercise organized PCD rows, invalid samples and interoperability layouts."""

import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from opencv_dataflow.blocks import builtin_registry
from opencv_dataflow.cloud_io import LoadCloud, SaveCloud, read_cloud, write_cloud
from opencv_dataflow.core import Graph
from opencv_dataflow.pcd_lzf import compress_lzf, decompress_lzf
from opencv_dataflow.pointclouds import PointCloud

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EXAMPLE = EXAMPLES / "custom tools/organized_pcd"
RGBD_REVIEW = EXAMPLES / "applications/rgbd_archive_review"


@pytest.fixture
def organized_binary(tmp_path):
    path = tmp_path / "padded.pcd"
    header = (
        b"VERSION 0.7\n"
        b"FIELDS z _ feature x _ y normal_x normal_y normal_z rgba\n"
        b"SIZE 4 1 2 4 1 4 4 4 4 4\n"
        b"TYPE F U I F U F F F F F\n"
        b"COUNT 1 1 2 1 1 1 1 1 1 1\n"
        b"WIDTH 3\nHEIGHT 2\nVIEWPOINT 0.25 -0.5 3 0 1 0 0\nPOINTS 6\nDATA binary\n"
    )
    rows = []
    for i in range(6):
        z = {1: float("nan"), 5: float("inf")}.get(i, 9.5)
        normal = (0, 0, 0) if i == 3 else (0, -3, 0)
        # Alpha 0xff decorates a float NaN bit pattern. RGB must be read bitwise.
        color = 0xFFC21234 + i
        rows.append(struct.pack("<fB2hfBf3fI", z, 67, -56, 86, i, 43, -i, *normal, color))
    path.write_bytes(header + b"".join(rows))
    return path


def test_binary_offsets_counts_padding_nonfinite_and_packed_color(organized_binary):
    cloud = read_cloud(organized_binary, units="mm", frame="camera")
    np.testing.assert_array_equal(cloud.pixels, [[0, 0], [2, 0], [1, 1]])
    np.testing.assert_array_equal(cloud.points, [[0, 0, 9.5], [2, -2, 9.5], [4, -4, 9.5]])
    np.testing.assert_array_equal(cloud.colors, [[194, 18, 52], [194, 18, 54], [194, 18, 56]])
    np.testing.assert_array_equal(cloud.normals, [[0, -1, 0]] * 3)
    assert cloud.source_size == (3, 2)
    assert cloud.metadata["pcd_viewpoint"] == {
        "frame": "camera",
        "units": "mm",
        "values": [0.25, -0.5, 3, 0, 1, 0, 0],
    }
    with pytest.raises(ValueError, match="including holes"):
        read_cloud(organized_binary, max_points=5)


@pytest.mark.parametrize("encoding", ["ascii", "binary", "binary_compressed"])
def test_save_block_restores_grid_after_subset_and_reordering(tmp_path, organized_binary, encoding):
    loaded = LoadCloud(parameters={"path": str(organized_binary), "units": "mm"}).execute({})
    cloud = loaded.outputs["cloud"].subset([2, 0])
    out = tmp_path / "réseau.pcd"
    tool = SaveCloud(
        parameters={
            "path": str(out),
            "pcd_encoding": encoding,
            "pcd_organization": "source_pixels",
        }
    )
    result = tool.execute({"cloud": cloud})
    assert result.passed
    data = out.read_bytes()
    header, body = data.split(f"DATA {encoding}\n".encode(), 1)
    assert b"WIDTH 3\nHEIGHT 2\n" in header and b"POINTS 6\n" in header
    if encoding == "binary":
        rows = list(struct.iter_unpack("<6fI", body))
        assert len(rows) == 6
        assert np.isnan(np.array(rows)[[1, 2, 3, 5], :6]).all()
        assert rows[4][-1] == 0xC21238
    elif encoding == "binary_compressed":
        compressed_size, uncompressed_size = struct.unpack_from("<II", body)
        assert compressed_size == len(body[8:])
        assert uncompressed_size == 6 * 7 * 4
        raw = decompress_lzf(body[8:], uncompressed_size)
        assert struct.unpack_from("<I", raw, (6 * 6 + 4) * 4)[0] == 0xC21238
    else:
        assert body.splitlines()[4].endswith(b"12718648")
        assert body.splitlines()[2] == b"nan nan nan nan nan nan 0"
    reopened = read_cloud(out)
    assert reopened.source_size == (3, 2)
    assert reopened.units == "mm" and reopened.metadata == cloud.metadata
    for attr in ("points", "normals", "pixels", "colors"):
        np.testing.assert_array_equal(getattr(reopened, attr), getattr(cloud, attr)[::-1])
    assert tool.execute({"cloud": cloud}) is None
    assert out.read_bytes() == data


@pytest.mark.parametrize(
    "old,new,error",
    [
        (b"HEIGHT 2", b"HEIGHT 3", "POINTS does not match"),
        (b"SIZE 4 1 2", b"SIZE 4 1", "must describe the same fields"),
        (b"TYPE F U I", b"TYPE F U X", "Unsupported PCD type"),
        (b"DATA binary", b"DATA gzip", "requires DATA"),
        (b"VIEWPOINT 0.25 -0.5 3 0 1 0 0", b"VIEWPOINT 0 0 0 0 0 0 0", "VIEWPOINT"),
    ],
)
def test_reject_malformed_binary_headers(organized_binary, old, new, error):
    path = organized_binary.with_name("invalid.pcd")
    path.write_bytes(organized_binary.read_bytes().replace(old, new, 1))
    with pytest.raises(ValueError, match=error):
        read_cloud(path)


def test_lzf_literal_short_match_and_overlapping_extended_match():
    # Independently laid out tokens: three literals, a short distance-3 match,
    # and a distance-3 extended match with a 12-byte length.
    encoded = bytes.fromhex("026162636002e00302")
    assert decompress_lzf(encoded, 20) == b"abcabcabcabcabcabcab"
    repeated = bytes(range(128)) * 50
    result = compress_lzf(repeated)
    assert len(result) < len(repeated) // 8
    assert decompress_lzf(result, len(repeated)) == repeated


def test_compressed_pcd_field_planes_and_unsupported_vector(tmp_path):
    path = tmp_path / "field-planes.pcd"
    header = (
        b"VERSION 0.7\n"
        b"FIELDS x _ descriptor z y rgb source_index\n"
        b"SIZE 4 1 1 4 4 4 4\nTYPE F U U F F F I\nCOUNT 1 1 2 1 1 1 1\n"
        b"WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary_compressed\n"
    )
    # The named vector is point-major within its plane. PCL excludes "_" padding
    # from the stream. This payload is an independent literal-only LZF encoding.
    raw = struct.pack(
        "<2f4B4f2I2i", 1, 2, 11, 12, 21, 22, 3, 4, 5, 6, 0x00607292, 0x00C21234, 3, 4,
    )
    data = bytes([31]) + raw[:32] + bytes([len(raw) - 33]) + raw[32:]
    path.write_bytes(header + struct.pack("<II", len(data), len(raw)) + data)
    result = LoadCloud(parameters={"path": str(path)}).execute({})
    assert result.passed
    cloud = result.outputs["cloud"]
    np.testing.assert_array_equal(cloud.points, [[1, 5, 3], [2, 6, 4]])
    np.testing.assert_array_equal(cloud.colors, [[96, 114, 146], [194, 18, 52]])
    np.testing.assert_array_equal(cloud.attributes["source_index"], [3, 4])
    assert cloud.metadata["pcd_ignored_fields"] == ["descriptor"]
    assert "descriptor" in result.message


@pytest.mark.parametrize(
    "body,error",
    [
        (b"", "size prefix"),
        (struct.pack("<II", 8, 9), "uncompressed length"),
        (struct.pack("<II", 256 * 1024 * 1024 + 1, 12), "body length"),
        (struct.pack("<II", 2, 12) + b"\x20\x00", "back-reference"),
        (struct.pack("<II", 2, 12) + b"\x03\x00", "literal length"),
        (struct.pack("<II", 1, 12) + b"\xe0", "match length"),
        (struct.pack("<II", 1, 12) + b"\x20", "match distance"),
        (struct.pack("<II", 2, 12) + b"\x00x", "declared uncompressed length"),
        (struct.pack("<II", 0, 12) + b"\x00", "body length"),
    ],
)
def test_reject_malformed_compressed_bodies(tmp_path, body, error):
    path = tmp_path / "bad.pcd"
    path.write_bytes(
        b"FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nWIDTH 1\nHEIGHT 1\nPOINTS 1\n"
        b"DATA binary_compressed\n" + body
    )
    with pytest.raises(ValueError, match=error):
        read_cloud(path)


def test_reject_compressed_layout_above_decode_budget(tmp_path):
    path = tmp_path / "oversized.pcd"
    path.write_bytes(
        b"FIELDS x y z feature\nSIZE 4 4 4 8\nTYPE F F F F\nCOUNT 1 1 1 4096\n"
        b"WIDTH 8192\nHEIGHT 1\nPOINTS 8192\nDATA binary_compressed\n"
        + struct.pack("<II", 0, 8192 * (12 + 8 * 4096))
    )
    with pytest.raises(ValueError, match="uncompressed length"):
        read_cloud(path)


@pytest.mark.parametrize("extra", [False, True])
def test_reject_binary_body_length_mismatch(organized_binary, extra):
    data = organized_binary.read_bytes()
    path = organized_binary.with_name("wrong-length.pcd")
    path.write_bytes(data + b"\x00" if extra else data[:-1])
    with pytest.raises(ValueError, match="body length"):
        read_cloud(path)


def test_legacy_ascii_and_typed_colors_validate_rows(tmp_path):
    path = tmp_path / "legacy.pcd"
    path.write_bytes(b"FIELDS x y z\nPOINTS 1\nDATA ascii\n1 2 3\n")
    cloud = read_cloud(path)
    assert cloud.source_size is None and cloud.pixels is None
    np.testing.assert_array_equal(cloud.points, [[1, 2, 3]])
    header = b"FIELDS x y z rgb\nTYPE F F F U\nPOINTS 1\nDATA ascii\n"
    path.write_bytes(header + b"1 2 3 4294967296\n")
    with pytest.raises(ValueError, match="value in rgb"):
        read_cloud(path)
    path.write_bytes(header + b"1 2 3 123\n2 3 4 321\n")
    with pytest.raises(ValueError, match="beyond its declared"):
        read_cloud(path)


def test_source_grid_export_requires_bounded_unique_pixels(tmp_path):
    path = tmp_path / "organized.pcd"
    plain = PointCloud([[0, 0, 0]])
    duplicate = PointCloud([[0, 0, 0], [1, 1, 1]], pixels=[[0, 1]] * 2, source_size=(1, 2))
    large = PointCloud([[0, 0, 0]], pixels=[[0, 0]], source_size=(4096, 2048))
    for cloud, match in (
        (plain, "source pixel grid"),
        (duplicate, "same source pixel"),
        (large, "2 million"),
    ):
        with pytest.raises(ValueError, match=match):
            write_cloud(path, cloud, True, pcd_organization="source_pixels")
        assert not path.exists()


@pytest.mark.local_examples
@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_saved_example_preserves_grid_and_geometry(profile):
    graph = Graph.load(EXAMPLE / "organized_pcd.json", builtin_registry())
    try:
        graph.set_run_profile(profile)
        graph.run()
        binary, ascii_cloud = (
            graph.blocks[key].last_result.outputs["cloud"] for key in ("binary", "ascii")
        )
        assert binary.source_size == ascii_cloud.source_size == (64, 44)
        assert 2000 < len(binary.points) < 64 * 44
        assert binary.frame == "reference_scan" and binary.units == "mm"
        for attr in ("points", "normals", "pixels", "colors"):
            np.testing.assert_array_equal(getattr(binary, attr), getattr(ascii_cloud, attr))
        for key in ("view_binary", "view_ascii"):
            assert graph.blocks[key].last_result.passed
    finally:
        graph.close()

@pytest.mark.local_examples
@pytest.mark.parametrize("profile", ["debug", "lean"])
def test_measured_rgbd_archive_and_missing_return_control(tmp_path, profile):
    case = tmp_path / "rgbd_review"
    shutil.copytree(RGBD_REVIEW, case)
    facts = json.loads((case / "provenance.json").read_text(encoding="utf-8"))
    registry = builtin_registry()
    expected = facts["expected_visible"]
    for filename, count in (
        ("project.json", expected), ("missing_returns.json", facts["missing_control_visible"]),
    ):
        graph = Graph.load(case / filename, registry)
        try:
            graph.set_run_profile(profile)
            graph.run()
            projection = graph.blocks["project"].last_result.outputs
            measurements = graph.blocks["verify"].last_result.outputs["measurements"]
            report = projection["report"]
            archive = graph.blocks["archive"].last_result.outputs["cloud"]
            assert archive.source_size == tuple(facts["crop_xywh"][2:])
            assert report["visible_points"] == report["covered_pixels"] == count
            assert report["reference_occluded_points"] == 0
            assert report["in_front_of_reference_points"] == 0
            assert measurements["missing_pixels"] == expected - count
            assert measurements["extra_pixels"] == 0
            assert graph.blocks["judgment"].last_result.final_judgment is (count == expected)
            cols, rows = archive.pixels.T
            original = graph.blocks["color"].last_result.outputs["image"]
            np.testing.assert_array_equal(
                projection["color"][rows, cols], original[rows, cols, ::-1],
            )
        finally:
            graph.close()


@pytest.mark.local_examples
def test_rgbd_archive_color_controls_preserve_geometry_after_save_as(tmp_path):
    case = tmp_path / "color_archive"
    shutil.copytree(RGBD_REVIEW, case)
    expected = read_cloud(case / "assets/measured.pcd")
    registry = builtin_registry()
    facts = (
        ("color_integrity.json", 18234, 0, None),
        ("swapped_channels.json", 18234, 17846, "cloud_color_out_of_tolerance"),
        ("missing_color.json", 0, 0, "cloud_color_missing"),
    )
    for filename, count, mismatched, reason in facts:
        graph = Graph.load(case / filename, registry)
        relocated = tmp_path / f"saved_{filename}"
        try:
            graph.save(relocated)
        finally:
            graph.close()

        graph = Graph.load(relocated, registry)
        try:
            graph.filmstrip_enabled = True
            graph.run()
            cloud = graph.blocks["archive"].last_result.outputs["cloud"]
            np.testing.assert_array_equal(cloud.points, expected.points)
            np.testing.assert_array_equal(cloud.pixels, expected.pixels)
            assert cloud.source_size == expected.source_size
            projection = graph.blocks["project"].last_result
            assert projection.outputs["report"]["visible_points"] == 18234
            assert graph.blocks["verify"].last_result.passed
            result = projection.outputs["report"]["color_comparison"]
            assert result["eligible_pixels"] == 18234 and result["compared_pixels"] == count
            assert result["mismatched_pixels"] == mismatched
            final = graph.blocks["judgment"].last_result
            assert final.final_judgment is (reason is None)
            assert [entry["code"] for entry in final.fail_reasons] == ([reason] if reason else [])
            assert [row["state"] for row in graph.filmstrip.snapshot()] == [
                "pass" if reason is None else "fail",
            ]
            if mismatched:
                assert len(projection.drawings["Archive color mismatches"].objects) > 0
                overlay_message = graph.blocks["color_review"].last_result.message
                assert overlay_message.startswith("Overlaid 1 layers")
        finally:
            graph.close()
