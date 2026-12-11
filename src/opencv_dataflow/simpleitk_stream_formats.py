"""Checked binary headers and subregion reads for MRC and legacy VTK volumes."""

import math
import os
import struct
from dataclasses import dataclass

import numpy as np

from .parameter_validation import ValidationError
from .tiff_page_access import file_stamp

_MAX_MRC_EXTENDED_HEADER = 1024**2
_MRC_MODES = {1: "int16", 2: "float32", 6: "uint16"}
_VTK_TYPES = {
    b"unsigned_char": "uint8",
    b"short": "int16",
    b"unsigned_short": "uint16",
    b"int": "int32",
    b"unsigned_int": "uint32",
    b"float": "float32",
    b"double": "float64",
    b"vtktypeint64": "int64",
    b"vtktypeuint64": "uint64",
}


@dataclass(frozen=True)
class VolumeHeader:
    stamp: tuple
    stored_bytes: int
    data_offset: int
    endian: str
    size: tuple
    dtype: str
    components: int
    origin: tuple
    spacing: tuple


def inspect_mrc(path):
    with path.open("rb") as stream:
        source = os.fstat(stream.fileno())
        raw = stream.read(1024)
    endian = {b"DA": "<", b"DD": "<", b"\x11\x11": ">"}.get(raw[212:214])
    if len(raw) != 1024 or raw[208:212] != b"MAP " or endian is None:
        raise ValidationError(
            "MRC needs a complete MAP header and a recognized byte-order stamp", "path"
        )
    x, y, z, mode, sx, sy, sz, mx, my, mz = struct.unpack_from(endian + "10i", raw)
    cells = struct.unpack_from(endian + "3f", raw, 40)
    angles = struct.unpack_from(endian + "3f", raw, 52)
    axis_order = struct.unpack_from(endian + "3i", raw, 64)
    space_group, extended = struct.unpack_from(endian + "2i", raw, 88)
    origin = struct.unpack_from(endian + "3f", raw, 196)
    if (
        axis_order != (1, 2, 3)
        or any((sx, sy, sz))
        or any(not math.isclose(angle, 90, rel_tol=0, abs_tol=1e-4) for angle in angles)
    ):
        raise ValidationError(
            "MRC needs XYZ axis order, zero grid start and orthogonal cell angles", "path"
        )
    if (
        min(x, y, mx, my, mz) < 1
        or z < 2
        or not 0 <= space_group <= 230
        or (space_group == 0 and mz != z)
        or not all(math.isfinite(cell) and cell > 0 for cell in cells)
        or not all(math.isfinite(value) for value in origin)
    ):
        raise ValidationError(
            "MRC needs one calibrated 3D volume with finite origin and spacing", "path"
        )
    if mode not in _MRC_MODES:
        raise ValidationError(
            "MRC tile replay supports int16, float32 and uint16 scalar modes", "path"
        )
    if not 0 <= extended <= _MAX_MRC_EXTENDED_HEADER:
        raise ValidationError("MRC extended header exceeds the 1 MiB limit or is invalid", "path")
    spacing = tuple(cell / divisor for cell, divisor in zip(cells, (mx, my, mz)))
    return VolumeHeader(
        file_stamp(source),
        source.st_size - 1024 - extended,
        1024 + extended,
        endian,
        (x, y, z),
        _MRC_MODES[mode],
        1,
        origin,
        spacing,
    )


def _vtk_line(stream):
    line = stream.readline(1025)
    if len(line) > 1024 or not line.endswith(b"\n") or not line.strip() or not line.isascii():
        raise ValidationError(
            "VTK needs a complete bounded ASCII header before its binary pixels", "path"
        )
    return line.strip().lower()


def inspect_vtk(path):
    with path.open("rb") as stream:
        source = os.fstat(stream.fileno())
        magic = _vtk_line(stream)
        _vtk_line(stream)  # title
        encoding, dataset = _vtk_line(stream), _vtk_line(stream).split()
        if (
            not magic.startswith(b"# vtk datafile version ")
            or encoding != b"binary"
            or dataset != [b"dataset", b"structured_points"]
        ):
            raise ValidationError("Use binary legacy VTK STRUCTURED_POINTS", "path")
        dimension = _vtk_line(stream).split()
        fields = {}
        for _ in range(3):
            key, *values = _vtk_line(stream).split()
            fields[key] = values
        if (
            len(dimension) != 4
            or dimension[0] != b"dimensions"
            or fields.keys() != {b"origin", b"spacing", b"point_data"}
            or len(fields[b"origin"]) != 3
            or len(fields[b"spacing"]) != 3
            or len(fields[b"point_data"]) != 1
        ):
            raise ValidationError("VTK needs dimensions, origin, spacing and POINT_DATA", "path")
        attribute = _vtk_line(stream).split()
        if (
            len(attribute) not in (3, 4)
            or attribute[0] != b"scalars"
            or attribute[2] not in _VTK_TYPES
            or _vtk_line(stream).split() != [b"lookup_table", b"default"]
        ):
            raise ValidationError("VTK needs binary SCALARS with the default lookup table", "path")
        try:
            shape = tuple(int(value) for value in dimension[1:])
            origin = tuple(float(value) for value in fields[b"origin"])
            spacing = tuple(float(value) for value in fields[b"spacing"])
            points = int(fields[b"point_data"][0])
            components = int(attribute[3]) if len(attribute) == 4 else 1
        except ValueError as exc:
            raise ValidationError("VTK header contains invalid numeric fields", "path") from exc
        if (
            not all(1 <= side <= 2**31 - 1 for side in shape)
            or shape[2] < 2
            or points != math.prod(shape)
            or not 1 <= components <= 4
            or not all(math.isfinite(value) for value in origin)
            or not all(math.isfinite(value) and value > 0 for value in spacing)
        ):
            raise ValidationError(
                "VTK volume dimensions, point count or geometry are invalid", "path"
            )
        offset = stream.tell()
        return VolumeHeader(
            file_stamp(source),
            source.st_size - offset,
            offset,
            ">",
            shape,
            _VTK_TYPES[attribute[2]],
            components,
            origin,
            spacing,
        )


def _read_samples(stream, offset, dst, dtype):
    stream.seek(offset)
    raw = stream.read(dst.nbytes)
    if len(raw) != dst.nbytes:
        raise ValidationError("Volume pixel data ended during the tile read", "path")
    dst[:] = np.frombuffer(raw, dtype=dtype).reshape(dst.shape)


def read_inline_tile(path, header, start, size):
    nx, ny, _ = header.size
    x, y, z = start
    width, height, depth = size
    dtype = np.dtype(header.dtype)
    stored_dtype = dtype.newbyteorder(header.endian)
    bytes_per_voxel = dtype.itemsize * header.components
    row_stride = nx * bytes_per_voxel
    slice_stride = ny * row_stride
    first = header.data_offset + z * slice_stride + y * row_stride + x * bytes_per_voxel
    pixels = np.empty((depth, height, width, header.components), dtype=dtype)
    with path.open("rb", buffering=0) as stream:
        if file_stamp(os.fstat(stream.fileno())) != header.stamp:
            raise ValidationError(
                "The source volume changed during replay. Reset flow state.", "path"
            )
        for plane in range(depth):
            plane_start = first + plane * slice_stride
            if width == nx:
                _read_samples(stream, plane_start, pixels[plane], stored_dtype)
            else:
                for row in range(height):
                    _read_samples(
                        stream, plane_start + row * row_stride, pixels[plane, row], stored_dtype
                    )
    return pixels[..., 0] if header.components == 1 else pixels
