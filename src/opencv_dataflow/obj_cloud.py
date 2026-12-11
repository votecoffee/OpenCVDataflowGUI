"""Shared Wavefront OBJ vertex records for bounded mesh interchange."""

import json
import math

import numpy as np

from .geometry_fileio import MAX_GEOMETRY_BYTES

_MAX_LINE_BYTES = 8192
# Midpoint above the largest finite float32, where rounding first overflows.
_FLOAT32_OVERFLOW = math.ldexp(1.0, 128) - math.ldexp(1.0, 103)
OBJ_METADATA_PREFIX = b"# dataflow_metadata "


def obj_values(fields):
    if any(b"_" in field for field in fields):
        raise ValueError("Invalid OBJ number")
    try:
        values = [float(field) for field in fields]
    except ValueError, OverflowError:
        raise ValueError("Invalid OBJ number") from None
    if not all(math.isfinite(value) for value in values):
        raise ValueError("OBJ numbers must be finite")
    return values


def obj_vertex(fields):
    if len(fields) not in (3, 4, 6):
        raise ValueError("OBJ vertex requires XYZ, optional unit weight, or XYZ and RGB")
    values = obj_values(fields)
    xyz = values[:3]
    if any(abs(value) >= _FLOAT32_OVERFLOW for value in xyz):
        raise ValueError("OBJ coordinates exceed the supported float32 range")
    if len(values) == 4 and values[3] != 1:
        raise ValueError("OBJ point-cloud weight must be one")
    rgb = values[3:] if len(values) == 6 else []
    if any(not 0 <= value <= 1 for value in rgb):
        raise ValueError("OBJ vertex RGB values must be normalized from zero to one")
    return xyz, [round(value * 255) for value in rgb]


def obj_lines(stream):
    total_bytes = 0
    row_number = 0
    while line := stream.readline(_MAX_LINE_BYTES + 1):
        row_number += 1
        total_bytes += len(line)
        if len(line) > _MAX_LINE_BYTES:
            raise ValueError(f"OBJ line {row_number} exceeds {_MAX_LINE_BYTES} bytes")
        if total_bytes > MAX_GEOMETRY_BYTES:
            raise ValueError("Geometry files are limited to 256 MiB")
        if row_number == 1:
            line = line.removeprefix(b"\xef\xbb\xbf")
        yield row_number, line.lstrip()


def obj_header(units, frame):
    metadata = json.dumps({"units": units, "frame": frame}, ensure_ascii=True)
    header = OBJ_METADATA_PREFIX + metadata.encode("ascii") + b"\n"
    if len(header) > _MAX_LINE_BYTES:
        raise ValueError("OBJ metadata comment exceeds the line limit")
    return header


def write_obj_vertices(stream, points, colors, normals):
    for first in range(0, len(points), 4096):
        rows = slice(first, first + 4096)
        values = points[rows]
        if colors is not None:
            values = np.column_stack((values, colors[rows].astype(np.float64) / 255))
        fmt = "v " + " ".join(["%.9g"] * values.shape[1])
        np.savetxt(stream, values, fmt=fmt)
    if normals is not None:
        np.savetxt(stream, normals, fmt="vn %.9g %.9g %.9g")
