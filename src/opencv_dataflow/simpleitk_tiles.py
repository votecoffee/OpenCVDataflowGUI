"""Bounded tile reads of 3D MetaImage, MRC and VTK volumes on their physical grids."""

import json
import math
import os
import stat
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from uuid import uuid4

import numpy as np

from .core import Port, Result
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .replay import ReplaySource
from .simpleitk_image import (
    META_MODEL,
    MedicalImage,
    check_allocation,
    pixel_types,
    sitk_module,
    validate_metadata,
)
from .simpleitk_stream_formats import VolumeHeader, inspect_mrc, inspect_vtk, read_inline_tile
from .tiff_page_access import file_stamp

_MIB = 1024**2
_MAX_HEADER_BYTES = _MIB


def inspect_inline_metaimage(path):
    """Check the storage layout before the native reader can resolve any payload files."""
    if path.suffix.lower() != ".mha" or not stat.S_ISREG(path.stat().st_mode):
        raise ValidationError("Choose an uncompressed inline .mha file", "path")
    fields = {}
    remaining = _MAX_HEADER_BYTES
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        while remaining > 0:
            line = stream.readline(remaining + 1)
            if len(line) > remaining or not line.endswith(b"\n"):
                break
            remaining -= len(line)
            name, separator, value = line.strip().partition(b"=")
            if not separator:
                continue
            name, value = name.strip(), value.strip()
            if name in (b"ElementDataFile", b"BinaryData", b"CompressedData", b"HeaderSize"):
                if name in fields:
                    raise ValidationError("MetaImage storage field occurs more than once", "path")
                fields[name] = value
            if name == b"ElementDataFile":
                if (
                    value != b"LOCAL"
                    or fields.get(b"BinaryData", b"").lower() != b"true"
                    or fields.get(b"CompressedData", b"false").lower() != b"false"
                    or fields.get(b"HeaderSize", b"0") != b"0"
                ):
                    raise ValidationError("Use binary, uncompressed inline .mha data", "path")
                return file_stamp(before), before.st_size - stream.tell()
    raise ValidationError("A LOCAL pixel payload must follow the bounded MetaImage header", "path")


def _reader(sitk, path):
    reader = sitk.ImageFileReader()
    reader.SetImageIO("MetaImageIO")
    reader.SetFileName(str(path))
    return reader


def tile_axis(length, core_size, halo, start):
    stop = min(length, start + core_size)
    read_start, read_stop = max(0, start - halo), min(length, stop + halo)
    return start, stop - start, read_start, read_stop - read_start


def tile_origin(grid, start):
    return np.asarray(grid["origin_xyz"]) + (
        np.asarray(grid["direction_xyz"]).reshape(3, 3) @ (np.asarray(start) * grid["spacing_xyz"])
    )


def _axis_tiles(length, core_size, halo):
    for start in range(0, length, core_size):
        yield tile_axis(length, core_size, halo, start)


@dataclass(frozen=True)
class _TilePlan:
    path: Path
    inline: VolumeHeader | None
    stamp: tuple
    source: dict
    tiles: tuple
    bytes_per_voxel: int
    total_decoded_bytes: int

    def ensure_current(self):
        if file_stamp(self.path.stat()) != self.stamp:
            raise ValidationError(
                "The source volume changed during replay. Reset flow state.", "path"
            )


def _plan_tiles(sitk, path, parameters):
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValidationError("Choose a regular volume file", "path")
    suffix = path.suffix.lower()
    header = None
    if suffix == ".mha":
        format_name, unit = "MetaImage", "unspecified"
        stamp, stored_bytes = inspect_inline_metaimage(path)
        reader = _reader(sitk, path)
        reader.ReadImageInformation()
        if not reader.CanStreamRead():
            raise ValidationError("The native MetaImage reader cannot stream this volume", "path")
        shape = reader.GetSize()
        dtype = pixel_types().get(reader.GetPixelID())
        components = reader.GetNumberOfComponents()
        grid = {
            "origin_xyz": list(reader.GetOrigin()),
            "spacing_xyz": list(reader.GetSpacing()),
            "direction_xyz": list(reader.GetDirection()),
        }
    elif suffix in (".mrc", ".rec", ".map"):
        format_name, unit = "MRC", "angstrom"
        header = inspect_mrc(path)
    elif suffix == ".vtk":
        format_name, unit = "VTK", "unspecified"
        header = inspect_vtk(path)
    else:
        raise ValidationError("Use a streamable .mha, .mrc, .rec, .map or .vtk volume", "path")
    if header is not None:
        stamp, stored_bytes = header.stamp, header.stored_bytes
        shape, dtype, components = header.size, np.dtype(header.dtype), header.components
        grid = {
            "origin_xyz": list(header.origin),
            "spacing_xyz": list(header.spacing),
            "direction_xyz": np.eye(3).reshape(-1).tolist(),
        }
    if (
        len(shape) != 3
        or any(not 1 <= side <= 2**31 - 1 for side in shape)
        or dtype is None
        or not 1 <= components <= 16
    ):
        raise ValidationError("Use a 3D real scalar or vector medical volume", "path")
    # Check the physical axes through the existing validator without allocating the source grid.
    validate_metadata({"model": META_MODEL, "dimension": 3, "size_xyz": [1, 1, 1], **grid})
    source = {
        **grid,
        "size_xyz": list(shape),
        "dtype": dtype.name,
        "components": components,
        "format": format_name,
        "coordinate_unit": unit,
    }
    bytes_per_voxel = components * dtype.itemsize
    if stored_bytes < math.prod(shape) * bytes_per_voxel:
        raise ValidationError("Pixel data is shorter than its declared volume", "path")
    core_size = parameters["tile_size_xyz"]
    halo = parameters["halo_xyz"]
    count = math.prod((side + step - 1) // step for side, step in zip(shape, core_size))
    if count > parameters["maximum_tiles"]:
        raise ValidationError(
            f"Tile grid needs {count} reads, above Maximum tiles", "tile_size_xyz", "maximum_tiles"
        )
    x, y, z = (tuple(_axis_tiles(*axis)) for axis in zip(shape, core_size, halo))
    tiles, total_bytes = [], 0
    for za, ya, xa in product(z, y, x):
        tile = tuple(zip(xa, ya, za))
        read_size = tile[3]
        decoded_bytes = math.prod(read_size) * bytes_per_voxel
        if decoded_bytes > parameters["maximum_tile_mib"] * _MIB:
            raise ValidationError(
                "A tile including its halo exceeds Maximum tile MiB",
                "tile_size_xyz",
                "halo_xyz",
                "maximum_tile_mib",
            )
        check_allocation(list(read_size), components, dtype.itemsize)
        tiles.append(tile)
        total_bytes += decoded_bytes
    if total_bytes > parameters["maximum_replay_mib"] * _MIB:
        raise ValidationError(
            "Decoded samples for one traversal, including repeat halo reads, exceed "
            "Maximum replay MiB",
            "tile_size_xyz",
            "halo_xyz",
            "maximum_replay_mib",
        )
    plan = _TilePlan(path, header, stamp, source, tuple(tiles), bytes_per_voxel, total_bytes)
    plan.ensure_current()
    return plan


def _decode_tile(sitk, plan, start, size):
    if plan.inline is None:
        reader = _reader(sitk, plan.path)
        reader.SetExtractIndex(start)
        reader.SetExtractSize(size)
        return reader.Execute()
    pixels = read_inline_tile(plan.path, plan.inline, start, size)
    image = sitk.GetImageFromArray(pixels, isVector=plan.inline.components > 1)
    image.SetOrigin(tile_origin(plan.source, start))
    image.SetSpacing(plan.source["spacing_xyz"])
    image.SetDirection(plan.source["direction_xyz"])
    return image


class ReadMedicalTiles(ReplaySource):
    type_id, title = "input.simpleitk_tiles", "Replay medical volume tiles"
    category, block_type, subtype = "SimpleITK", "Input", "I/O"
    description = "Stream a supported 3D medical volume as bounded tiles with optional overlap."
    outputs = (Port("image", "sitk"), Port("info", "data"))
    defaults = {
        "path": "",
        "path_base": "project",
        "tile_size_xyz": [128, 128, 32],
        "halo_xyz": [0, 0, 0],
        "maximum_tiles": 4096,
        "maximum_tile_mib": 32,
        "maximum_replay_mib": 4096,
        "repeat": "stop",
    }
    parameter_choices = {
        "path_base": ("project", "working_directory"),
        "repeat": ("stop", "loop"),
    }
    parameter_ranges = {
        "maximum_tiles": NumericRange(1, 4096, whole=True),
        "maximum_tile_mib": NumericRange(1, 256, whole=True),
        "maximum_replay_mib": NumericRange(1, 65536, whole=True),
    }
    parameter_help = {
        "path": "Streamable 3D MetaImage, MRC (.mrc/.rec/.map) or binary legacy VTK volume.",
        "tile_size_xyz": "Core width, height and depth in voxels. Edge tiles are clipped.",
        "halo_xyz": "Extra voxels on both sides of each core axis, clipped at the source boundary.",
        "maximum_tiles": "Reject the grid before reading pixels if it needs more tile reads.",
        "maximum_tile_mib": "Maximum decoded sample bytes for one tile, including its halo.",
        "maximum_replay_mib": "Maximum decoded sample bytes for one full traversal.",
        "repeat": "Stop after the last tile or loop. Reset flow state to reopen the source.",
    }
    output_help = {
        "image": "Tile and halo in native type, with the physical origin of the first read voxel.",
        "info": "Source grid, tile number, XYZ core and read bounds, and decoded bytes.",
    }
    preview_safe = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset_runtime()

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["path"], str) or "\0" in p["path"]:
            raise ValidationError("Enter a streamable volume file path", "path")
        for name, minimum in (("tile_size_xyz", 1), ("halo_xyz", 0)):
            value = p[name]
            if (
                not isinstance(value, list)
                or len(value) != 3
                or any(type(side) is not int or not minimum <= side <= 65536 for side in value)
            ):
                raise ValidationError(f"Use three whole XYZ values from {minimum} to 65536", name)

    def reset_runtime(self):
        self._sequence = {
            "signature": None,
            "plan": None,
            "cursor": 0,
            "finished": False,
            "traversal_id": None,
        }

    def snapshot_runtime(self):
        return self._sequence.copy()

    def restore_runtime(self, snapshot):
        self._sequence = snapshot.copy()

    def copy_runtime_from(self, other):
        self.restore_runtime(other.snapshot_runtime())

    @property
    def exhausted(self):
        return self.finite_source and self._sequence["finished"]

    def issue_source_ticket(self):
        p = self.parameters
        signature = (json.dumps(p, sort_keys=True), self.project_dir)
        if signature != self._sequence["signature"]:
            self.reset_runtime()
            self._sequence.update(signature=signature, finished=True)
            if not p["path"].strip():
                raise ValidationError("Choose a streamable volume file", "path")
            path = Path(p["path"])
            if p["path_base"] == "project" and not path.is_absolute():
                if self.project_dir is None:
                    raise ValidationError("Save or open the project to use a relative file", "path")
                path = self.project_dir / path
            plan = _plan_tiles(sitk_module(), path.resolve(strict=True), p)
            self._sequence.update(plan=plan, selected=plan.path, finished=False)

        state = self._sequence
        if state["finished"]:
            return None
        plan = state["plan"]
        index = state["cursor"] % len(plan.tiles)
        try:
            plan.ensure_current()
            ticket = super().issue_source_ticket()
        except OSError, ValueError:
            state["finished"] = True
            raise
        if index == 0:
            state["traversal_id"] = uuid4().hex
        state["cursor"] = index + 1
        state["finished"] = self.finite_source and state["cursor"] == len(plan.tiles)
        if self.ticket_settings["mode"] == "auto_number":
            ticket.update(
                kind="string",
                value=f"{plan.path.name}#tile={index + 1}",
                session=f"{ticket['session']}:file:{ticket['sequence']}",
            )
        return ticket

    def process(self, inputs):
        if self._source_ticket is None:
            return Result({"image": NO_VALUE, "info": NO_VALUE}, message="Medical tiles complete")
        plan = self._sequence["plan"]
        number = self._sequence["cursor"]
        start, size, read_start, read_size = plan.tiles[number - 1]
        try:
            tile = _decode_tile(sitk_module(), plan, read_start, read_size)
            plan.ensure_current()
            output = MedicalImage(tile)
            grid = plan.source
            if (
                tile.GetSize() != read_size
                or tile.GetNumberOfComponentsPerPixel() != grid["components"]
                or pixel_types()[tile.GetPixelID()].name != grid["dtype"]
                or not np.allclose(
                    tile.GetOrigin(), tile_origin(grid, read_start), rtol=0, atol=1e-6
                )
                or not np.allclose(tile.GetDirection(), grid["direction_xyz"], rtol=0, atol=1e-6)
                or not np.allclose(tile.GetSpacing(), grid["spacing_xyz"], rtol=0, atol=1e-6)
            ):
                raise ValidationError("Decoded tile differs from the planned physical grid or type")
        except OSError, RuntimeError, ValueError:
            self._sequence["finished"] = True
            raise
        info = {
            "model": "simpleitk_tile_v1",
            "filename": plan.path.name,
            "tile_number": number,
            "tile_count": len(plan.tiles),
            "traversal_id": self._sequence["traversal_id"],
            "tile_size_xyz": self.parameters["tile_size_xyz"],
            "halo_xyz": self.parameters["halo_xyz"],
            "source": grid,
            "core_start_xyz": list(start),
            "core_size_xyz": list(size),
            "read_start_xyz": list(read_start),
            "read_size_xyz": list(read_size),
            "core_offset_in_tile_xyz": [core - read for core, read in zip(start, read_start)],
            "decoded_bytes": math.prod(read_size) * plan.bytes_per_voxel,
            "replay_decoded_bytes": plan.total_decoded_bytes,
        }
        return Result(
            {"image": output, "info": info},
            payloads={"image": {"medical_tile": info}},
            message=f"Tile {number}/{len(plan.tiles)} · {plan.path.name}",
        )
