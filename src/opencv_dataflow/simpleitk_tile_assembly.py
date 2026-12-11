"""Trim overlapping medical tiles and collect a checked complete 3D grid."""

import copy
import math
import re
from dataclasses import dataclass, field, replace

import numpy as np

from .core import Block, Port, Result
from .fail_reasons import merge_reasons
from .outcomes import failed_input
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket
from .simpleitk_image import (
    META_MODEL,
    MedicalImage,
    check_allocation,
    image_metadata,
    pixel_types,
    require_medical,
    set_information,
    sitk_module,
    validate_metadata,
)
from .simpleitk_tiles import tile_axis, tile_origin
from .tickets import DIRECT_CLOCK

_GRID_FIELDS = ("size_xyz", "origin_xyz", "spacing_xyz", "direction_xyz")
_BOUNDS_FIELDS = ("core_start_xyz", "core_size_xyz", "read_start_xyz", "read_size_xyz")
_TILE_ID = re.compile(r"[0-9a-f]{32}")


def _xyz(value, lower, upper):
    return (
        isinstance(value, list)
        and len(value) == 3
        and all(type(side) is int and lower <= side <= upper for side in value)
    )


def _validate_tile(document, image, extent):
    if (
        not isinstance(document, dict)
        or document.get("model") != "simpleitk_tile_v1"
        or document.get("extent", "read") != extent
        or not isinstance(document.get("traversal_id"), str)
        or not _TILE_ID.fullmatch(document["traversal_id"])
        or not isinstance(document.get("filename"), str)
        or not 1 <= len(document["filename"]) <= 512
    ):
        raise ValidationError(f"Expected a medical {extent} tile from a volume replay", "image")

    source = document.get("source")
    shape = source.get("size_xyz") if isinstance(source, dict) else None
    steps, halo = document.get("tile_size_xyz"), document.get("halo_xyz")
    if not _xyz(shape, 1, 2**31 - 1) or not _xyz(steps, 1, 65536) or not _xyz(halo, 0, 65536):
        raise ValidationError("Tile receipt has invalid source, core or halo dimensions", "image")
    grid = {key: source.get(key) for key in _GRID_FIELDS}
    grid["coordinate_unit"] = source.get("coordinate_unit", "unspecified")
    if grid["coordinate_unit"] not in ("angstrom", "unspecified"):
        raise ValidationError("Tile receipt contains an unsupported coordinate unit", "image")
    validate_metadata({**grid, "model": META_MODEL, "dimension": 3, "size_xyz": [1, 1, 1]})

    nx, ny, nz = ((side + step - 1) // step for side, step in zip(shape, steps))
    count, number = document.get("tile_count"), document.get("tile_number")
    if (
        type(count) is not int
        or count != nx * ny * nz
        or type(number) is not int
        or not 1 <= number <= count <= 4096
    ):
        raise ValidationError("Tile number or count does not match the source grid", "image")
    depth_row, column = divmod(number - 1, nx)
    layer, row = divmod(depth_row, ny)
    axes = (
        tile_axis(side, step, border, ordinal * step)
        for side, step, border, ordinal in zip(shape, steps, halo, (column, row, layer))
    )
    bounds = tuple(zip(*axes))
    for name, expected in zip(_BOUNDS_FIELDS, bounds):
        value = document.get(name)
        if not _xyz(value, 0, 2**31 - 1) or tuple(value) != expected:
            raise ValidationError(
                "Tile bounds do not match the source grid and tile number", "image"
            )
    core_start, core_size, read_start, read_size = bounds
    offset = [start - read for start, read in zip(core_start, read_start)]
    if document.get("core_offset_in_tile_xyz") != offset:
        raise ValidationError("Tile core offset does not match its read bounds", "image")
    start, size = (read_start, read_size) if extent == "read" else (core_start, core_size)
    if (
        image.GetSize() != size
        or not np.allclose(image.GetOrigin(), tile_origin(grid, start), rtol=0, atol=1e-6)
        or not np.allclose(image.GetSpacing(), grid["spacing_xyz"], rtol=0, atol=1e-6)
        or not np.allclose(image.GetDirection(), grid["direction_xyz"], rtol=0, atol=1e-6)
    ):
        raise ValidationError(
            "Medical tile image does not match its declared physical grid", "image"
        )
    return grid, core_start, core_size, offset


class TrimMedicalTile(Block):
    type_id, title = "sitk.trim_tile", "Trim medical tile halo"
    category, block_type, subtype = "SimpleITK", "Image processing", "Geometry"
    description = "Keep the nonoverlapping core of a medical volume tile on its physical grid."
    inputs = (Port("image", "sitk"),)
    outputs = (Port("image", "sitk"), Port("info", "data"))
    input_help = {
        "image": "Native source tile or same-grid processed tile with its replay payload."
    }
    output_help = {
        "image": "Core voxels and physical geometry. The receipt retains the read bounds."
    }
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True

    def process(self, inputs):
        image = require_medical(inputs["image"])
        receipt = self.input_payloads["image"].get("medical_tile")
        _, _, size, offset = _validate_tile(receipt, image, "read")
        core = sitk_module().RegionOfInterest(image, size, offset)
        for name, value in image_metadata(image)["tags"].items():
            core.SetMetaData(name, value)
        info = {**receipt, "extent": "core"}
        return Result(
            {"image": MedicalImage(core), "info": info},
            payloads={"image": {"medical_tile": info}, "info": {"medical_tile": info}},
            message=f"Core {receipt['tile_number']}/{receipt['tile_count']}",
        )


def _zyx_window(start, size):
    return tuple(
        slice(offset, offset + length) for offset, length in zip(reversed(start), reversed(size))
    )


@dataclass
class _Assembly:
    traversal_id: str
    signature: tuple
    tags: dict
    cores: dict = field(default_factory=dict)
    passed: bool = True
    fail_reasons: list = field(default_factory=list)


class AssembleMedicalTiles(Block):
    type_id, title = "sitk.assemble_tiles", "Assemble medical tile cores"
    category, block_type, subtype = "SimpleITK", "Image processing", "Geometry"
    description = "Collect all cores from one medical replay and emit a complete physical volume."
    inputs = (Port("image", "sitk"),)
    outputs = (Port("image", "sitk"), Port("info", "data"))
    defaults = {"maximum_workspace_mib": 64}
    parameter_ranges = {"maximum_workspace_mib": NumericRange(1, 768, whole=True)}
    parameter_help = {
        "maximum_workspace_mib": "Budget for retained cores, the assembly array and native volume.",
    }
    input_help = {"image": "A core from Trim medical tile halo, with its medical tile payload."}
    output_help = {
        "image": "Complete volume in the original source grid and processed pixel type.",
        "info": "Coverage progress and the traversal identity.",
    }
    payload_reference = ""
    flow_primary = ("image",)
    preview_safe = False
    requires_serial_execution = process_inputs_readonly = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.reset_runtime()

    def reset_runtime(self):
        self._assembly = None
        self._retired = ()

    def close(self):
        self.reset_runtime()

    def copy_runtime_from(self, other):
        active = other._assembly
        # Private arrays are never written after insertion. Each graph owns its core index.
        self._assembly = replace(active, cores=active.cores.copy()) if active is not None else None
        self._retired = other._retired

    def _retire(self, traversal_id):
        self._retired = (*self._retired[-63:], traversal_id)

    def process(self, inputs):
        image = require_medical(inputs["image"])
        payload = self.input_payloads["image"]
        receipt = payload.get("medical_tile")
        grid, start, size, _ = _validate_tile(receipt, image, "core")
        number, count = receipt["tile_number"], receipt["tile_count"]
        traversal = receipt["traversal_id"]
        if traversal in self._retired:
            raise ValidationError("Tile belongs to a completed or superseded traversal", "image")

        shape = grid["size_xyz"]
        components = image.GetNumberOfComponentsPerPixel()
        pixel_id = image.GetPixelID()
        dtype = pixel_types()[pixel_id]
        check_allocation(shape, components, dtype.itemsize)
        volume_bytes = math.prod(shape) * components * dtype.itemsize
        if 3 * volume_bytes > self.parameters["maximum_workspace_mib"] * 1024**2:
            raise ValidationError(
                "Volume assembly exceeds Maximum workspace MiB", "maximum_workspace_mib"
            )
        signature = (
            grid,
            receipt["tile_size_xyz"],
            receipt["halo_xyz"],
            receipt["filename"],
            pixel_id,
            components,
        )
        tags = image_metadata(image)["tags"]
        assembly = self._assembly
        discarded = 0
        if assembly is None or assembly.traversal_id != traversal:
            if assembly is not None:
                discarded = len(assembly.cores)
                self.logger.warning(
                    "Replacing incomplete medical tile traversal %s with %s (%d cores received)",
                    assembly.traversal_id,
                    traversal,
                    discarded,
                )
                self._retire(assembly.traversal_id)
                self._assembly = None
            assembly = _Assembly(traversal, copy.deepcopy(signature), tags)
        elif assembly.signature != signature:
            raise ValidationError(
                "Medical cores in a traversal must share one grid and pixel type", "image"
            )
        if number in assembly.cores:
            raise ValidationError(f"Duplicate core {number} in medical tile traversal", "image")

        sitk = sitk_module()
        vector = "vector" in image.GetPixelIDTypeAsString()
        samples = sitk.GetArrayFromImage(image)
        if vector and samples.ndim == 3:
            samples = samples[..., None]
        samples.setflags(write=False)
        core = (_zyx_window(start, size), samples)
        common_tags = {key: value for key, value in assembly.tags.items() if tags.get(key) == value}
        incoming_failed = failed_input(ValuePacket(inputs["image"], payload))
        passed = assembly.passed and not incoming_failed
        reasons = merge_reasons(
            assembly.fail_reasons, payload.get("outcome", {}).get("fail_reasons", [])
        )
        received = len(assembly.cores) + 1
        info = {
            "model": "simpleitk_tile_assembly_v1",
            "traversal_id": traversal,
            "filename": receipt["filename"],
            "received_tiles": received,
            "tile_count": count,
            "volume_bytes": volume_bytes,
            "coordinate_unit": grid["coordinate_unit"],
            "complete": received == count,
        }
        if discarded:
            info["discarded_incomplete_cores"] = discarded
        if received < count:
            assembly.cores[number] = core
            assembly.tags, assembly.passed, assembly.fail_reasons = common_tags, passed, reasons
            self._assembly = assembly
            return Result(
                {"image": NO_VALUE, "info": info},
                message=f"Collected {received}/{count} cores",
            )

        array_shape = tuple(reversed(shape)) + ((components,) if vector else ())
        combined = np.empty(array_shape, dtype=dtype)
        for window, values in (*assembly.cores.values(), core):
            combined[window] = values
        native = sitk.GetImageFromArray(combined, isVector=vector)
        set_information(native, {**grid, "model": META_MODEL, "dimension": 3, "tags": common_tags})
        output = MedicalImage(native)
        ticket = getattr(self, "_clock", DIRECT_CLOCK).issue(self.id)
        ticket.update(
            kind="string",
            value=f"{receipt['filename']}#volume",
            session=f"{ticket['session']}:volume:{ticket['sequence']}",
        )
        self._retire(traversal)
        self._assembly = None
        return Result(
            {"image": output, "info": info},
            payloads={
                name: {"ticket": ticket, "medical_tile_assembly": info}
                for name in ("image", "info")
            },
            passed=passed,
            fail_reasons=reasons if not passed else [],
            message=f"Assembled {count}/{count} medical cores",
        )
