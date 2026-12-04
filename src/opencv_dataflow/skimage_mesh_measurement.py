"""Extract calibrated label surfaces and measure the area of triangle meshes."""

import math
from itertools import product

import numpy as np

from .core import Block, Port, Result
from .meshes import MAX_FACES, TriangleMesh, render_wireframe
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .simpleitk_image import geometry, sitk_module
from .skimage_histogram_match import _volume_array, _volume_selection
from .skimage_regions import INSTALL

_MAX_SURFACE_CELLS = 250_000
_AREA_CHUNK_FACES = 65_536
_FACE_RANGE = NumericRange(1, MAX_FACES, whole=True)


def _surface_window(foreground, pad_background):
    """Keep the labeled bounds plus one neighbor layer and return its grid offset."""
    bounds = [np.flatnonzero(foreground.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))]
    low = np.asarray([indices[0] for indices in bounds]) - 1
    stop = np.asarray([indices[-1] for indices in bounds]) + 2
    start = np.maximum(low, 0)
    end = np.minimum(stop, foreground.shape)
    window = foreground[tuple(slice(a, b) for a, b in zip(start, end, strict=True))]
    touches = bool(np.any(start != low) or np.any(end != stop))
    if pad_background and touches:
        window = np.pad(window, list(zip(start - low, stop - end, strict=True)))
        start = low
    return window, start, touches


def _surface_cell_count(window):
    shape = tuple(size - 1 for size in window.shape)
    first = window[:-1, :-1, :-1]
    crossing = np.zeros(shape, dtype=bool)
    for corner in product((0, 1), repeat=3):
        other = tuple(slice(a, a + length) for a, length in zip(corner, shape, strict=True))
        crossing |= first != window[other]
    return int(np.count_nonzero(crossing))


def _physical_mesh(vertices, faces, start, grid, units, frame):
    direction = np.asarray(grid["direction_xyz"]).reshape(3, 3)
    spacing = np.asarray(grid["spacing_xyz"])
    origin = np.asarray(grid["origin_xyz"])
    xyz = (vertices[:, ::-1].astype(np.float64) + start[::-1]) * spacing
    physical = xyz @ direction.T + origin
    if not np.isfinite(physical).all() or np.any(np.abs(physical) > np.finfo(np.float32).max):
        raise ValidationError("Surface coordinates exceed the mesh's float32 range")
    stored = physical.astype(np.float32)
    # A half-voxel step must survive conversion to the app's float32 mesh storage.
    rounding_error = (stored.astype(np.float64) - origin) @ direction - xyz
    if np.any(np.abs(rounding_error) / spacing >= 0.25):
        raise ValidationError("Surface coordinates exceed float32 precision for this voxel spacing")
    # ZYX to XYZ reverses the native descent winding. A reflected grid reverses it again.
    if np.linalg.det(direction) < 0:
        faces = faces[:, ::-1]
    return TriangleMesh(stored, faces, units, frame)


class MeshFromVolumeLabel(Block):
    type_id, title = "skimage.mesh_from_volume_label", "Extract mesh from volume label"
    category = block_type = "3D vision"
    subtype = "Mesh geometry"
    description = "Extract a triangle mesh from a label at the half-voxel boundary."
    inputs = (
        Port("labels", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("mesh", "mesh", required=False), Port("report", "data"))
    defaults = {
        "label": 1,
        "method": "lewiner",
        "boundary": "pad_background",
        "units": "unitless",
        "frame": "volume_physical",
        "max_faces": 250_000,
    }
    parameter_choices = {
        "method": ("lewiner", "lorensen"),
        "boundary": ("pad_background", "open", "require_interior"),
        "units": ("unitless", "mm", "m"),
    }
    parameter_ranges = {
        "label": NumericRange(-(2**31), 2**32 - 1, whole=True),
        "max_faces": _FACE_RANGE,
    }
    parameter_help = {
        "label": "Extract only this integer label ID.",
        "method": "Native marching cubes algorithm. Lewiner resolves ambiguous cases.",
        "boundary": (
            "Pad background closes where a label meets a volume face. Open uses only in-grid "
            "crossings. Require interior fails if the selection touches a volume face."
        ),
        "units": "Length unit assigned to the existing grid. Does not rescale coordinates.",
        "frame": "Name for the volume's physical coordinate frame in the mesh metadata.",
        "max_faces": "Withhold a mesh above this triangle count.",
    }
    input_help = {
        "labels": "Calibrated 3D scalar integer label volume.",
        "mask": "Optional same-grid mask. Voxels outside it become background before extraction.",
    }
    payload_reference = "labels"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        frame = p["frame"]
        if not isinstance(frame, str) or not frame.strip() or len(frame) > 256:
            raise ValidationError("Enter a frame name of up to 256 characters", "frame")

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        source, labels = _volume_array(inputs["labels"], sitk)
        if labels.dtype.kind not in "iu":
            raise ValidationError("Surface extraction requires an integer label volume")
        mask = _volume_selection(inputs.get("mask"), source, sitk)
        label = int(p["label"])
        foreground = labels == np.int64(label)
        if mask is not None:
            foreground &= mask
        report = {
            "label": label,
            "foreground_voxels": int(np.count_nonzero(foreground)),
            "boundary": p["boundary"],
            "method": p["method"],
            "grid": geometry(source),
            "touches_volume_boundary": False,
            "face_count": 0,
        }

        def no_surface(reason, message):
            return Result(
                {"mesh": NO_VALUE, "report": report},
                passed=False,
                fail_reasons=[reason],
                message=message,
            )

        if not report["foreground_voxels"]:
            return no_surface("label_not_found", f"Label {label} is absent in the selection")
        window, start, touches = _surface_window(foreground, p["boundary"] == "pad_background")
        report["touches_volume_boundary"] = touches
        if touches and p["boundary"] == "require_interior":
            return no_surface(
                "label_touches_volume_boundary", f"Label {label} touches a volume face"
            )
        cells = _surface_cell_count(window)
        if not cells:
            return no_surface("no_label_surface", "No foreground-to-background surface cells")
        if cells > _MAX_SURFACE_CELLS:
            raise ValidationError("Too many surface cells; narrow the selected volume")
        try:
            from skimage.measure import marching_cubes
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        vertices, faces, _, _ = marching_cubes(
            window, level=0.5, method=p["method"], allow_degenerate=False
        )
        if len(faces) > p["max_faces"]:
            raise ValidationError("Surface exceeds the configured triangle budget", "max_faces")
        mesh = _physical_mesh(
            vertices, faces, start, report["grid"], p["units"], p["frame"].strip()
        )
        report["face_count"] = len(mesh.faces)
        return Result(
            {"mesh": mesh, "report": report},
            message=f"Label {label} · {len(mesh.faces):,} triangles",
            graphics={"Mesh wireframe": render_wireframe(mesh)} if self.capture_graphics else {},
        )


class MeshSurfaceArea(Block):
    type_id, title = "skimage.mesh_surface_area", "Measure mesh surface area"
    category = block_type = "3D vision"
    subtype = "Mesh geometry"
    description = "Sum the area of a triangle mesh in squared mesh units."
    inputs = (Port("mesh", "mesh"),)
    outputs = (Port("area", "number"), Port("report", "data"))
    defaults = {"max_faces": 250_000}
    parameter_ranges = {"max_faces": _FACE_RANGE}
    parameter_help = {"max_faces": "Maximum number of input triangles to measure."}
    input_help = {"mesh": "Triangle mesh. Open surfaces are supported."}
    output_help = {
        "area": "Sum of the input triangle areas in squared mesh units.",
        "report": "Input length unit, coordinate frame, triangle count, and measured area.",
    }
    payload_reference = "mesh"
    preview_safe = parallel_safe = process_inputs_readonly = True

    def process(self, inputs):
        mesh = inputs["mesh"]
        face_count = len(mesh.faces)
        if face_count > self.parameters["max_faces"]:
            raise ValidationError("Mesh exceeds the configured triangle budget", "max_faces")
        try:
            from skimage.measure import mesh_surface_area
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        vertices = mesh.vertices.astype(np.float64)
        parts = []
        for start in range(0, face_count, _AREA_CHUNK_FACES):
            if self._cancelled():
                raise InterruptedError("Mesh surface measurement cancelled")
            parts.append(
                float(mesh_surface_area(vertices, mesh.faces[start : start + _AREA_CHUNK_FACES]))
            )
        area = math.fsum(parts)
        return Result(
            {
                "area": area,
                "report": {
                    "area": area,
                    "length_unit": mesh.units,
                    "frame": mesh.frame,
                    "face_count": face_count,
                },
            },
            message=f"Area · {area:.6g} {mesh.units}²",
        )
