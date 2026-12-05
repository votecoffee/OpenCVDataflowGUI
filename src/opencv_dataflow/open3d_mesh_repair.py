"""Repair bounded indexed meshes while tracking original face and vertex rows."""

import numpy as np

from .core import Port, Result
from .geometry3d_common import Tool3D
from .meshes import MAX_FACES, MAX_VERTICES, indexed_mesh_edges, render_wireframe, triangle_areas
from .open3d_blocks import _open3d
from .open3d_mesh import _native_mesh
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE


class Open3DMeshRepair(Tool3D):
    type_id, title = "open3d.mesh_repair", "Open3D repair triangle mesh"
    subtype = "Mesh geometry"
    description = "Remove redundant faces, make winding consistent, and rebuild vertex normals."
    payload_reference = "mesh"
    preview_safe = process_inputs_readonly = True
    inputs = (Port("mesh", "mesh"),)
    outputs = (
        Port("mesh", "mesh", required=False),
        Port("report", "data"),
        Port("index_map", "data", required=False),
    )
    defaults = {
        "remove_small_faces": True,
        "minimum_triangle_area": 0.0,
        "remove_duplicate_faces": True,
        "orient_winding": True,
        "normal_mode": "recompute",
        "max_vertices": 250_000,
        "max_faces": 250_000,
    }
    parameter_choices = {"normal_mode": ("recompute", "preserve", "discard")}
    parameter_ranges = {
        "minimum_triangle_area": NumericRange(0),
        "max_vertices": NumericRange(3, MAX_VERTICES, whole=True),
        "max_faces": NumericRange(1, MAX_FACES, whole=True),
    }
    parameter_help = {
        "remove_small_faces": "Drop triangles with area at or below the configured limit.",
        "minimum_triangle_area": "Area floor in squared mesh units. Zero catches collinear faces.",
        "remove_duplicate_faces": "Keep the first face for each set of three vertex indices.",
        "orient_winding": "Make winding consistent across shared edges with Open3D.",
        "normal_mode": "Recompute unit vertex normals, preserve authored normals, or discard them.",
        "max_vertices": "Maximum number of vertices admitted to repair.",
        "max_faces": "Maximum number of faces admitted to repair.",
    }
    output_help = {
        "mesh": "Repaired mesh with original coordinates, RGB and texture coordinates.",
        "report": "Removed face and vertex counts, winding changes, and normal handling.",
        "index_map": "Original face and vertex indices and the source rows whose winding changed.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_outputs = [name for name in self.exposed_outputs if name != "index_map"]

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        for field in ("remove_small_faces", "remove_duplicate_faces", "orient_winding"):
            if type(p[field]) is not bool:
                raise ValidationError("Use a checkbox value", field)

    def process(self, inputs):
        source, p = inputs["mesh"], self.parameters
        n, vertex_count = len(source.faces), len(source.vertices)
        if n > p["max_faces"] or vertex_count > p["max_vertices"]:
            raise ValidationError("Mesh exceeds the repair budget", "max_vertices", "max_faces")
        source.validate()
        report = {
            "model": "open3d_mesh_repair_v1",
            "units": source.units,
            "frame": source.frame,
            "input_faces": n,
            "input_vertices": vertex_count,
            "native_version": None,
        }
        outputs = dict(mesh=NO_VALUE, report=report, index_map=NO_VALUE)
        if self._cancelled():
            return self._result(outputs, "cancelled", "Mesh repair cancelled")

        rows = np.arange(n)
        if p["remove_small_faces"]:
            areas = triangle_areas(source.vertices, source.faces)
            rows = rows[areas > p["minimum_triangle_area"]]
        report["removed_small_faces"] = n - len(rows)
        before_duplicates = len(rows)
        if p["remove_duplicate_faces"] and len(rows):
            keys = np.sort(source.faces[rows], axis=1)
            _, first = np.unique(keys, axis=0, return_index=True)
            rows = rows[np.sort(first)]
        report["removed_duplicate_faces"] = before_duplicates - len(rows)
        if not len(rows):
            report.update(output_faces=0, output_vertices=0)
            return self._result(outputs, "empty", "Face removal left no triangles")

        mesh, vertex_rows = source.subset_faces(rows)
        report.update(output_faces=len(rows), output_vertices=len(vertex_rows))
        _, incident = indexed_mesh_edges(mesh.faces, len(mesh.vertices))
        nonmanifold_edges = int(np.count_nonzero(incident > 2))
        report["nonmanifold_edges"] = nonmanifold_edges
        if p["orient_winding"] and nonmanifold_edges:
            return self._result(
                outputs, "nonmanifold_edges", "Winding repair needs at most two faces per edge"
            )
        if self._cancelled():
            return self._result(outputs, "cancelled", "Mesh repair cancelled")

        normal_mode = p["normal_mode"]
        native = None
        if p["orient_winding"] or normal_mode == "recompute":
            o3d = _open3d()
            native = _native_mesh(o3d, mesh)
            report["native_version"] = o3d.__version__
        flipped = np.zeros(len(rows), dtype=bool)
        if p["orient_winding"]:
            if not native.orient_triangles():
                return self._result(outputs, "nonorientable", "Open3D could not orient the mesh")
            oriented = np.asarray(native.triangles)
            if not np.array_equal(np.sort(oriented, axis=1), np.sort(mesh.faces, axis=1)):
                raise RuntimeError("Open3D winding repair changed the input face correspondence")
            flipped = np.any(oriented != mesh.faces, axis=1)
            mesh.faces = oriented.copy()
        if self._cancelled():
            return self._result(outputs, "cancelled", "Mesh repair cancelled")

        if normal_mode == "discard":
            mesh.normals = None
        elif normal_mode == "recompute":
            native.compute_vertex_normals(normalized=False)
            normals = np.asarray(native.vertex_normals)
            lengths = np.linalg.norm(normals, axis=1)
            if not np.isfinite(lengths).all() or (lengths == 0).any():
                report["undefined_vertex_normals"] = int(
                    np.count_nonzero(~np.isfinite(lengths) | (lengths == 0))
                )
                return self._result(
                    outputs, "undefined_normals", "Some vertices have no defined normal"
                )
            mesh.normals = np.ascontiguousarray(normals / lengths[:, None], dtype=np.float32)
        if self._cancelled():
            return self._result(outputs, "cancelled", "Mesh repair cancelled")

        report.update(
            flipped_faces=int(flipped.sum()),
            winding="consistent" if p["orient_winding"] else "preserved",
            normal_mode=normal_mode,
            has_normals=mesh.normals is not None,
        )
        outputs["mesh"] = mesh
        if "index_map" in self.exposed_outputs:
            outputs["index_map"] = {
                "source_face": rows.tolist(),
                "source_vertex": vertex_rows.tolist(),
                "flipped_source_face": rows[flipped].tolist(),
            }
        return self._result(outputs, "ok", f"Kept {len(rows):,} of {n:,} triangles")

    def _result(self, outputs, status, message):
        outputs["report"]["status"] = status
        passed = status == "ok"
        return Result(
            outputs,
            passed=passed,
            message=message,
            fail_reasons=[] if passed else [f"mesh_repair_{status}"],
            graphics={"Repaired mesh": render_wireframe(outputs["mesh"])}
            if passed and self.capture_graphics
            else {},
        )
