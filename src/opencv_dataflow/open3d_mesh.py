"""Edge-connected Open3D mesh analysis with lossless host attribute selection."""

import numpy as np

from .core import Port, Result
from .geometry3d_common import Tool3D
from .meshes import MAX_FACES, MAX_VERTICES, indexed_mesh_edges, render_wireframe
from .open3d_blocks import _open3d
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE

_MAX_EDGE_VISITS = 6_000_000
_PREVIEW_ROWS = 16


def _native_mesh(o3d, mesh):
    return o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices),
        o3d.utility.Vector3iVector(mesh.faces),
    )


def _measure_components(o3d, mesh):
    labels, counts, areas = _native_mesh(o3d, mesh).cluster_connected_triangles()
    labels = np.asarray(labels)
    counts, areas = np.asarray(counts), np.asarray(areas)
    if (
        labels.shape != (len(mesh.faces),)
        or not len(counts)
        or areas.shape != counts.shape
        or (labels < 0).any()
        or (labels >= len(counts)).any()
        or (counts < 1).any()
        or not np.array_equal(np.bincount(labels, minlength=len(counts)), counts)
        or not np.isfinite(areas).all()
        or (areas < 0).any()
    ):
        raise RuntimeError("Open3D returned an invalid mesh component partition")

    # Publish IDs in first-input-face order, independent of the backend's numbering.
    first = np.full(len(counts), len(labels), dtype=np.intp)
    np.minimum.at(first, labels, np.arange(len(labels)))
    order = np.argsort(first, kind="stable")
    ids = np.empty_like(order)
    ids[order] = np.arange(len(order))
    return ids[labels], counts[order], areas[order], first[order]


def _kept_components(p, counts, areas):
    selection = p["selection"]
    ids = np.arange(len(counts))
    if selection == "thresholds":
        return (counts >= p["minimum_faces"]) & (areas >= p["minimum_area"])
    if selection == "largest_area":
        return ids == areas.argmax()
    if selection == "largest_face_count":
        return ids == counts.argmax()
    if selection == "component_id":
        if p["component_id"] >= len(ids):
            raise ValidationError(f"Choose a component ID from 0 to {len(ids) - 1}", "component_id")
        return ids == p["component_id"]
    return np.ones(len(ids), dtype=bool)


class Open3DMeshComponents(Tool3D):
    type_id, title = "open3d.mesh_components", "Open3D mesh components"
    subtype = "Mesh geometry"
    description = "Measure edge-connected surfaces and remove disconnected fragments."
    payload_reference = "mesh"
    preview_safe = process_inputs_readonly = True
    inputs = (Port("mesh", "mesh"),)
    outputs = (
        Port("mesh", "mesh", required=False),
        Port("area", "number"),
        Port("component_count", "number"),
        Port("report", "data"),
        Port("components", "data", required=False),
        Port("index_map", "data", required=False),
    )
    defaults = {
        "selection": "inspect",
        "minimum_faces": 2,
        "minimum_area": 0.0,
        "component_id": 0,
        "max_vertices": 250_000,
        "max_faces": 250_000,
    }
    parameter_choices = {
        "selection": ("inspect", "thresholds", "largest_area", "largest_face_count", "component_id")
    }
    parameter_ranges = {
        "minimum_faces": NumericRange(1, MAX_FACES, whole=True),
        "minimum_area": NumericRange(0),
        "component_id": NumericRange(0, MAX_FACES - 1, whole=True),
        "max_vertices": NumericRange(3, MAX_VERTICES, whole=True),
        "max_faces": NumericRange(1, MAX_FACES, whole=True),
    }
    parameter_help = {
        "selection": "Inspect the input, keep components by thresholds, or choose one component.",
        "minimum_faces": "Inclusive triangle count for Thresholds mode.",
        "minimum_area": "Inclusive area in squared mesh units for Thresholds mode.",
        "component_id": "Zero-based component ID ordered by its first input face.",
        "max_vertices": "Reject input above this vertex budget before calling Open3D.",
        "max_faces": "Reject input above this triangle budget before calling Open3D.",
    }
    output_help = {
        "mesh": "Selected faces with their original vertex positions and attributes.",
        "area": "Total retained surface area in squared mesh units.",
        "component_count": "Number of edge-connected components in the input mesh.",
        "report": "Totals and an initial sample of component measurements.",
        "components": "Full component table, ordered by component ID.",
        "index_map": "Component per input face and original indices for output faces and vertices.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_outputs = [
            name for name in self.exposed_outputs if name not in ("components", "index_map")
        ]

    def process(self, inputs):
        source, p = inputs["mesh"], self.parameters
        face_count, vertex_count = len(source.faces), len(source.vertices)
        if vertex_count > p["max_vertices"] or face_count > p["max_faces"]:
            raise ValidationError(
                "Mesh exceeds the Open3D input budget", "max_vertices", "max_faces"
            )
        source.validate()
        report = {
            "model": "open3d_mesh_components_v1",
            "backend": "Open3D",
            "frame": source.frame,
            "units": source.units,
            "input_faces": face_count,
            "input_vertices": vertex_count,
            "selection": p["selection"],
        }
        outputs = dict(
            mesh=NO_VALUE,
            area=NO_VALUE,
            component_count=NO_VALUE,
            report=report,
            components=NO_VALUE,
            index_map=NO_VALUE,
        )
        if self._cancelled():
            return self._cancelled_result(outputs)
        _, incidence = indexed_mesh_edges(source.faces, vertex_count)
        # The backend visits every neighbor of every incident face at each edge.
        # A face limit alone does not bound this work on a heavily nonmanifold edge.
        incidence = incidence.astype(np.int64, copy=False)
        visits = int(incidence @ incidence)
        if visits > _MAX_EDGE_VISITS:
            raise ValidationError(
                f"Mesh adjacency requires {visits:,} visits, above the {_MAX_EDGE_VISITS:,} limit",
                "mesh",
            )
        if self._cancelled():
            return self._cancelled_result(outputs)
        o3d = _open3d()
        labels, counts, areas, first = _measure_components(o3d, source)
        if self._cancelled():
            return self._cancelled_result(outputs)
        keep = _kept_components(p, counts, areas)
        kept_faces = keep[labels]
        face_rows = np.flatnonzero(kept_faces)
        vertex_rows = np.empty(0, dtype=np.intp)
        if kept_faces.all():
            outputs["mesh"] = source
            if "index_map" in self.exposed_outputs:
                vertex_rows = np.arange(vertex_count)
        elif len(face_rows):
            outputs["mesh"], vertex_rows = source.subset_faces(face_rows)

        retained_area = float(areas[keep].sum())
        report.update(
            status="ok" if len(face_rows) else "empty_selection",
            version=o3d.__version__,
            edge_adjacency_visits=visits,
            nonmanifold_edges=int(np.count_nonzero(incidence > 2)),
            component_count=len(counts),
            retained_components=int(keep.sum()),
            input_area=float(areas.sum()),
            output_area=retained_area,
            output_faces=len(face_rows),
            output_vertices=vertex_count if kept_faces.all() else len(vertex_rows),
            component_sample=[
                {
                    "id": index,
                    "first_input_face": int(first[index]),
                    "faces": int(counts[index]),
                    "area": float(areas[index]),
                    "retained": bool(keep[index]),
                }
                for index in range(min(len(counts), _PREVIEW_ROWS))
            ],
        )
        outputs.update(area=retained_area, component_count=len(counts))
        if "components" in self.exposed_outputs:
            outputs["components"] = {
                "model": "mesh_component_table_v1",
                "units": source.units,
                "first_input_face": first.tolist(),
                "face_count": counts.tolist(),
                "area": areas.tolist(),
                "retained": keep.tolist(),
            }
        if "index_map" in self.exposed_outputs:
            outputs["index_map"] = {
                "input_face_component": labels.tolist(),
                "source_face": face_rows.tolist(),
                "source_vertex": vertex_rows.tolist(),
            }
        graphics = {}
        if self.capture_graphics:
            removed = np.flatnonzero(~kept_faces)
            sample = removed[np.linspace(0, len(removed) - 1, min(len(removed), 1000), dtype=int)]
            corners = source.faces[sample]
            edges = np.stack((corners, corners[:, (1, 2, 0)]), axis=-1).reshape(-1, 2)
            graphics["Mesh components"] = render_wireframe(
                source, highlight_edges=((edges, (45, 95, 245)),)
            )
        passed = bool(len(face_rows))
        return Result(
            outputs,
            passed=passed,
            fail_reasons=[] if passed else ["mesh_components_empty_selection"],
            message=f"Kept {len(face_rows):,} of {face_count:,} triangles",
            graphics=graphics,
        )

    @staticmethod
    def _cancelled_result(outputs):
        outputs["report"]["status"] = "cancelled"
        return Result(outputs, passed=False, fail_reasons=["mesh_components_cancelled"])
