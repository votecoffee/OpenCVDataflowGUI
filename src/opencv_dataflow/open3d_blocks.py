"""Optional CPU Open3D operations on the application's point-cloud type."""

import copy
from itertools import chain

import numpy as np

from .core import Port, Result
from .geometry3d_common import Tool3D, cloud_graphics
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .point_attributes import mean_point_attributes
from .pointclouds import PointCloud


def _open3d():
    try:
        import open3d
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            'Install the Open3D extra with python -m pip install ".[open3d]"'
        ) from exc
    return open3d


def _native_cloud(o3d, points, colors=None, normals=None):
    native = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    if colors is not None:
        native.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255)
    if normals is not None:
        native.normals = o3d.utility.Vector3dVector(normals)
    return native


def _xyz(value):
    xyz = np.asarray(value, dtype=np.float64)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValidationError("Use three finite XYZ values", "orientation_reference")
    return xyz


class _Open3DCloudTool(Tool3D):
    """Retain typed results, packet provenance and the host's cloud preview."""

    subtype = "Point clouds"
    payload_reference = "cloud"
    preview_safe = process_inputs_readonly = True
    inputs = (Port("cloud", "cloud"),)
    outputs = (Port("cloud", "cloud"), Port("count", "number"), Port("report", "data"))
    point_limit = NumericRange(1, 1_000_000, whole=True)

    def _check_budget(self, cloud):
        if len(cloud.points) > self.parameters["maximum_points"]:
            raise ValidationError("Input exceeds the Open3D point limit", "maximum_points")

    def _result(self, cloud, report, *, failure=None, **extra):
        return Result(
            {"cloud": cloud, "count": len(cloud.points), "report": report, **extra},
            passed=failure is None,
            fail_reasons=[failure] if failure else [],
            payloads={"cloud": self.input_payloads["cloud"]},
            graphics=cloud_graphics(self, cloud),
        )


class Open3DVoxelCloud(_Open3DCloudTool):
    type_id, title = "open3d.voxel_cloud", "Open3D voxel downsample"
    description = "Replace occupied voxels with their centroids and averaged color."
    outputs = (*_Open3DCloudTool.outputs, Port("voxel_counts", "data", required=False))
    defaults = {
        "voxel_size": 0.01,
        "grid_alignment": "cloud_bounds",
        "normal_policy": "discard",
        "maximum_points": 250_000,
    }
    parameter_choices = {
        "grid_alignment": ("cloud_bounds", "frame_origin"),
        "normal_policy": ("discard", "average"),
    }
    parameter_ranges = {
        "voxel_size": NumericRange(1e-12),
        "maximum_points": _Open3DCloudTool.point_limit,
    }
    parameter_help = {
        "voxel_size": "Side length in the cloud's units.",
        "grid_alignment": (
            "Cloud bounds uses Open3D's minimum minus half a voxel. "
            "Frame origin puts voxel boundaries at integer multiples of the voxel size."
        ),
        "normal_policy": (
            "Average and normalize consistently oriented input normals, or discard them."
        ),
        "maximum_points": "Maximum input rows, including those combined in the same voxel.",
    }
    output_help = {
        "voxel_counts": "Number of input points contributing to each centroid, in output order."
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_outputs = [name for name in self.exposed_outputs if name != "voxel_counts"]

    def process(self, inputs):
        cloud, p = inputs["cloud"], self.parameters
        self._check_budget(cloud)
        size = float(p["voxel_size"])
        n = len(cloud.points)
        report = {
            "backend": "Open3D",
            "operation": "voxel_down_sample_and_trace",
            "input_points": n,
            "voxel_size": size,
            "grid_alignment": p["grid_alignment"],
        }
        counts = NO_VALUE
        if not n:
            return self._result(
                cloud.subset(slice(None)), report, failure="no_points", voxel_counts=counts
            )

        o3d = _open3d()
        # Shift computations near the input minimum without changing grid alignment.
        points = cloud.points.astype(np.float64)
        low = points.min(axis=0)
        points -= low
        span = points.max(axis=0)
        if np.any(span / size > np.iinfo(np.int32).max - 4):
            raise ValidationError("Voxel grid exceeds Open3D's index range", "voxel_size")
        if p["grid_alignment"] == "frame_origin":
            if np.any(abs(low) / size > 2**48):
                raise ValidationError("Voxel boundaries exceed numeric precision", "voxel_size")
            origin = -np.remainder(low, size)
        else:
            origin = np.full(3, -size * 0.5)
        normals = cloud.normals if p["normal_policy"] == "average" else None
        native = _native_cloud(o3d, points, cloud.colors, normals)
        sampled, _, traces = native.voxel_down_sample_and_trace(size, origin, span)
        sizes = np.fromiter(map(len, traces), dtype=np.intp, count=len(traces))
        order = np.argsort([rows[0] for rows in traces], kind="stable")
        attributes = {}
        if cloud.attributes:
            rows = np.fromiter(chain.from_iterable(traces), dtype=np.intp, count=n)
            ordered_id = np.empty(len(order), dtype=np.intp)
            ordered_id[order] = np.arange(len(order))
            groups = np.empty(n, dtype=np.intp)
            groups[rows] = np.repeat(ordered_id, sizes)
            attributes = mean_point_attributes(cloud.attributes, groups, len(order))
        colors = None
        if cloud.colors is not None:
            colors = np.rint(np.asarray(sampled.colors)[order] * 255).clip(0, 255).astype(np.uint8)
        if normals is not None:
            normals = np.asarray(sampled.normals)[order]
            lengths = np.linalg.norm(normals, axis=1)
            if (lengths <= 1e-8).any():
                raise ValidationError(
                    "Some voxel normals cancel. Orient input normals or choose Discard.",
                    "normal_policy",
                )
            normals = normals / lengths[:, None]
        result = PointCloud(
            np.asarray(sampled.points)[order] + low,
            cloud.units,
            cloud.frame,
            colors=colors,
            normals=normals,
            metadata=copy.deepcopy(cloud.metadata),
            attributes=attributes,
        )
        if "voxel_counts" in self.exposed_outputs:
            counts = sizes[order].tolist()
        report.update(
            version=o3d.__version__, output_points=len(order), grid_minimum=(origin + low).tolist()
        )
        return self._result(result, report, voxel_counts=counts)


class Open3DNormals(_Open3DCloudTool):
    type_id, title = "open3d.cloud_normals", "Open3D estimate cloud normals"
    description = (
        "Estimate unit normals with a bounded neighborhood and orient them for inspection."
    )
    defaults = {
        "search": "knn",
        "neighbors": 20,
        "radius": 0.05,
        "orientation": "direction",
        "orientation_reference": [0.0, 0.0, 1.0],
        "fast_normal_computation": False,
        "maximum_points": 250_000,
    }
    parameter_choices = {
        "search": ("knn", "hybrid"),
        "orientation": ("none", "direction", "viewpoint"),
    }
    parameter_ranges = {
        "neighbors": NumericRange(3, 512, whole=True),
        "radius": NumericRange(1e-12, 1e30),
        "maximum_points": _Open3DCloudTool.point_limit,
    }
    parameter_help = {
        "search": "K nearest points, or up to K points within Radius.",
        "radius": "Hybrid search radius in cloud units.",
        "orientation_reference": "Direction vector or camera XYZ in the cloud frame.",
        "fast_normal_computation": "Use Open3D's faster approximate eigenvector method.",
        "maximum_points": "Maximum input rows before allocating the search and covariance buffers.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["orientation"] != "none":
            xyz = _xyz(p["orientation_reference"])
            if p["orientation"] == "direction" and not np.any(xyz):
                raise ValidationError(
                    "Orientation direction must be nonzero", "orientation_reference"
                )
        if type(p["fast_normal_computation"]) is not bool:
            raise ValidationError("Use a checkbox value", "fast_normal_computation")

    def process(self, inputs):
        cloud, p = inputs["cloud"], self.parameters
        self._check_budget(cloud)
        n = len(cloud.points)
        report = {
            "backend": "Open3D",
            "input_points": n,
            "output_points": 0,
            "unsupported_points": n,
        }
        if n < 3:
            return self._result(
                cloud.subset(slice(0, 0)), report, failure="insufficient_normal_support"
            )

        o3d = _open3d()
        geometry = o3d.geometry
        k = min(int(p["neighbors"]), n)
        search = (
            geometry.KDTreeSearchParamHybrid(float(p["radius"]), k)
            if p["search"] == "hybrid"
            else geometry.KDTreeSearchParamKNN(k)
        )
        origin = cloud.points[0].astype(np.float64)
        native = _native_cloud(o3d, cloud.points.astype(np.float64) - origin)
        native.estimate_covariances(search)
        eigenvalues = np.linalg.eigvalsh(np.asarray(native.covariances))
        # An identity covariance (too few neighbors), an isotropic patch, or a
        # line does not have a unique smallest-eigenvalue direction.
        keep = eigenvalues[:, 1] - eigenvalues[:, 0] > 1e-8 * eigenvalues[:, 2]
        native.estimate_normals(search, fast_normal_computation=p["fast_normal_computation"])
        if p["orientation"] == "direction":
            direction = _xyz(p["orientation_reference"])
            native.orient_normals_to_align_with_direction(direction / np.max(np.abs(direction)))
        elif p["orientation"] == "viewpoint":
            native.orient_normals_towards_camera_location(_xyz(p["orientation_reference"]) - origin)

        normals = np.asarray(native.normals)
        lengths = np.linalg.norm(normals, axis=1)
        keep &= np.isfinite(lengths) & (lengths > 0)
        result = cloud.subset(keep)
        result.normals = np.ascontiguousarray(normals[keep] / lengths[keep, None], dtype=np.float32)
        report.update(
            version=o3d.__version__,
            search=p["search"],
            neighbors=k,
            orientation=p["orientation"],
            output_points=len(result.points),
            unsupported_points=n - len(result.points),
        )
        return self._result(
            result, report, failure=None if len(result.points) else "insufficient_normal_support"
        )


OPEN3D_BLOCKS = (Open3DVoxelCloud, Open3DNormals)
