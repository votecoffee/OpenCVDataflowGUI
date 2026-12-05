"""CPU Open3D local registration with the host's independent ICP diagnostics."""

from time import perf_counter_ns

import numpy as np

from .core import Port, Result
from .geometry3d_common import Tool3D, cloud_graphics, pose_record, rigid, transformed_cloud
from .icp_diagnostics import evaluate_icp, icp_quality_reasons
from .open3d_blocks import _native_cloud, _open3d
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .pointclouds import PointCloud


class Open3DICP(Tool3D):
    type_id, title, subtype = "open3d.icp", "Open3D ICP registration", "Point-cloud registration"
    description = (
        "Refine a rigid pose and check overlap, unique matches and local pose constraints."
    )
    payload_reference = "source"
    process_inputs_readonly = True
    inputs = (
        Port("source", "cloud"),
        Port("target", "cloud"),
        Port(
            "initial_pose", "data", required=False, required_when_connected=True, visual_type="pose"
        ),
    )
    outputs = (
        Port("pose", "data", visual_type="pose"),
        Port("cloud", "cloud"),
        Port("fitness", "number"),
        Port("rmse", "number"),
        Port("report", "data"),
        Port("inliers", "data", required=False),
    )
    defaults = {
        "method": "point_to_plane",
        "loss": "l2",
        "loss_scale": 0.005,
        "iterations": 50,
        "relative_fitness": 1e-6,
        "relative_rmse": 1e-6,
        "correspondence_radius": 0.01,
        "minimum_source_overlap": 0.25,
        "minimum_target_overlap": 0.25,
        "minimum_inliers": 6,
        "maximum_inlier_rmse": 0.0,
        "minimum_constraint_ratio": 0.001,
        "max_points_per_cloud": 250_000,
    }
    parameter_choices = {
        "method": ("point_to_point", "point_to_plane"),
        "loss": ("l2", "huber", "tukey"),
    }
    parameter_ranges = {
        "loss_scale": NumericRange(1e-12, 1e20),
        "iterations": NumericRange(1, 1000, whole=True),
        "relative_fitness": NumericRange(0, 1),
        "relative_rmse": NumericRange(0, 1e20),
        "correspondence_radius": NumericRange(1e-12, 1e20),
        "minimum_source_overlap": NumericRange(0, 1),
        "minimum_target_overlap": NumericRange(0, 1),
        "minimum_inliers": NumericRange(6, 1_000_000, whole=True),
        "maximum_inlier_rmse": NumericRange(0, 1e20),
        "minimum_constraint_ratio": NumericRange(1e-6, 1),
        "max_points_per_cloud": NumericRange(6, 1_000_000, whole=True),
    }
    parameter_help = {
        "method": "Point to point uses XYZ. Point to plane also needs target normals.",
        "loss": "Huber and Tukey robust losses are available for point-to-plane refinement.",
        "loss_scale": "Huber transition or Tukey cutoff in cloud units.",
        "iterations": "Maximum native ICP iterations.",
        "relative_fitness": "Open3D stopping threshold for the change in native fitness.",
        "relative_rmse": "Open3D stopping threshold for the change in native inlier RMSE.",
        "correspondence_radius": "Maximum search distance in cloud units.",
        "minimum_source_overlap": "Minimum fraction of source rows within radius of a target.",
        "minimum_target_overlap": "Minimum fraction of target rows within radius of a source.",
        "minimum_inliers": "Minimum number of unique reciprocal nearest pairs.",
        "maximum_inlier_rmse": "Limit for independent inlier RMSE. Zero disables this gate.",
        "minimum_constraint_ratio": "Minimum smallest-to-largest singular value ratio.",
        "max_points_per_cloud": "Maximum input points in each of the two clouds.",
    }
    input_help = {
        "source": "Moving point cloud.",
        "target": "Fixed cloud in the same length units. Point to plane requires normals.",
        "initial_pose": "Optional rigid source-to-target pose. Omit for an identity seed.",
    }
    output_help = {
        "pose": "Accepted pose from the source frame to the target frame.",
        "cloud": "The source cloud aligned in the target frame, with its original row attributes.",
        "fitness": "Native fraction of source rows with a correspondence.",
        "rmse": "Native Euclidean inlier RMSE in cloud units, when inliers exist.",
        "report": "Native registration metrics and independent alignment checks.",
        "inliers": "Independent reciprocal source/target row pairs and error distances.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_outputs = [name for name in self.exposed_outputs if name != "inliers"]

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["method"] == "point_to_point" and p["loss"] != "l2":
            raise ValidationError("Use L2 for point-to-point ICP", "loss")
        if p["maximum_inlier_rmse"] > p["correspondence_radius"]:
            raise ValidationError(
                "Maximum inlier RMSE must be at most the correspondence radius",
                "maximum_inlier_rmse",
                "correspondence_radius",
            )
        if p["minimum_inliers"] > p["max_points_per_cloud"]:
            raise ValidationError(
                "Minimum inliers must fit within the point budget",
                "minimum_inliers",
                "max_points_per_cloud",
            )

    def process(self, inputs):
        source, target = inputs["source"], inputs["target"]
        p = self.parameters
        point_to_plane = p["method"] == "point_to_plane"
        if source.units != target.units:
            raise ValidationError("ICP cloud length units must match", "source", "target")
        if not all(
            6 <= len(cloud.points) <= p["max_points_per_cloud"] for cloud in (source, target)
        ):
            raise ValidationError("Both clouds need at least six points within the point budget")
        if point_to_plane and target.normals is None:
            raise ValidationError("Point-to-plane ICP requires target normals", "target")
        initial = _initial_pose(inputs.get("initial_pose"), source, target)
        radius = float(p["correspondence_radius"])
        report = {
            "backend": "Open3D",
            "method": p["method"],
            "loss": p["loss"],
            "units": source.units,
            "source_frame": source.frame,
            "target_frame": target.frame,
            "source_points": len(source.points),
            "target_points": len(target.points),
            "correspondence_radius": radius,
            "iteration_limit": p["iterations"],
            "quality": None,
        }
        outputs = dict(
            pose=NO_VALUE,
            cloud=NO_VALUE,
            fitness=NO_VALUE,
            rmse=NO_VALUE,
            report=report,
            inliers=NO_VALUE,
        )
        if self._cancelled():
            return _cancelled(outputs)
        o3d = _open3d()
        native, elapsed = _run_icp(o3d, source, target, initial, p, point_to_plane, radius)
        if self._cancelled():
            return _cancelled(outputs)
        matrix, fitness, rmse, matches = native
        report.update(
            version=o3d.__version__,
            native_wall_ms=elapsed,
            native_correspondence_count=matches,
            native_fitness=fitness,
            native_rmse=rmse,
        )
        outputs["fitness"] = fitness if fitness is not None else NO_VALUE
        outputs["rmse"] = rmse if rmse is not None else NO_VALUE
        if not matches or rmse is None or fitness is None:
            message = (
                "Open3D found no correspondences within the search radius"
                if not matches
                else "Open3D returned invalid registration metrics"
            )
            return Result(
                outputs, passed=False, message=message, fail_reasons=["icp_native_correspondences"]
            )
        try:
            matrix = rigid(matrix)
        except ValueError:
            return Result(outputs, passed=False, fail_reasons=["icp_pose_invalid"])
        points = source.points @ matrix[:3, :3].T + matrix[:3, 3]
        quality = evaluate_icp(
            points, target, radius, self._cancelled, point_to_plane=point_to_plane
        )
        if quality is None or self._cancelled():
            return _cancelled(outputs)
        metrics, rows, peers, distance, plane, forward = quality
        report["quality"] = metrics
        reasons = icp_quality_reasons(metrics, p, source.units)
        if "inliers" in self.exposed_outputs:
            outputs["inliers"] = {
                "model": "icp_inliers_v1",
                "units": source.units,
                "source_index": rows.tolist(),
                "target_index": peers.tolist(),
                "distance": distance.tolist(),
                "point_to_plane": None if plane is None else plane.tolist(),
            }
        if not reasons:
            outputs["pose"] = pose_record(matrix, source.frame, target.frame, source.units)
            outputs["cloud"] = transformed_cloud(source, matrix, target.frame)
        graphics = {}
        if self.capture_graphics:
            colors = np.full((len(points), 3), 128, np.uint8)
            colors[forward.index >= 0] = (65, 150, 235)
            colors[forward.ambiguous] = (245, 184, 60)
            colors[rows] = (45, 205, 100)
            graphics = cloud_graphics(
                self, PointCloud(points, source.units, target.frame, colors=colors)
            )
        message = reasons[0]["message"] if reasons else f"Open3D ICP RMSE {rmse:.6g} {source.units}"
        return Result(
            outputs, passed=not reasons, fail_reasons=reasons, message=message, graphics=graphics
        )


def _initial_pose(pose, source, target):
    if pose is None:
        return np.eye(4)
    if (
        not isinstance(pose, dict)
        or pose.get("source_frame") != source.frame
        or pose.get("target_frame") != target.frame
        or pose.get("units") != source.units
    ):
        raise ValidationError(
            "Initial ICP pose frames and units must match the clouds", "initial_pose"
        )
    try:
        return rigid(pose).copy()
    except ValueError as exc:
        raise ValidationError(str(exc), "initial_pose") from exc


def _run_icp(o3d, source, target, seed, parameters, point_to_plane, radius):
    registration = o3d.pipelines.registration
    if point_to_plane:
        losses = {"huber": registration.HuberLoss, "tukey": registration.TukeyLoss}
        loss = parameters["loss"]
        kernel = (
            registration.L2Loss() if loss == "l2" else losses[loss](float(parameters["loss_scale"]))
        )
        estimator = registration.TransformationEstimationPointToPlane(kernel)
    else:
        estimator = registration.TransformationEstimationPointToPoint(with_scaling=False)
    criteria = registration.ICPConvergenceCriteria(
        float(parameters["relative_fitness"]),
        float(parameters["relative_rmse"]),
        int(parameters["iterations"]),
    )
    # Center each cloud for numerical conditioning, and move the seed and
    # final pose between those local origins and the original coordinate frames.
    source_center = np.mean(source.points, axis=0, dtype=np.float64)
    target_center = np.mean(target.points, axis=0, dtype=np.float64)
    origin_seed = seed.copy()
    origin_seed[:3, 3] += seed[:3, :3] @ source_center - target_center
    moving = _native_cloud(o3d, source.points - source_center)
    fixed = _native_cloud(
        o3d, target.points - target_center, normals=target.normals if point_to_plane else None
    )
    start = perf_counter_ns()
    result = registration.registration_icp(moving, fixed, radius, origin_seed, estimator, criteria)
    elapsed = (perf_counter_ns() - start) / 1e6
    matrix = np.array(result.transformation, dtype=np.float64, copy=True)
    matrix[:3, 3] += target_center - matrix[:3, :3] @ source_center
    count, fitness, rmse = len(result.correspondence_set), result.fitness, result.inlier_rmse
    return (
        matrix,
        float(fitness) if np.isfinite(fitness) else None,
        float(rmse) if count and np.isfinite(rmse) else None,
        count,
    ), elapsed


def _cancelled(outputs):
    return Result(outputs, passed=False, message="ICP cancelled", fail_reasons=["icp_cancelled"])
