"""Project calibrated pinhole rays between rotations at a shared optical center."""

import numpy as np

from .core import Port, Result
from .geometry3d_common import Tool3D, require_pinhole, rigid
from .parameter_validation import ValidationError
from .registration import matrix_value


def undistorted_intrinsics(model, field):
    try:
        intrinsics, distortion, size = require_pinhole(model)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValidationError(str(exc), field) from exc
    if np.any(distortion != 0):
        raise ValidationError("Use an undistorted image with its rectified camera model", field)
    return intrinsics, size


class RotationHomography(Tool3D):
    type_id, title, subtype = "3d.rotation_homography", "Camera rotation homography", "Camera models"
    inputs = (
        Port("source_camera", "data"), Port("target_camera", "data"),
        Port("source_to_target", "data", visual_type="pose"),
    )
    outputs = (Port("transform", "data"),)
    input_help = {
        "source_camera": "Pinhole model for the undistorted moving view.",
        "target_camera": "Pinhole model for the undistorted reference view.",
        "source_to_target": "Rigid pose that rotates source camera rays into the target frame. "
                            "The two optical centers must coincide.",
    }
    output_help = {
        "transform": "Source-to-target pixel homography, for Warp perspective or Stitch image pair.",
    }
    preview_safe = parallel_safe = process_inputs_readonly = True

    def process(self, inputs):
        source, target = inputs["source_camera"], inputs["target_camera"]
        k_source, source_size = undistorted_intrinsics(source, "source_camera")
        k_target, target_size = undistorted_intrinsics(target, "target_camera")
        pose = inputs["source_to_target"]
        if (
            not isinstance(pose, dict) or pose.get("model") != "pose_3d_v1"
            or pose.get("source_frame") != source.get("frame", "camera")
            or pose.get("target_frame") != target.get("frame", "camera")
        ):
            raise ValidationError("Relative pose must map the source camera frame to the target camera frame",
                                  "source_to_target")
        try:
            transform = rigid(pose)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValidationError(str(exc), "source_to_target") from exc
        if not np.allclose(transform[:3, 3], 0, atol=1e-9, rtol=0):
            raise ValidationError("Camera rotation homography requires a shared optical center",
                                  "source_to_target")

        width, height = source_size
        # Test the full source footprint, including the outer pixel edges.
        edges = np.float64([
            [-0.5, -0.5, 1.0], [width - 0.5, -0.5, 1.0],
            [-0.5, height - 0.5, 1.0], [width - 0.5, height - 0.5, 1.0],
        ])
        try:
            rays = np.linalg.solve(k_source.T, transform[:3, :3].T).T
        except np.linalg.LinAlgError as exc:
            raise ValidationError("Source camera intrinsics are numerically singular", "source_camera") from exc
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            forward = edges @ rays[2]
            if not np.isfinite(forward).all() or np.any(forward <= 1e-9):
                raise ValidationError("The source view crosses or lies behind the target camera horizon",
                                      "source_to_target")
            homography = k_target @ rays
            homography /= homography[2, 2]
        try:
            homography = matrix_value(homography, (3, 3))
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ValidationError("Camera parameters do not yield a finite, invertible homography") from exc
        record = {
            "model": "image_homography_v1",
            "source_to_target": homography.tolist(),
            "source_image_size": list(source_size),
            "target_image_size": list(target_size),
            "source_frame": pose["source_frame"], "target_frame": pose["target_frame"],
            "method": "camera_rotation",
        }
        return Result({"transform": record}, payloads={"transform": {}},
                      message="Mapped pixel rays between the two calibrated rotations")
