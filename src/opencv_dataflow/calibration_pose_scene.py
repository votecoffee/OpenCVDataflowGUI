"""Review fitted calibration poses as a colored 3D scene."""

import math

import cv2
import numpy as np

from .calibration import camera_parameters
from .core import Port, Result
from .geometry3d_common import Tool3D, image_size, matrix, pose_matrix
from .parameter_validation import NumericRange, ValidationError
from .pointclouds import PointCloud
from .processing import finite

_BOARD_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))
_CAMERA_EDGES = _BOARD_EDGES + ((4, 0), (4, 1), (4, 2), (4, 3))
_EDGE_SAMPLES = 48
_REFERENCE_COLOR = (210, 219, 229)
_MAX_VIEWS = 64


def _fit_views(profile, report):
    if not isinstance(profile, dict) or profile.get("model") != "opencv_pinhole_v1":
        raise ValidationError("Connect a fitted or imported pinhole profile")
    if (
        not isinstance(report, dict)
        or report.get("model") != "pinhole_fit_report_v1"
        or report.get("pose_direction") != "board_to_camera"
    ):
        raise ValidationError("Connect the board-to-camera Fit report from the same calibration")
    views = report.get("views")
    if (
        not isinstance(views, list)
        or not 1 <= len(views) <= _MAX_VIEWS
        or len(views) != profile.get("views")
    ):
        raise ValidationError(f"Fit report and profile must describe the same 1–{_MAX_VIEWS} views")
    if profile.get("units") not in ("m", "mm", "unitless"):
        raise ValidationError("Use a calibration in mm, m, or unitless board coordinates")
    if profile.get("source_file_sha256") != report.get("source_file_sha256"):
        raise ValidationError("Fit report and profile must come from the same calibration file")
    if profile["units"] != report.get("translation_units") or not math.isclose(
        finite(profile.get("rms_pixels"), "Profile RMS", 0),
        finite(report.get("rms_pixels"), "Fit report RMS", 0),
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        raise ValidationError("Fit report and profile must come from the same calibration")
    return views


def _camera_vertices(k, size, depth):
    width, height = size
    pixels = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    xy = (pixels - k[:2, 2]) / np.diag(k)[:2]
    return np.vstack((np.column_stack((depth * xy, np.full(4, depth))), np.zeros((1, 3))))


def _sample_edges(vertices, edges):
    lines = vertices[np.asarray(edges)]
    return np.linspace(lines[:, 0], lines[:, 1], _EDGE_SAMPLES, axis=1).reshape(-1, 3)


class CalibrationPoseScene(Tool3D):
    type_id, title, subtype = (
        "3d.calibration_pose_scene",
        "View fitted camera and board poses",
        "Calibration",
    )
    description = "Show a calibrated camera and board poses as colored 3D outlines."
    inputs = (Port("calibration", "data"), Port("fit_report", "data"))
    outputs = (Port("cloud", "cloud"), Port("report", "data"))
    defaults = {
        "reference": "board",
        "board_width": 200.0,
        "board_height": 125.0,
        "frustum_depth": 65.0,
        "view_number": 0,
    }
    parameter_choices = {"reference": ("board", "camera")}
    parameter_ranges = {
        "board_width": NumericRange(1e-6, 1e6),
        "board_height": NumericRange(1e-6, 1e6),
        "frustum_depth": NumericRange(1e-6, 1e6),
        "view_number": NumericRange(0, _MAX_VIEWS, whole=True),
    }
    parameter_help = {
        "reference": "Fix the board and place cameras, or fix the camera and place boards.",
        "board_width": "Displayed board extent along positive X, in the calibration's units.",
        "board_height": "Displayed board extent along positive Y, in the calibration's units.",
        "frustum_depth": "Display distance from camera center to the ideal image plane.",
        "view_number": "One-based fitted view. Zero displays all views.",
    }
    input_help = {
        "calibration": "Pinhole Calibration output from Calibrate lens or Load OpenCV pinhole calibration.",
        "fit_report": "Board-to-camera Fit report from the same calibration source.",
    }
    output_help = {
        "cloud": "Colored outlines sampled as points, in the selected reference frame.",
        "report": "Displayed view numbers, filenames, RMS, colors, and scene transforms.",
    }
    preview_safe = parallel_safe = process_inputs_readonly = True

    def process(self, inputs):
        p = self.parameters
        profile, report = inputs["calibration"], inputs["fit_report"]
        views = _fit_views(profile, report)
        k, _ = camera_parameters(profile)
        if (
            np.any(np.diag(k)[:2] <= 0)
            or k[0, 1] != 0
            or k[1, 0] != 0
            or not np.allclose(k[2], [0, 0, 1])
        ):
            raise ValidationError(
                "The pinhole matrix must have positive focal lengths and zero skew"
            )
        size = image_size(profile.get("image_size"))
        requested = int(p["view_number"])
        if requested > len(views):
            raise ValidationError(
                f"Choose a view from 1 to {len(views)}, or 0 for all", "view_number"
            )
        width, height = float(p["board_width"]), float(p["board_height"])
        corners = np.array([[0, 0, 0], [width, 0, 0], [width, height, 0], [0, height, 0]])
        board = _sample_edges(corners, _BOARD_EDGES)
        camera = _sample_edges(_camera_vertices(k, size, float(p["frustum_depth"])), _CAMERA_EDGES)
        board_fixed = p["reference"] == "board"
        reference = "calibration_board" if board_fixed else "calibration_camera"
        fixed, moving = (board, camera) if board_fixed else (camera, board)
        positions = [fixed]
        colors = [np.tile(_REFERENCE_COLOR, (len(fixed), 1))]
        indices = range(len(views)) if requested == 0 else (requested - 1,)
        palette = cv2.applyColorMap(
            np.linspace(20, 235, len(views) + 2, dtype=np.uint8)[1:-1, None], cv2.COLORMAP_TURBO
        )[:, 0, ::-1]
        displayed = []
        for index in indices:
            view = views[index]
            if not isinstance(view, dict) or view.get("view_index") != index:
                raise ValidationError("Fit report views must preserve their original row order")
            rotation, _ = cv2.Rodrigues(
                matrix(view.get("rotation_vector_radians"), (3,), "View rotation")
            )
            translation = matrix(view.get("translation_vector"), (3,), "View translation")
            if board_fixed:
                rotation = rotation.T
                translation = -rotation @ translation
            placement = pose_matrix(rotation, translation)
            rgb = palette[index]
            positions.append(moving @ rotation.T + translation)
            colors.append(np.tile(rgb, (len(moving), 1)))
            displayed.append(
                {
                    "view_number": index + 1,
                    "image_name": view.get("image_name"),
                    "rms_pixels": finite(view.get("rms_pixels"), "View RMS", 0),
                    "color_rgb": rgb.tolist(),
                    "pose": placement.tolist(),
                }
            )
        cloud = PointCloud(
            np.concatenate(positions),
            profile["units"],
            reference,
            colors=np.concatenate(colors),
        )
        return Result(
            {
                "cloud": cloud,
                "report": {
                    "model": "calibration_pose_scene_v1",
                    "reference_frame": reference,
                    "moving_geometry": "camera" if board_fixed else "board",
                    "units": cloud.units,
                    "views": displayed,
                },
            },
            message=f"{len(displayed)} fitted views · fixed {p['reference']}",
        )
