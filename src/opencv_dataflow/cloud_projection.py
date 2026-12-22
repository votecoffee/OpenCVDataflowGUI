"""Rasterize calibrated point samples and classify their visibility on the target grid."""

import cv2
import numpy as np

from .calibration_revisions import REVISION, applied_payload
from .core import Port, Result
from .geometry3d_common import Tool3D, camera_for_image, require_pinhole, rigid
from .graphics_layers import GraphicDrawing
from .images import DepthArray, ImageArray, image_format
from .mask_boundary import outlines
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, frame, image_with_payload, require_same_frame
from .result_graphics import REJECTED
from .selection import selection_mask
from .stereo3d import metric_depth
from .tickets import ticket_key

METERS = {"m": 1.0, "mm": 0.001}
MAX_PIXELS = 8_388_608


def camera_coordinates(cloud, target_frame, pose):
    if cloud.units not in METERS:
        raise ValidationError("Point-cloud projection requires metric cloud units (m or mm)")
    xyz = cloud.points.astype(np.float64) * METERS[cloud.units]
    if pose is None:
        if cloud.frame != target_frame:
            raise ValidationError("Connect a transform from the point-cloud frame to the camera")
        return xyz
    if (
        not isinstance(pose, dict)
        or pose.get("source_frame") != cloud.frame
        or pose.get("target_frame") != target_frame
        or pose.get("units") not in METERS
    ):
        raise ValidationError("Transform must map the cloud frame to the camera in metric units")
    transform = rigid(pose)
    return xyz @ transform[:3, :3].T + transform[:3, 3] * METERS[pose["units"]]


def pixel_cells(uv, size):
    """Return in-grid rows and their nearest pixel cells using half-open borders."""
    inside = np.isfinite(uv).all(axis=1) & (uv >= -0.5).all(axis=1)
    inside &= (uv < [size[0] - 0.5, size[1] - 0.5]).all(axis=1)
    x, y = np.floor(uv[inside] + 0.5).astype(np.int32).T
    return inside, y * size[0] + x


def projected_bands(xyz, candidates, k, distortion):
    zero = np.zeros(3, np.float64)
    for start in range(0, len(candidates), 16384):
        band = slice(start, start + 16384)
        uv, _ = cv2.projectPoints(xyz[candidates[band]], zero, zero, k, distortion)
        yield band, uv.reshape(-1, 2)


def raster_indices(xyz, candidates, k, distortion, size):
    """Use nearest pixel centers with bounded native scratch."""
    cells = np.full(len(candidates), -1, np.int32)
    for band, uv in projected_bands(xyz, candidates, k, distortion):
        inside, indices = pixel_cells(uv, size)
        band_cells = cells[band]
        band_cells[inside] = indices
    return cells


def nearest_samples(points, cells, z):
    """Return one nearest source point per target cell, breaking ties by source order."""
    order = np.lexsort((points, z, cells))
    sorted_cells = cells[order]
    first = np.empty(len(order), bool)
    first[:1] = True
    first[1:] = sorted_cells[1:] != sorted_cells[:-1]
    return sorted_cells[first], points[order[first]]


def as_mask(size, cells):
    mask = np.zeros(size[::-1], np.uint8)
    mask.flat[cells] = 255
    return mask


def compare_owner_colors(reference, colors, cells, owners, verified, parameters):
    """Only the visible raster owner can supply the color checked at each pixel."""
    eligible_cells = cells[verified]
    tolerance = int(parameters["color_channel_tolerance"])
    minimum = float(parameters["minimum_color_match_fraction"])
    report = {
        "eligible_pixels": len(eligible_cells),
        "compared_pixels": 0,
        "matched_pixels": 0,
        "mismatched_pixels": 0,
        "match_fraction": None,
        "max_channel_error": None,
        "channel_tolerance": tolerance,
        "minimum_match_fraction": minimum,
    }
    if colors is None:
        return report, NO_VALUE, "cloud_color_missing"
    if not len(eligible_cells):
        return report, NO_VALUE, "cloud_color_no_verified_pixels"

    observed = colors[owners[verified]]
    expected = np.asarray(reference).reshape(-1, 3)[eligible_cells]
    if image_format(reference) == "bgr":
        expected = expected[:, ::-1]
    maximum_error = np.max(np.abs(observed.astype(np.int16) - expected), axis=1)
    mismatch = maximum_error > tolerance
    rejected = int(np.count_nonzero(mismatch))
    compared = len(eligible_cells)
    fraction = (compared - rejected) / compared
    report.update(
        compared_pixels=compared,
        matched_pixels=compared - rejected,
        mismatched_pixels=rejected,
        match_fraction=fraction,
        max_channel_error=int(maximum_error.max()),
    )
    size = reference.shape[1], reference.shape[0]
    reason = "cloud_color_out_of_tolerance" if fraction < minimum else None
    return report, as_mask(size, eligible_cells[mismatch]), reason


def compare_source_pixels(cloud, xyz, k, distortion, size, tolerance):
    """Compare every stored point in its declared original pixel grid."""
    report = {
        "source_size": list(cloud.source_size) if cloud.source_size is not None else None,
        "target_size": list(size),
        "tolerance_px": tolerance,
        "stored_points": len(xyz),
        "compared_points": 0,
        "mismatched_points": 0,
        "unprojectable_points": 0,
        "max_error_px": None,
        "match_fraction": None,
    }
    if not len(xyz) or cloud.pixels is None or tuple(cloud.source_size) != tuple(size):
        return report, NO_VALUE, [{
            "code": "cloud_source_pixels_unavailable",
            "message": "Source pixel verification needs recorded point cells on the target grid",
        }]

    candidates = np.flatnonzero(xyz[:, 2] > 0)
    rejected = np.ones(len(xyz), bool)
    compared, mismatched, max_error = 0, 0, None
    for band, uv in projected_bands(xyz, candidates, k, distortion):
        indices = candidates[band]
        delta = uv - cloud.pixels[indices]
        error = np.hypot(delta[:, 0], delta[:, 1])
        finite = np.isfinite(error)
        errors = error[finite]
        if not len(errors):
            continue
        outside = errors > tolerance
        rejected[indices[finite]] = outside
        compared += len(errors)
        mismatched += int(outside.sum())
        peak = float(errors.max())
        max_error = peak if max_error is None else max(max_error, peak)
    unprojectable = len(xyz) - compared
    report.update(
        compared_points=compared, mismatched_points=mismatched,
        unprojectable_points=unprojectable, max_error_px=max_error,
        match_fraction=(compared - mismatched) / len(xyz),
    )
    reasons = []
    if mismatched:
        reasons.append({
            "code": "cloud_source_pixel_error",
            "message": f"{mismatched:,} points exceed {tolerance:g} px from their stored centers",
        })
    if unprojectable:
        reasons.append({
            "code": "cloud_source_pixel_unprojectable",
            "message": f"{unprojectable:,} stored points have no finite forward projection",
        })
    x, y = cloud.pixels[rejected].T
    return report, as_mask(size, y * size[0] + x), reasons


class ProjectCloudVisibility(Tool3D):
    type_id, title, subtype = (
        "3d.cloud_project",
        "Project cloud and check visibility",
        "Point clouds",
    )
    parallel_safe = True
    process_inputs_readonly = True
    payload_reference = "cloud"
    inputs = (
        Port("cloud", "cloud"),
        Port("camera", "data"),
        Port("transform", "data", required=False, required_when_connected=True),
        Port("reference_depth", "depth", required=False, required_when_connected=True),
        Port("reference_color", required=False, required_when_connected=True),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("depth", "depth"),
        Port("coverage_mask", visual_type="region"),
        Port("color", required=False),
        Port("visible_mask", visual_type="region"),
        Port("occluded_mask", visual_type="region"),
        Port("unverified_mask", visual_type="region"),
        Port("visible_cloud", "cloud"),
        Port("occluded_cloud", "cloud"),
        Port("unverified_cloud", "cloud"),
        Port("report", "data"),
        Port("color_mismatch_mask", required=False, visual_type="region"),
        Port("source_pixel_mismatch_mask", required=False, visual_type="region"),
    )
    defaults = {
        "minimum_z_m": 0.001,
        "maximum_z_m": 10.0,
        "surface_tolerance_m": 0.0,
        "reference_tolerance_m": 0.01,
        "reference_units": "m",
        "reference_units_per_sample": 0.001,
        "color_alignment": "same_frame",
        "color_channel_tolerance": 0,
        "minimum_color_match_fraction": 1.0,
        "source_pixel_tolerance": -1.0,
    }
    parameter_choices = {
        "reference_units": ("m", "mm"),
        "color_alignment": ("same_frame", "pixel_grid"),
    }
    parameter_ranges = {
        "minimum_z_m": NumericRange(1e-6, 100_000),
        "maximum_z_m": NumericRange(1e-6, 100_000),
        "surface_tolerance_m": NumericRange(0, 100),
        "reference_tolerance_m": NumericRange(0, 100),
        "reference_units_per_sample": NumericRange(1e-9, 1000),
        "color_channel_tolerance": NumericRange(0, 255, whole=True),
        "minimum_color_match_fraction": NumericRange(0, 1),
        "source_pixel_tolerance": NumericRange(-1, 10000),
    }
    parameter_help = {
        "minimum_z_m": "Ignore samples nearer than this positive camera Z.",
        "maximum_z_m": "Ignore samples farther than this camera Z.",
        "surface_tolerance_m": "Maximum Z behind the nearest sample to share its visible surface.",
        "reference_tolerance_m": "Maximum Z difference for agreement with observed target depth.",
        "reference_units": "Length units for a depth reference without declared units.",
        "reference_units_per_sample": "Physical units per raw uint16 reference count.",
        "color_alignment": "Require matching known color and depth frames, "
        "or explicitly use an already registered pixel grid.",
        "color_channel_tolerance": "Maximum absolute error per RGB channel in uint8 levels.",
        "minimum_color_match_fraction": "Minimum fraction of compared pixels whose "
        "three channels meet the color tolerance.",
        "source_pixel_tolerance": "Maximum distance from each archived pixel center before "
        "rounding. Use the original camera grid. Negative disables this check.",
    }
    input_help = {
        "camera": "Target pinhole model and image dimensions, including applicable distortion.",
        "transform": "Rigid cloud-to-camera pose. Omit only when the cloud is in the camera frame.",
        "reference_depth": "Optional measured camera Z on this exact target grid.",
        "reference_color": "Optional registered uint8 RGB/BGR photograph for archive checks.",
        "mask": "Limit results and visibility assessment to these target pixels.",
        "region": "Select target pixels, intersecting the mask when supplied.",
    }

    output_help = {
        "color_mismatch_mask": "Pixels whose visible owner differs from the reference color. "
        "The mask is unavailable when no color comparison can be made.",
        "source_pixel_mismatch_mask": "Stored source cells with an excessive or unavailable "
        "projection. The mask is withheld if source pixel coordinates cannot be checked.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_inputs.remove("reference_color")
        self.exposed_outputs.remove("color_mismatch_mask")
        self.exposed_outputs.remove("source_pixel_mismatch_mask")

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if float(p["maximum_z_m"]) <= float(p["minimum_z_m"]):
            raise ValidationError("Maximum Z must exceed minimum Z", "maximum_z_m", "minimum_z_m")

    def process(self, inputs):
        cloud, camera, p = inputs["cloud"], inputs["camera"], self.parameters
        k, distortion, size = require_pinhole(camera)
        width, height = size
        if width * height > MAX_PIXELS:
            raise ValidationError("Target camera grid exceeds the 8,388,608 pixel projection limit")
        camera_frame = camera.get("frame", "camera")
        xyz = camera_coordinates(cloud, camera_frame, inputs.get("transform"))
        z = xyz[:, 2]
        lower, upper = float(p["minimum_z_m"]), float(p["maximum_z_m"])
        candidates = np.flatnonzero((z >= lower) & (z <= upper))

        reference = inputs.get("reference_depth")
        reference_color = inputs.get("reference_color")
        target = {"spatial": frame(size, f"{self.id}:target")}
        observed = None
        if reference_color is not None:
            self._validate_reference_color(reference_color, reference, camera)
            if reference is None:
                target.update(self.input_payloads["reference_color"])
        if reference is not None:
            camera_for_image(camera, reference)
            target.update(self.input_payloads["reference_depth"])
            observed = metric_depth(
                reference, p["reference_units_per_sample"], p["reference_units"]
            )
        target = applied_payload(target, camera.get(REVISION))

        cells = raster_indices(xyz, candidates, k, distortion, size)
        inside = cells >= 0
        points, cells = candidates[inside], cells[inside]
        in_frame_count = len(points)
        if "mask" in inputs or "region" in inputs:
            grid = image_with_payload(np.empty((height, width), np.uint8), target)
            selected = selection_mask(inputs, grid).ravel()[cells] != 0
            points, cells = points[selected], cells[selected]

        z_points = z[points]
        unique_cells, owners = nearest_samples(points, cells, z_points)
        nearest_z = z[owners]
        depth = np.full((height, width), np.nan, np.float32)
        depth.flat[unique_cells] = nearest_z
        nearest_per_sample = nearest_z[np.searchsorted(unique_cells, cells)]
        self_hidden = z_points - nearest_per_sample > float(p["surface_tolerance_m"])

        missing = np.zeros(len(points), bool)
        in_front = missing.copy()
        reference_hidden = missing.copy()
        if observed is not None:
            measured = observed.ravel()[cells]
            remaining = ~self_hidden
            delta = z_points - measured
            tolerance = float(p["reference_tolerance_m"])
            missing = remaining & ~np.isfinite(measured)
            in_front = remaining & (delta < -tolerance)
            reference_hidden = remaining & (delta > tolerance)

        hidden = self_hidden | reference_hidden
        unverified = missing | in_front
        visible = ~(hidden | unverified)
        visible_count = int(np.count_nonzero(visible))
        behind_count = int(np.count_nonzero(z <= 0))

        def subset(status):
            return cloud.subset(points[status])

        color = NO_VALUE
        if cloud.colors is not None:
            color = np.zeros((height, width, 3), np.uint8)
            color.reshape(-1, 3)[unique_cells] = cloud.colors[owners]
            color = ImageArray(color, "rgb")
        outputs = {
            "depth": DepthArray(depth, "m", lower, upper),
            "coverage_mask": as_mask(size, unique_cells),
            "color": color,
            "color_mismatch_mask": NO_VALUE,
            "source_pixel_mismatch_mask": NO_VALUE,
            "visible_mask": as_mask(size, cells[visible]),
            "occluded_mask": as_mask(size, cells[hidden]),
            "unverified_mask": as_mask(size, cells[unverified]),
            "visible_cloud": subset(visible),
            "occluded_cloud": subset(hidden),
            "unverified_cloud": subset(unverified),
            "report": {
                "camera_frame": camera_frame,
                "units": "m",
                "image_size": list(size),
                "compared_to_reference": observed is not None,
                "cloud_points": len(z),
                "behind_camera_points": behind_count,
                "clipped_z_points": len(z) - len(candidates) - behind_count,
                "outside_camera_grid_points": len(candidates) - in_frame_count,
                "outside_selection_points": in_frame_count - len(points),
                "projected_points": len(points),
                "covered_pixels": len(unique_cells),
                "visible_points": visible_count,
                "self_occluded_points": int(np.count_nonzero(self_hidden)),
                "reference_occluded_points": int(np.count_nonzero(reference_hidden)),
                "missing_reference_points": int(np.count_nonzero(missing)),
                "in_front_of_reference_points": int(np.count_nonzero(in_front)),
            },
        }
        graphics = {}
        if self.capture_graphics:
            # BGR channels independently show unknown, visible and occluded support.
            graphics["Visibility"] = cv2.merge(
                (outputs["unverified_mask"], outputs["visible_mask"], outputs["occluded_mask"])
            )
        reasons = [] if len(points) else ["no_projected_cloud_samples"]
        drawings = {}
        score = visible_count / len(points) if len(points) else 0.0
        message = f"{len(unique_cells)} covered pixels · {visible_count} visible points"
        if reference_color is not None:
            verified_owners = np.ones(len(owners), dtype=bool)
            if observed is not None:
                center_depth = observed.ravel()[unique_cells]
                verified_owners = (
                    np.isfinite(center_depth) & (np.abs(nearest_z - center_depth) <= tolerance)
                )
            color_report, mismatch, reason = compare_owner_colors(
                reference_color, cloud.colors, unique_cells, owners, verified_owners, p,
            )
            outputs["report"]["color_comparison"] = color_report
            outputs["color_mismatch_mask"] = mismatch
            if reason:
                details = {
                    "cloud_color_missing": "The point cloud has no RGB attribute",
                    "cloud_color_no_verified_pixels": "No pixels qualify for color comparison",
                    "cloud_color_out_of_tolerance": (
                        f"{color_report['mismatched_pixels']:,} pixels exceed the RGB tolerance"
                    ),
                }
                reasons.append({"code": reason, "message": details[reason]})
            score = color_report["match_fraction"] or 0.0
            message += (f" · {color_report['matched_pixels']}/{color_report['compared_pixels']} "
                        "color matches")
            if self.generate_graphics and mismatch is not NO_VALUE and mismatch.any():
                drawings["Archive color mismatches"] = GraphicDrawing(
                    outlines(mismatch, REJECTED, 4096), source="reference_color",
                )
        pixel_tolerance = float(p["source_pixel_tolerance"])
        if pixel_tolerance >= 0:
            check, pixel_mismatch, pixel_reasons = compare_source_pixels(
                cloud, xyz, k, distortion, size, pixel_tolerance,
            )
            outputs["report"]["source_pixel_check"] = check
            outputs["source_pixel_mismatch_mask"] = pixel_mismatch
            reasons.extend(pixel_reasons)
            score = min(score, check["match_fraction"] or 0.0)
            message += f" · {check['compared_points']:,} archived pixel centers checked"
            if self.generate_graphics and pixel_mismatch is not NO_VALUE and pixel_mismatch.any():
                drawings["Archive pixel center mismatches"] = GraphicDrawing(
                    outlines(pixel_mismatch, REJECTED, 4096), source="source_pixel_mismatch_mask",
                    from_output=True,
                )
        payloads = {key: target for key, value in outputs.items() if isinstance(value, np.ndarray)}
        if "color_mismatch_mask" in payloads:
            payloads["color_mismatch_mask"] = self.input_payloads["reference_color"]
        if "source_pixel_mismatch_mask" in payloads and reference_color is not None:
            payloads["source_pixel_mismatch_mask"] = self.input_payloads["reference_color"]
        return Result(
            outputs,
            graphics=graphics,
            drawings=drawings,
            payloads=payloads,
            passed=not reasons,
            score=score,
            fail_reasons=reasons,
            message=message,
        )

    def _validate_reference_color(self, color, depth, camera):
        if (
            color.ndim != 3 or color.shape[2] != 3 or color.dtype != np.uint8
            or image_format(color) not in ("bgr", "rgb")
        ):
            raise ValidationError("Reference color needs a uint8 RGB or BGR image")
        try:
            camera_for_image(camera, color)
            if depth is not None and self.parameters["color_alignment"] == "same_frame":
                require_same_frame((color, depth), message="Reference color and depth grids differ")
        except ValueError as error:
            raise ValidationError(str(error)) from error
        tickets = {
            ticket_key(payload["ticket"])
            for payload in self.input_payloads.values() if payload.get("ticket") is not None
        }
        if len(tickets) > 1:
            raise ValidationError("Archive color verification requires a shared capture ticket")
