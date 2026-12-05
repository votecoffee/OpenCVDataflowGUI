"""Native AprilTag detections and calibrated IPPE square pose qualification."""

import os
from collections import Counter
from contextlib import nullcontext
from importlib.metadata import version

import cv2
import numpy as np

from .core import Block, Port, Result
from .features import overlay_image
from .geometry3d_common import camera_for_image, pose_matrix, pose_record, require_pinhole
from .graphics_layers import GraphicDrawing, draw_object, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .planar_pose import _AXES, _ippe_candidates, _unique
from .processing import gray_image
from .result_graphics import ACCEPTED, REJECTED
from .selection import SELECTION_INPUTS, contains, selection_mask

_FAMILIES = ("tag36h11", "tag16h5", "tag25h9", "tagCircle21h7", "tagStandard41h12")
_MAX_PIXELS = 8_400_000
_MAX_TAGS = 4096
_TAG_AXES = np.diag([1, -1, -1])
_INSTALL = (
    'Install pupil-apriltags and its native library with the "apriltags" extra. '
    "Windows Python 3.14 may need a source build and native dependency repair."
)


def _detector(settings):
    try:
        from pupil_apriltags import Detector

        runtime = nullcontext()
        if os.name == "nt":
            try:
                from pupil_pthreads_win import dll_path
            except ImportError:
                pass  # Repaired upstream wheels can supply their own DLL.
            else:
                runtime = os.add_dll_directory(str(dll_path.resolve().parent))
        with runtime:
            detector = Detector(
                families=settings["family"],
                nthreads=int(settings["threads"]),
                quad_decimate=float(settings["quad_decimate"]),
                quad_sigma=float(settings["quad_sigma"]),
                refine_edges=int(settings["refine_edges"]),
                decode_sharpening=float(settings["decode_sharpening"]),
            )
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(f"{_INSTALL} {exc}") from exc
    # 1.0.4.post11's constructor casts sharpening to int despite the native double field.
    detector.tag_detector_ptr.contents.decode_sharpening = float(settings["decode_sharpening"])
    return detector


def _tag_poses(tag, k, d, frame, settings):
    scale = float(settings["tag_size_m"]) / 2
    # Native corner order starts at the decoded lower left. IPPE needs TL, TR, BR, BL.
    xy = np.asarray(tag["corners"], dtype=np.float64)[::-1].copy()
    _, ranked = _ippe_candidates(
        _AXES, xy, k, d, "ippe_square", scale, float(settings["max_rms_px"])
    )
    records = [
        pose_record(
            pose_matrix(rotation @ _TAG_AXES, translation * scale),
            f"apriltag:{tag['family']}:{tag['id']}",
            frame,
            "m",
            tag_id=tag["id"],
            family=tag["family"],
            rms_pixels=measure["rms_px"],
        )
        for measure, (rotation, _, translation) in _unique(ranked)
    ]
    ambiguous = len(records) > 1 and records[1]["rms_pixels"] - records[0]["rms_pixels"] <= float(
        settings["ambiguity_gap_px"]
    )
    return records, ambiguous


def _draw_tag_axes(pose, k, d, length):
    xyz = np.vstack((np.zeros(3), np.eye(3) * length))
    transform = np.asarray(pose["source_to_target"])
    if np.any(xyz @ transform[2, :3] + transform[2, 3] <= 0):
        return ()
    xy = cv2.projectPoints(xyz, np.asarray(pose["rvec"]), np.asarray(pose["translation"]), k, d)[
        0
    ].reshape(4, 2)
    if not np.isfinite(xy).all():
        return ()
    return tuple(
        graphic_object("arrow", (xy[0], endpoint), color)
        for endpoint, color in zip(
            xy[1:], ((50, 50, 240), (45, 215, 45), (240, 100, 45)), strict=True
        )
    )


class DetectAprilTags(Block):
    type_id, title = "inspect.pupil_apriltags", "Detect AprilTags (Pupil)"
    category = block_type = "Inspection"
    subtype = "Fiducials"
    description = "Detect AprilTag markers and optionally estimate their calibrated 3D poses."
    inputs = (
        *SELECTION_INPUTS,
        Port("camera", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("tags", "data"),
        Port("poses", "data"),
        Port("pose", "data", required=False, visual_type="pose"),
        Port("count", "integer"),
        Port("overlay", required=False),
        Port("report", "data"),
    )
    defaults = {
        "family": "tag36h11",
        "threads": 1,
        "quad_decimate": 1.0,
        "quad_sigma": 0.0,
        "refine_edges": True,
        "decode_sharpening": 0.25,
        "maximum_hamming": 2,
        "minimum_margin": 0.0,
        "minimum_tags": 1,
        "tag_size_m": 0.04,
        "max_rms_px": 3.0,
        "ambiguity_gap_px": 0.2,
        "draw_overlay": True,
    }
    parameter_choices = {"family": _FAMILIES}
    parameter_ranges = {
        "threads": NumericRange(1, 16, whole=True),
        "quad_decimate": NumericRange(1, 8),
        "quad_sigma": NumericRange(-4, 4),
        "decode_sharpening": NumericRange(0, 5),
        "maximum_hamming": NumericRange(0, 2, whole=True),
        "minimum_margin": NumericRange(0),
        "minimum_tags": NumericRange(1, _MAX_TAGS, whole=True),
        "tag_size_m": NumericRange(1e-6, 100),
        "max_rms_px": NumericRange(0),
        "ambiguity_gap_px": NumericRange(0),
    }
    parameter_help = {
        "quad_decimate": "Downsample for quad detection. Decoding uses the original grid.",
        "quad_sigma": "Quad detection blur sigma. Negative values sharpen the quad image.",
        "tag_size_m": "Side length in meters between the tag's black and white boundary corners.",
        "minimum_tags": "Minimum unique qualified tags, or qualified poses with a camera.",
        "ambiguity_gap_px": "Pixel RMS gap at or below which the two pose solutions are ambiguous.",
    }
    input_help = {
        "camera": "Optional calibrated pinhole model for the current image grid.",
        "mask": "Keep detections whose centers lie inside this mask.",
        "region": "Keep detections whose centers lie inside this region.",
    }
    output_help = {
        "tags": "Native decoded geometry, scores, and acceptance status by tag ID.",
        "poses": "Unambiguous qualified tag-to-camera poses, in meters.",
        "pose": "Single qualified pose when exactly one is available and the block passes.",
        "count": "Number of qualified tags, or qualified poses with a camera.",
    }
    payload_reference = "image"
    preview_safe = parallel_safe = process_inputs_readonly = composes_result_image = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        for field in ("refine_edges", "draw_overlay"):
            if type(p[field]) is not bool:
                raise ValidationError("Use an on/off value", field)

    def process(self, inputs):
        p, source = self.parameters, inputs["image"]
        if source.shape[0] * source.shape[1] > _MAX_PIXELS:
            raise ValidationError("AprilTag detection accepts up to 8,400,000 pixels")
        gray = gray_image(source, (np.uint8,), auto_depth=True)
        selection = selection_mask(inputs, gray)
        camera = inputs.get("camera")
        if camera is not None:
            k, d, _ = require_pinhole(camera)
            camera_for_image(camera, source)

        detector = _detector(p)
        try:
            decoded = detector.detect(np.ascontiguousarray(gray))
        finally:
            del detector
        if len(decoded) > _MAX_TAGS:
            raise ValidationError("Too many AprilTag detections for one image")
        tags = []
        for item in decoded:
            if not contains(selection, item.center):
                continue
            margin, hamming = float(item.decision_margin), int(item.hamming)
            tags.append(
                {
                    "id": int(item.tag_id),
                    "family": item.tag_family.decode("ascii"),
                    "corners": item.corners.tolist(),
                    "center": item.center.tolist(),
                    "homography": item.homography.tolist(),
                    "decision_margin": margin,
                    "hamming": hamming,
                    "status": (
                        "accepted"
                        if margin >= float(p["minimum_margin"]) and hamming <= p["maximum_hamming"]
                        else "decode_quality"
                    ),
                }
            )
        tags.sort(key=lambda tag: (tag["id"], *tag["center"]))
        seen = Counter(tag["id"] for tag in tags if tag["status"] == "accepted")
        duplicates = sorted(tag_id for tag_id, count in seen.items() if count > 1)

        poses, graphics = [], []
        overlay = overlay_image(source) if p["draw_overlay"] else NO_VALUE
        draw = self.generate_graphics or overlay is not NO_VALUE
        for tag in tags:
            if tag["status"] == "accepted" and seen[tag["id"]] > 1:
                tag["status"] = "duplicate_id"
            if camera is not None and tag["status"] == "accepted":
                hypotheses, ambiguous = _tag_poses(tag, k, d, camera.get("frame", "camera"), p)
                tag["pose_hypotheses"] = hypotheses
                if ambiguous:
                    tag["status"] = "pose_ambiguous"
                elif not hypotheses:
                    tag["status"] = "pose_rejected"
                else:
                    poses.append(hypotheses[0])
                    if draw:
                        graphics.extend(_draw_tag_axes(poses[-1], k, d, float(p["tag_size_m"]) / 2))
            if draw:
                color = ACCEPTED if tag["status"] == "accepted" else REJECTED
                graphics.extend(
                    (
                        graphic_object("polyline", tag["corners"], color, closed=True),
                        graphic_object("label", [tag["center"]], color, text=str(tag["id"])),
                    )
                )
        if overlay is not NO_VALUE:
            identity = np.eye(3)
            for item in graphics:
                draw_object(overlay, item, identity)
        count = sum(tag["status"] == "accepted" for tag in tags)
        reasons = []
        if duplicates:
            reasons.append("apriltag_duplicate_ids")
        if count < p["minimum_tags"]:
            reasons.append("apriltag_below_minimum")
        return Result(
            {
                "tags": tags,
                "poses": poses,
                "pose": poses[0] if not reasons and len(poses) == 1 else NO_VALUE,
                "count": count,
                "overlay": overlay,
                "report": {
                    "backend": "pupil-apriltags",
                    "version": version("pupil-apriltags"),
                    "family": p["family"],
                    "pose_solver": "ippe_square" if camera is not None else None,
                    "duplicate_ids": duplicates,
                },
            },
            drawings={"AprilTags": GraphicDrawing(tuple(graphics))}
            if graphics and self.generate_graphics
            else {},
            passed=not reasons,
            fail_reasons=reasons,
            message=f"{count} qualified AprilTags",
        )
