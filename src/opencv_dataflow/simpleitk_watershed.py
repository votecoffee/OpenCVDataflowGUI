"""Native morphological watershed and sparse markers on a medical image grid."""

import copy
import math

import numpy as np

from .core import Block, Port, Result
from .images import ImageArray
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .simpleitk_image import (
    MedicalImage,
    image_metadata,
    require_medical,
    same_geometry,
    set_information,
    sitk_module,
    to_opencv,
)
from .tickets import ticket_key

MAX_VOXELS = 8_388_608
MAX_LABEL = 2**32 - 1
MAX_SEEDS = 4096
FINITE_LIMIT = float(np.finfo(np.float32).max)


def _grid_size(image):
    size = image.GetSize()
    if math.prod(size) > MAX_VOXELS:
        raise ValidationError("Watershed images support at most 8,388,608 voxels. Crop the volume.")
    return size


def _parse_seeds(rows):
    if not isinstance(rows, list) or len(rows) > MAX_SEEDS:
        raise ValidationError("Enter up to 4096 rows of [label, [x, y, z]]", "seeds_xyz")
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValidationError("Each marker must be [label, [x, y, z]]", "seeds_xyz")
        label, point = row
        if type(label) is not int or not 1 <= label <= MAX_LABEL:
            raise ValidationError("Marker IDs must be positive UInt32 integers", "seeds_xyz")
        if (
            not isinstance(point, list)
            or len(point) not in (2, 3)
            or any(
                type(coord) not in (int, float) or not -1e100 <= coord <= 1e100
                for coord in point
            )
        ):
            raise ValidationError("Marker coordinates must be finite XY or XYZ rows", "seeds_xyz")
    return rows


class MedicalWatershedMarkers(Block):
    type_id, title = "sitk.watershed_markers", "Place medical watershed markers"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = "Place sparse labeled seeds at voxel indices or physical points."
    inputs = (Port("image", "sitk"),)
    outputs = (Port("image", "sitk"), Port("info", "data"))
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    defaults = {"seeds_xyz": [], "coordinate_space": "index"}
    parameter_choices = {"coordinate_space": ("index", "physical")}
    parameter_help = {
        "seeds_xyz": "Rows like [label, [x, y, z]]. XY for 2D. Use positive labels up to UInt32.",
        "coordinate_space": "Zero-based voxel indices or physical coordinates on the input grid.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        rows = _parse_seeds(p["seeds_xyz"])
        if p["coordinate_space"] == "index" and any(
            int(coordinate) != coordinate for _, point in rows for coordinate in point
        ):
            raise ValidationError("Index markers require whole voxel coordinates", "seeds_xyz")

    def process(self, inputs):
        sitk = sitk_module()
        image = require_medical(inputs["image"])
        size = _grid_size(image)
        seeds = self.parameters["seeds_xyz"]
        if not seeds:
            raise ValidationError("Enter at least one labeled marker", "seeds_xyz")
        physical = self.parameters["coordinate_space"] == "physical"
        by_index = {}
        for label, point in seeds:
            if len(point) != len(size):
                raise ValidationError("Marker dimensions must match the input image", "seeds_xyz")
            if physical:
                continuous = image.TransformPhysicalPointToContinuousIndex(list(map(float, point)))
                if not all(-0.5 <= p < length - 0.5 for p, length in zip(continuous, size)):
                    raise ValidationError("Physical marker is outside the image", "seeds_xyz")
                index = tuple(image.TransformPhysicalPointToIndex(list(map(float, point))))
            else:
                index = tuple(map(int, point))
            if not all(0 <= p < length for p, length in zip(index, size)):
                raise ValidationError("Marker is outside the image grid", "seeds_xyz")
            if by_index.setdefault(index, label) != label:
                raise ValidationError("Two different marker IDs occupy the same voxel", "seeds_xyz")
        pixels = np.zeros(size[::-1], np.uint32)
        for index, label in by_index.items():
            pixels[index[::-1]] = label
        output = sitk.GetImageFromArray(pixels)
        set_information(output, image_metadata(image))
        markers = MedicalImage(output, copy.deepcopy(self.input_payloads["image"]))
        label_count = len(set(by_index.values()))
        return Result({
            "image": markers,
            "info": {
                **markers.describe(), "marker_voxels": len(by_index), "label_count": label_count,
            },
        }, message=f"{len(by_index)} marked voxels across {label_count} labels")


def _surface(sitk, image, p):
    values = sitk.GetArrayViewFromImage(image)
    low, high = values.min().item(), values.max().item()
    if not -FINITE_LIMIT <= low <= high <= FINITE_LIMIT:
        raise ValidationError("Use finite watershed samples within the Float32 range", "image")
    if values.dtype.kind in "iu" and not -(2**53) <= low <= high <= 2**53:
        raise ValidationError("Integer surface values must fit exactly in Float64", "image")
    source = sitk.Cast(image, sitk.sitkFloat64)
    if p["surface"] == "intensity":
        return source
    sigma = float(p["gradient_sigma"])
    if sigma:
        if min(image.GetSize()) < 4:
            raise ValidationError("Gaussian gradient needs four voxels per axis", "gradient_sigma")
        result = sitk.GradientMagnitudeRecursiveGaussian(source, sigma)
    else:
        result = sitk.GradientMagnitude(source, useImageSpacing=True)
    if not np.isfinite(sitk.GetArrayViewFromImage(result)).all():
        raise ValidationError("Gradient is non-finite. Check voxel spacing and smoothing.", "image")
    return result


def _marker_image(block, image, value):
    sitk = sitk_module()
    markers = require_medical(value)
    if not same_geometry(image, markers, tolerance=0):
        raise ValidationError("Markers must share the exact physical grid", "markers")
    a = block.input_payloads["image"].get("ticket")
    b = block.input_payloads["markers"].get("ticket")
    if block.parameters["input_alignment"] == "same_ticket" and a and b:
        if ticket_key(a) != ticket_key(b):
            raise ValidationError("Markers and image have different tickets", "markers")
    if markers.GetPixelIDTypeAsString().startswith("vector"):
        raise ValidationError("Use scalar integer marker labels", "markers")
    values = sitk.GetArrayViewFromImage(markers)
    if values.dtype.kind not in "iu" or int(values.min()) < 0 or int(values.max()) > MAX_LABEL:
        raise ValidationError("Use integer marker labels from zero through UInt32", "markers")
    if not values.any():
        raise ValidationError("Markers require at least one nonzero seed", "markers")
    return sitk.Cast(markers, sitk.sitkUInt32)


def _review(sitk, source, labels, p):
    size = source.image.GetSize()
    index = int(p["review_slice"])
    if index == -1:
        index = size[2] // 2 if len(size) == 3 else 0
    plane, _, payload = to_opencv(source, index=index)
    payload.pop("simpleitk", None)

    intensity = np.asarray(plane, dtype=np.float64)
    low, high = np.percentile(intensity, (1, 99))
    gray = np.zeros(intensity.shape, np.uint8)
    if high > low:
        gray = np.rint(255 * np.clip((intensity - low) / (high - low), 0, 1)).astype(np.uint8)
    plane_labels = labels[index] if len(size) == 3 else labels
    optional_background = int(p["review_background"])
    if optional_background != 0:
        plane_labels = np.where(plane_labels == optional_background, 0, plane_labels)
    overlay = sitk.LabelOverlay(
        sitk.GetImageFromArray(gray), sitk.GetImageFromArray(plane_labels),
        opacity=float(p["review_opacity"]), backgroundValue=0,
    )
    return ImageArray(sitk.GetArrayFromImage(overlay), "rgb"), payload


class MedicalWatershed(Block):
    type_id, title = "sitk.watershed", "Medical morphological watershed"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = "Create basins from a scalar feature surface or flood from labeled markers."
    inputs = (
        Port("image", "sitk"),
        Port("markers", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("info", "data"), Port("review", required=False))
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "surface": "gradient", "gradient_sigma": 0.0, "level": 0.0, "connectivity": "face",
        "mark_watershed_line": True, "input_alignment": "same_ticket",
        "review_slice": -1, "review_background": 0, "review_opacity": 0.35,
    }
    parameter_choices = {
        "surface": ("intensity", "gradient"),
        "connectivity": ("face", "full"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_ranges = {
        "gradient_sigma": NumericRange(0), "level": NumericRange(0),
        "review_slice": NumericRange(-1, 65535, whole=True),
        "review_background": NumericRange(0, MAX_LABEL, whole=True),
        "review_opacity": NumericRange(0, 1),
    }
    parameter_help = {
        "surface": "Use supplied values as the flooding surface, or derive a physical gradient.",
        "gradient_sigma": "Physical Gaussian gradient sigma. Zero uses finite differences.",
        "level": "Suppress shallow minima by this height in surface units. Used without markers.",
        "connectivity": "Face neighbors (4/6) or full neighbors (8/26).",
        "mark_watershed_line": "Assign label zero to watershed lines.",
        "input_alignment": "Require an exact matching grid. Same ticket also checks known tickets.",
        "review_slice": "Z index for the review image. Use -1 for the middle, or zero for 2D.",
        "review_background": "Hide this label in the review, in addition to label zero.",
        "review_opacity": "Label tint strength in the review only.",
    }
    input_help = {
        "image": "Finite 2D or 3D scalar source. Native output uses its physical grid.",
        "markers": "Optional same-grid label map. Zero is unmarked; nonzero labels identify seeds.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["mark_watershed_line"]) is not bool:
            raise ValidationError("Use true or false for watershed lines", "mark_watershed_line")

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        source = inputs["image"]
        image = require_medical(source)
        _grid_size(image)
        if image.GetPixelIDTypeAsString().startswith("vector") or min(image.GetSize()) < 2:
            raise ValidationError("Use a scalar image with at least two voxels per axis", "image")
        markers = _marker_image(self, image, inputs["markers"]) if "markers" in inputs else None
        surface = _surface(sitk, image, p)
        native_flags = {
            "fullyConnected": p["connectivity"] == "full",
            "markWatershedLine": p["mark_watershed_line"],
        }
        if markers is None:
            labels = sitk.MorphologicalWatershed(surface, level=float(p["level"]), **native_flags)
        else:
            labels = sitk.MorphologicalWatershedFromMarkers(surface, markers, **native_flags)
        set_information(labels, image_metadata(image))
        output = MedicalImage(labels, copy.deepcopy(self.input_payloads["image"]))
        values = sitk.GetArrayViewFromImage(output.image)
        ids, counts = np.unique(values, return_counts=True)
        count = int(np.count_nonzero(ids))
        zero_voxels = int(counts[0]) if ids[0] == 0 else 0
        info = {**output.describe(), "label_count": count, "zero_voxels": zero_voxels,
                "seeded": markers is not None}
        outputs = {"image": output, "info": info, "review": NO_VALUE}
        payloads = {}
        if "review" in self.exposed_outputs:
            outputs["review"], payloads["review"] = _review(sitk, source, values, p)
        message = f"{count} labels · {zero_voxels} line voxels"
        return Result(outputs, payloads=payloads, message=message)
