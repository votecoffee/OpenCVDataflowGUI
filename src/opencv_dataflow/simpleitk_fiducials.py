"""Volumetric Canny detection and physical spherical fiducial measurement."""

import math

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_alignment import aligned_medical_input, require_integer_labels
from .simpleitk_coordinates import MEDICAL_COORDINATE_MODEL, medical_frame_id
from .simpleitk_image import (
    MedicalImage,
    check_allocation,
    image_metadata,
    require_medical,
    set_information,
    sitk_module,
)


def _axis_values(values, port):
    if (
        not isinstance(values, list)
        or len(values) not in (1, 2, 3)
        or any(type(value) not in (int, float) or not 0 <= value <= 1e12 for value in values)
    ):
        raise ValidationError("Use one, two or three finite nonnegative axis values", port)
    if port == "maximum_error_xyz" and any(not 0 < value <= 0.5 for value in values):
        raise ValidationError("Maximum error must be greater than 0 and at most 0.5", port)
    return values


def _expand(values, dimension, port):
    if len(values) == 1:
        return values * dimension
    if len(values) != dimension:
        raise ValidationError("Axis values must match the image dimension", port)
    return values


class MedicalCanny(Block):
    type_id, title = "sitk.canny", "Medical Canny edges"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = "Detect edges natively on scalar 2D or 3D medical images."
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("count", "integer"))
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "lower": 0.0,
        "upper": 200.0,
        "variance_xyz": [1.0],
        "maximum_error_xyz": [0.01],
        "precision": "float32",
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "precision": ("float32", "float64"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_ranges = {"lower": NumericRange(0.0), "upper": NumericRange(0.0)}
    parameter_help = {
        "lower": "Lower native Canny hysteresis threshold.",
        "upper": "Upper native Canny hysteresis threshold.",
        "variance_xyz": "Native Gaussian variance per axis, or one value for all axes.",
        "maximum_error_xyz": "Native Gaussian approximation error by axis, in (0, 0.5].",
        "precision": "Floating-point precision for native edge processing.",
        "input_alignment": "Check the exact mask grid and optionally match known tickets.",
    }
    input_help = {"mask": "Optional integer mask that clips edges after detection."}
    output_help = {
        "image": "UInt8 edge mask with values zero and one on the input grid.",
        "count": "Number of edge samples remaining after output masking.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["lower"] > p["upper"]:
            raise ValidationError("Lower threshold must be at most Upper", "lower", "upper")
        for port in ("variance_xyz", "maximum_error_xyz"):
            _axis_values(p[port], port)

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        if self._cancelled():
            raise InterruptedError("Medical Canny stopped")
        source = require_medical(inputs["image"])
        if source.GetPixelIDTypeAsString().startswith("vector") or min(source.GetSize()) < 2:
            raise ValidationError("Use a scalar image with at least two samples per axis", "image")
        values = sitk.GetArrayViewFromImage(source)
        itemsize = np.dtype(p["precision"]).itemsize
        check_allocation(list(source.GetSize()), 1, itemsize)
        max_sample = np.finfo(p["precision"]).max
        if not -max_sample <= float(values.min()) <= float(values.max()) <= max_sample:
            raise ValidationError("Use finite intensities within the selected precision", "image")
        mask = None
        if "mask" in inputs:
            mask = aligned_medical_input(self, source, inputs, "mask")
            require_integer_labels(mask, "mask")
        operator = sitk.CannyEdgeDetectionImageFilter()
        operator.SetLowerThreshold(float(p["lower"]))
        operator.SetUpperThreshold(float(p["upper"]))
        operator.SetVariance(_expand(p["variance_xyz"], source.GetDimension(), "variance_xyz"))
        operator.SetMaximumError(
            _expand(p["maximum_error_xyz"], source.GetDimension(), "maximum_error_xyz")
        )
        pixel_type = sitk.sitkFloat32 if itemsize == 4 else sitk.sitkFloat64
        floating = source if source.GetPixelID() == pixel_type else sitk.Cast(source, pixel_type)
        operator.AddCommand(
            sitk.sitkProgressEvent, lambda: operator.Abort() if self._cancelled() else None
        )
        try:
            edges = operator.Execute(floating)
        except RuntimeError as exc:
            if self._cancelled():
                raise InterruptedError("Medical Canny stopped") from exc
            raise
        finally:
            operator.RemoveAllCommands()
        if self._cancelled():
            raise InterruptedError("Medical Canny stopped")
        output = edges != 0
        if mask is not None:
            output = sitk.Mask(output, sitk.Cast(mask != 0, sitk.sitkUInt8))
        count = int(np.count_nonzero(sitk.GetArrayViewFromImage(output)))
        set_information(output, image_metadata(source))
        return Result(
            {"image": MedicalImage(output, self.input_payloads["image"]), "count": count},
            payloads={"count": {}},
            message=f"Detected {count} edge samples",
        )


def _fit_sphere(index_xyz, image):
    points = index_xyz * image.GetSpacing()
    points = points @ np.asarray(image.GetDirection()).reshape(3, 3).T
    pivot = points.mean(axis=0)
    points -= pivot
    scale = float(np.max(np.abs(points)))
    if not 0 < scale < math.inf:
        raise ValidationError("Use a finite, nonzero physical span for the edge samples", "image")
    points /= scale
    design = np.column_stack((2 * points, np.ones(len(points))))
    coefficients, _, rank, _ = np.linalg.lstsq(
        design, np.einsum("ij,ij->i", points, points), rcond=1e-10
    )
    if rank != 4:
        raise ValidationError("Sphere fitting needs non-coplanar edge samples", "image")
    center = coefficients[:3]
    radius2 = float(center @ center + coefficients[3])
    if radius2 <= 0 or not math.isfinite(radius2):
        raise ValidationError("The fitted sphere has no finite positive radius", "image")
    radius = math.sqrt(radius2)
    residuals = np.linalg.norm(points - center, axis=1) - radius
    center = center * scale + pivot + image.GetOrigin()
    return center.tolist(), radius * scale, float(np.sqrt(np.mean(residuals**2))) * scale


class MeasureMedicalSphere(Block):
    type_id, title = "sitk.measure_sphere", "Measure a medical sphere"
    category, block_type, subtype = "SimpleITK", "Image processing", "Measurements"
    description = "Measure one labeled sphere by occupied volume or by fitting its edge voxels."
    inputs = (Port("image", "sitk"),)
    outputs = (Port("center", "data"), Port("radius", "number"), Port("info", "data"))
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    defaults = {"method": "volume", "label": 1, "frame_id": ""}
    parameter_choices = {"method": ("volume", "edge_fit")}
    parameter_ranges = {"label": NumericRange(1, 2**53, whole=True)}
    parameter_help = {
        "method": "Volume uses all selected label voxels. Edge fit expects a single sphere's edge.",
        "label": "Nonzero integer label selecting the fiducial.",
        "frame_id": "Optional physical frame name recorded with the measured center.",
    }
    output_help = {
        "center": "Typed medical physical point in the source frame.",
        "radius": "Sphere radius in the source grid's physical units.",
        "info": "Fit method, center, radius, sample count and edge-fit RMS residual.",
    }

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        source = inputs["image"]
        native = require_medical(source)
        if native.GetDimension() != 3:
            raise ValidationError("Sphere measurement requires a 3D medical label image", "image")
        require_integer_labels(native, "image")
        included = sitk.GetArrayViewFromImage(native) == int(p["label"])
        count = int(np.count_nonzero(included))
        if not count:
            raise ValidationError("Selected label is absent", "label")
        if p["method"] == "volume":
            binary = sitk.GetImageFromArray(included.astype(np.uint8))
            binary.CopyInformation(native)
            shape = sitk.LabelShapeStatisticsImageFilter()
            shape.Execute(binary)
            xyz = list(shape.GetCentroid(1))
            radius = float(shape.GetEquivalentSphericalRadius(1))
            rms = None
        else:
            if not 4 <= count <= 1_000_000:
                raise ValidationError("Fit requires 4 to 1,000,000 selected edge samples", "image")
            xyz, radius, rms = _fit_sphere(np.argwhere(included)[:, ::-1], native)
        if not math.isfinite(radius) or radius <= 0 or not np.isfinite(xyz).all():
            raise ValidationError("The sphere has no finite center and positive radius", "image")
        measured = {
            "method": p["method"],
            "center_xyz": xyz,
            "radius": radius,
            "sample_count": count,
            "rms_radial_residual": rms,
        }
        coordinates = {
            "model": MEDICAL_COORDINATE_MODEL,
            "space": "physical",
            "frame_id": medical_frame_id(source, p["frame_id"]),
            "points_xyz": [xyz],
        }
        return Result(
            {"center": coordinates, "radius": radius, "info": measured},
            message=f"Sphere radius {radius:.5g} in physical grid units",
        )
