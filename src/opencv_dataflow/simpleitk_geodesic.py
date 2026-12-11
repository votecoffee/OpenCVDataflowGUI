"""Geodesic level-set evolution on the native medical grid."""

import math

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_alignment import aligned_medical_input, require_integer_labels
from .simpleitk_image import (
    MedicalImage,
    image_metadata,
    require_medical,
    set_information,
    sitk_module,
)

_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _scalar_limits(sitk, image, port):
    if image.GetPixelIDTypeAsString().startswith("vector"):
        raise ValidationError("Use a scalar medical image", port)
    values = sitk.GetArrayViewFromImage(image)
    low, high = float(values.min()), float(values.max())
    if not (-_FLOAT32_MAX <= low <= high <= _FLOAT32_MAX):
        raise ValidationError("Use finite samples within the Float32 range", port)
    return low, high


def _initial_level_set(sitk, initial, mode):
    if mode == "mask":
        require_integer_labels(initial, "initial")
        binary = initial != 0
        low, high = _scalar_limits(sitk, binary, "initial")
        if low == high:
            raise ValidationError("Initial mask needs foreground and background", "initial")
        return sitk.SignedMaurerDistanceMap(
            binary, insideIsPositive=False, squaredDistance=False, useImageSpacing=True
        )
    low, high = _scalar_limits(sitk, initial, "initial")
    if not np.float32(low) <= 0 < np.float32(high):
        raise ValidationError(
            "Initial level set needs nonpositive inside and positive outside samples", "initial"
        )
    return sitk.Cast(initial, sitk.sitkFloat32)


def _edge_potential(sitk, image, sigma, edge_scale):
    _scalar_limits(sitk, image, "image")
    source = sitk.Cast(image, sitk.sitkFloat32)
    if sigma > 0:
        if min(source.GetSize()) < 4:
            raise ValidationError(
                "Gaussian gradient needs at least four samples on each axis; use zero sigma",
                "gradient_sigma",
            )
        gradient = sitk.GradientMagnitudeRecursiveGaussian(source, sigma)
    else:
        gradient = sitk.GradientMagnitude(source, useImageSpacing=True)
    _scalar_limits(sitk, gradient, "image")
    potential = sitk.Cast(1.0 / (1.0 + gradient / edge_scale), sitk.sitkFloat32)
    _scalar_limits(sitk, potential, "edge_scale")
    return potential


class MedicalGeodesicContour(Block):
    type_id, title = "sitk.geodesic_contour", "Medical geodesic active contour"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = "Evolve a starting mask or level set toward edges in a 2D or 3D medical image."
    inputs = (
        Port("image", "sitk"),
        Port("initial", "sitk"),
        Port("potential", "sitk", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image", "sitk"),
        Port("level_set", "sitk"),
        Port("potential", "sitk"),
        Port("count", "integer"),
        Port("info", "data"),
    )
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "initial_mode": "mask",
        "gradient_sigma": 1.0,
        "edge_scale": 5.0,
        "propagation": 1.0,
        "curvature": 0.2,
        "advection": 1.0,
        "reverse_expansion": False,
        "max_iterations": 100,
        "max_rms_error": 0.01,
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "initial_mode": ("mask", "signed_level_set"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_ranges = {
        "gradient_sigma": NumericRange(0.0),
        "edge_scale": NumericRange(math.nextafter(0.0, 1.0)),
        "propagation": NumericRange(),
        "curvature": NumericRange(),
        "advection": NumericRange(),
        "max_iterations": NumericRange(1, 2000, whole=True),
        "max_rms_error": NumericRange(0.0),
    }
    parameter_help = {
        "initial_mode": "Integer mask with nonzero inside, or a signed field with <=0 inside.",
        "gradient_sigma": "Gaussian gradient sigma in physical units. Zero uses no smoothing.",
        "edge_scale": "Gradient magnitude at which computed potential drops to 0.5.",
        "propagation": "Outward speed when positive, inward when negative.",
        "curvature": "Strength of contour smoothing.",
        "advection": "Weight of attraction toward intensity edges.",
        "reverse_expansion": "Use the native reverse expansion direction setting.",
        "max_iterations": "Maximum evolution iterations.",
        "max_rms_error": "Stop early when the RMS change of the evolving field is small enough.",
        "input_alignment": "Match the grids. Same ticket mode also matches known tickets.",
    }
    input_help = {
        "image": "Reference intensity image and the source for the automatic edge potential.",
        "initial": "Starting region or signed level set on the image's exact physical grid.",
        "potential": "Optional same-grid potential in [0, 1]. Values near zero slow the front.",
    }
    output_help = {
        "image": "UInt8 mask with 1 inside the evolved contour and 0 outside.",
        "level_set": "Float32 field with nonpositive values inside the final contour.",
        "potential": "Float32 edge potential used for evolution on the source grid.",
        "count": "Number of samples inside the final contour.",
        "info": "Elapsed iterations, final RMS change, stopping-limit check and potential source.",
    }

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        if self._cancelled():
            raise InterruptedError("Geodesic contour stopped")
        image = require_medical(inputs["image"])
        initial = aligned_medical_input(self, image, inputs, "initial")
        if image.GetPixelIDTypeAsString().startswith("vector") or min(image.GetSize()) < 2:
            raise ValidationError("Use a scalar image with at least two samples per axis", "image")
        start = _initial_level_set(sitk, initial, p["initial_mode"])
        if "potential" in inputs:
            supplied = aligned_medical_input(self, image, inputs, "potential")
            low, high = _scalar_limits(sitk, supplied, "potential")
            if low < 0 or high > 1:
                raise ValidationError("Edge potential must be between 0 and 1", "potential")
            potential = sitk.Cast(supplied, sitk.sitkFloat32)
        else:
            potential = _edge_potential(
                sitk, image, float(p["gradient_sigma"]), float(p["edge_scale"])
            )

        operator = sitk.GeodesicActiveContourLevelSetImageFilter()
        operator.SetPropagationScaling(float(p["propagation"]))
        operator.SetCurvatureScaling(float(p["curvature"]))
        operator.SetAdvectionScaling(float(p["advection"]))
        operator.SetReverseExpansionDirection(p["reverse_expansion"])
        operator.SetNumberOfIterations(int(p["max_iterations"]))
        operator.SetMaximumRMSError(float(p["max_rms_error"]))
        operator.AddCommand(
            sitk.sitkIterationEvent, lambda: operator.Abort() if self._cancelled() else None
        )
        try:
            field = operator.Execute(start, potential)
        except RuntimeError as exc:
            if self._cancelled():
                raise InterruptedError("Geodesic contour stopped") from exc
            raise
        finally:
            operator.RemoveAllCommands()
        if self._cancelled():
            raise InterruptedError("Geodesic contour stopped")
        _scalar_limits(sitk, field, "level_set")
        rms = float(operator.GetRMSChange())
        if not math.isfinite(rms):
            raise ValidationError("Geodesic contour did not reach a finite RMS change")
        iterations = int(operator.GetElapsedIterations())
        mask = field <= 0
        count = int(np.count_nonzero(sitk.GetArrayViewFromImage(mask)))
        grid = image_metadata(image)
        outputs = {}
        for name, native in (("image", mask), ("level_set", field), ("potential", potential)):
            set_information(native, grid)
            outputs[name] = MedicalImage(native, self.input_payloads["image"])
        outputs.update(
            count=count,
            info={
                "count": count,
                "iterations": iterations,
                "rms_change": rms,
                "rms_within_limit": rms <= float(p["max_rms_error"]),
                "potential_source": "input" if "potential" in inputs else "gradient",
            },
        )
        return Result(
            outputs,
            payloads={"info": {}, "count": {}},
            message=f"Segmented {count} samples in {iterations} iterations",
        )
