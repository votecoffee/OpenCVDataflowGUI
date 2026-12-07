"""Native medical derivative responses with explicit spacing and vector frames."""

import math
from abc import ABC, abstractmethod

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_image import (
    MedicalImage,
    check_allocation,
    image_metadata,
    medical_float_input,
    require_medical,
    set_information,
    sitk_module,
)
from .simpleitk_label_data import aligned_medical_input, require_integer_labels


class _MedicalDerivative(Block, ABC):
    category, block_type, subtype = "SimpleITK", "Image processing", "Processing"
    inputs = (
        Port("image", "sitk"),
        Port("output_mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("info", "data"))
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "method": "finite_difference",
        "spacing_mode": "physical",
        "sigma": 1.0,
        "normalize_across_scale": False,
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "method": ("finite_difference", "gaussian"),
        "spacing_mode": ("physical", "voxel"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_ranges = {"sigma": NumericRange(0.000001, 10000)}
    parameter_help = {
        "method": "Use a direct finite difference or a recursive derivative of a Gaussian.",
        "spacing_mode": "Use physical spacing or treat the image axes as unit voxels.",
        "sigma": "Gaussian standard deviation in the selected spacing units.",
        "normalize_across_scale": "Scale-normalize the native Gaussian derivative.",
        "input_alignment": "Match the mask grid. Same ticket mode also matches known tickets.",
    }
    input_help = {
        "image": "Scalar 2D or 3D medical intensities.",
        "output_mask": "Zero derivative outputs at zero mask voxels after full-image filtering.",
    }

    @abstractmethod
    def _operator(self, sitk, gaussian):
        """Create the native difference or recursive Gaussian filter."""

    def _responses(self, sitk, operator, image):
        return {"image": operator.Execute(image)}

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["normalize_across_scale"]) is not bool:
            raise ValidationError("Use a checkbox value", "normalize_across_scale")

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        source = require_medical(inputs["image"])
        native = medical_float_input(sitk, source)
        gaussian = p["method"] == "gaussian"
        physical = p["spacing_mode"] == "physical"
        dimension = native.GetDimension()
        effective_spacing = list(native.GetSpacing()) if physical else [1.0] * dimension
        mask = None
        if "output_mask" in inputs:
            supplied = aligned_medical_input(self, source, inputs, "output_mask")
            require_integer_labels(supplied, "output_mask")
            mask = sitk.GetArrayViewFromImage(supplied) != 0

        operator = self._operator(sitk, gaussian)
        if gaussian:
            if min(native.GetSize()) < 4:
                raise ValidationError(
                    "Recursive Gaussian derivatives need at least four voxels per axis", "image"
                )
            operator.SetSigma(float(p["sigma"]))
            operator.SetNormalizeAcrossScale(p["normalize_across_scale"])
            if not physical:
                native = sitk.Image(native)
                native.SetSpacing(effective_spacing)
        else:
            operator.SetUseImageSpacing(physical)

        responses = self._responses(sitk, operator, native)
        grid = image_metadata(source)
        outputs = {}
        for name, result in responses.items():
            samples = sitk.GetArrayViewFromImage(result)
            if not math.isfinite(samples.min()) or not math.isfinite(samples.max()):
                raise ValidationError("The derivative produced nonfinite values", "image")
            if mask is not None:
                vector = result.GetNumberOfComponentsPerPixel() > 1
                selected = np.where(mask[..., None] if vector else mask, samples, 0)
                result = sitk.GetImageFromArray(selected, isVector=vector)
            set_information(result, grid)
            outputs[name] = MedicalImage(result, self.input_payloads["image"])
        info = {
            "method": p["method"],
            "spacing_mode": p["spacing_mode"],
            "working_spacing_xyz": effective_spacing,
            "output_mask_applied": mask is not None,
        }
        if gaussian:
            info.update(sigma=float(p["sigma"]), normalize_across_scale=p["normalize_across_scale"])
        if "gradient" in responses:
            info["component_frame"] = p["component_frame"]
        outputs["info"] = info
        return Result(outputs, payloads={"info": {}}, message=f"{self.title} ({p['method']})")


class MedicalGradient(_MedicalDerivative):
    type_id, title = "sitk.gradient", "Medical gradient"
    description = "Compute gradient magnitude and signed XYZ components on a medical image."
    outputs = (Port("image", "sitk"), Port("gradient", "sitk"), Port("info", "data"))
    defaults = {**_MedicalDerivative.defaults, "component_frame": "physical"}
    parameter_choices = {
        **_MedicalDerivative.parameter_choices,
        "component_frame": ("physical", "image_axes"),
    }
    parameter_help = {
        **_MedicalDerivative.parameter_help,
        "component_frame": "Rotate vector components by image direction or keep native image axes.",
    }
    output_help = {
        "image": "Float32 gradient magnitude.",
        "gradient": "Float32 signed vector response, ordered X, Y and, for volumes, Z.",
    }

    def _operator(self, sitk, gaussian):
        cls = sitk.GradientRecursiveGaussianImageFilter if gaussian else sitk.GradientImageFilter
        operator = cls()
        operator.SetUseImageDirection(self.parameters["component_frame"] == "physical")
        return operator

    def _responses(self, sitk, operator, image):
        check_allocation(image.GetSize(), image.GetDimension(), 4)
        vector = operator.Execute(image)
        return {"image": sitk.VectorMagnitude(vector), "gradient": vector}


class MedicalLaplacian(_MedicalDerivative):
    type_id, title = "sitk.laplacian", "Medical Laplacian"
    description = "Compute a signed Laplacian directly or after recursive Gaussian smoothing."
    output_help = {"image": "Signed Laplacian response or Laplacian of Gaussian."}

    def _operator(self, sitk, gaussian):
        cls = sitk.LaplacianRecursiveGaussianImageFilter if gaussian else sitk.LaplacianImageFilter
        return cls()
