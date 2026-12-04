"""Sobel, Scharr and Prewitt gradients on scalar calibrated voxel grids."""

import math

import numpy as np
from scipy.ndimage import binary_erosion

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .simpleitk_image import MedicalImage, image_metadata, set_information, sitk_module
from .skimage_histogram_match import _volume_array, _volume_selection
from .skimage_regions import INSTALL

_AXES = "xyz"


class VolumeGradient(Block):
    type_id, title = "skimage.gradient_volume", "Volume gradient (Sobel / Scharr / Prewitt)"
    category = block_type = "Image processing"
    subtype = "Edges"
    description = "Measure 3D edges along the source axes or combine their magnitude."
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (
        Port("response", "sitk"),
        Port("dx", "sitk", required=False),
        Port("dy", "sitk", required=False),
        Port("dz", "sitk", required=False),
        Port("info", "data"),
    )
    defaults = {
        "method": "sobel",
        "response": "magnitude",
        "magnitude_norm": "rms",
        "derivative_units": "native",
        "mode": "reflect",
        "cval": 0.0,
        "mask_mode": "output",
        "preserve_range": True,
        "output_depth": "auto",
    }
    parameter_choices = {
        "method": ("sobel", "scharr", "prewitt"),
        "response": ("magnitude", *_AXES),
        "magnitude_norm": ("rms", "euclidean"),
        "derivative_units": ("native", "physical"),
        "mode": ("reflect", "constant", "nearest", "mirror", "wrap"),
        "mask_mode": ("output", "valid_neighborhood"),
        "output_depth": ("auto", "float32", "float64"),
    }
    parameter_ranges = {"cval": NumericRange()}
    parameter_help = {
        "response": "Magnitude or a signed derivative along one source axis.",
        "magnitude_norm": "RMS follows native scikit-image. Euclidean is the length of XYZ.",
        "derivative_units": "Physical divides each signed response by twice its voxel spacing.",
        "mode": "Border handling for the native convolution.",
        "cval": "Constant border sample in the working intensity units.",
        "mask_mode": "Write within the mask or require every voxel of the 3×3×3 footprint.",
        "preserve_range": "Keep raw intensities. Off uses scikit-image integer normalization.",
        "output_depth": "Floating precision for signed responses. Auto follows the native type.",
    }
    input_help = {
        "image": "Scalar 3D SimpleITK image.",
        "mask": "Optional nonzero selection on the same source physical grid.",
    }
    output_help = {
        "response": "Chosen signed axis or magnitude on the source grid.",
        "dx": "Signed response along the source X axis. Expose this port to compute it.",
        "dy": "Signed response along the source Y axis. Expose this port to compute it.",
        "dz": "Signed response along the source Z axis. Expose this port to compute it.",
        "info": "Operator, response convention, computed axes and selected voxel count.",
    }
    payload_reference = "image"
    flow_primary = ("response",)
    parallel_safe = preview_safe = process_inputs_readonly = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_outputs = ["response", "info"]

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["preserve_range"]) is not bool:
            raise ValidationError("Preserve range must be on or off", "preserve_range")

    def process(self, inputs):
        p = self.parameters
        sitk = sitk_module()
        source, values = _volume_array(inputs["image"], sitk)
        selected = _volume_selection(inputs.get("mask"), source, sitk)
        if selected is not None and p["mask_mode"] == "valid_neighborhood":
            selected = binary_erosion(selected, structure=np.ones((3, 3, 3), dtype=bool))
        try:
            from skimage import filters
            from skimage.util import img_as_float
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc

        precision = p["output_depth"]
        dtype = (
            np.dtype(np.float32 if values.dtype == np.float32 else np.float64)
            if precision == "auto"
            else np.dtype(precision)
        )
        working = values if p["preserve_range"] else img_as_float(values)
        with np.errstate(over="ignore", invalid="ignore"):
            working = working.astype(dtype, copy=False)
        if not np.isfinite(working).all():
            raise ValidationError("Input intensities exceed the working precision")
        operation = getattr(filters, p["method"])
        choice = p["response"]
        exposed = {axis for axis in _AXES if f"d{axis}" in self.exposed_outputs}
        needed = set(_AXES) if choice == "magnitude" else exposed | {choice}
        magnitude = np.zeros(working.shape, dtype=dtype) if choice == "magnitude" else None
        norm = math.sqrt(3) if p["magnitude_norm"] == "rms" else 1.0
        spacing = source.GetSpacing()
        source_meta = image_metadata(source)

        def wrap(samples):
            native = sitk.GetImageFromArray(samples, isVector=False)
            set_information(native, source_meta)
            return MedicalImage(native, self.input_payloads["image"])

        components = {}
        for index, axis in enumerate(_AXES):
            if axis not in needed:
                continue
            response = operation(working, axis=2 - index, mode=p["mode"], cval=float(p["cval"]))
            with np.errstate(over="ignore", invalid="ignore"):
                if p["derivative_units"] == "physical":
                    response *= 0.5
                    response /= np.float64(spacing[index])
                if selected is not None:
                    response[~selected] = 0
                if not np.isfinite(response).all():
                    raise ValidationError(f"{axis.upper()} gradient exceeds the working precision")
                if magnitude is not None:
                    np.hypot(magnitude, response / norm, out=magnitude)
            if axis in exposed or axis == choice:
                components[axis] = wrap(response)
        if magnitude is not None and not np.isfinite(magnitude).all():
            raise ValidationError("Gradient magnitude exceeds the working precision")
        info = {
            "method": p["method"],
            "response": choice,
            "derivative_units": p["derivative_units"],
            "magnitude_norm": p["magnitude_norm"] if magnitude is not None else None,
            "computed_axes_xyz": [axis for axis in _AXES if axis in needed],
            "spacing_xyz": list(spacing),
            "mask_mode": p["mask_mode"],
            "border_mode": p["mode"],
            "cval": float(p["cval"]) if p["mode"] == "constant" else None,
            "output_depth": dtype.name,
            "preserve_range": p["preserve_range"],
            "selected_voxels": values.size if selected is None else int(np.count_nonzero(selected)),
        }
        return Result(
            {
                "response": wrap(magnitude) if magnitude is not None else components[choice],
                **{f"d{axis}": components[axis] if axis in exposed else NO_VALUE for axis in _AXES},
                "info": info,
            },
            message=f"{p['method'].title()} {choice} · {info['selected_voxels']:,} voxels",
        )
