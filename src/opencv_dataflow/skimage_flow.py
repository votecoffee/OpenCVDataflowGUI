"""Native scikit-image optical flow on paired image and volume grids."""

import copy

import numpy as np

from .active_contours import _color_samples, _image_samples, _luminance
from .core import Block, Port, Result
from .flow_files import MODEL, StoredFlow, endpoint, field_hash, preview
from .images import ImageArray
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .selection import selection_mask
from .simpleitk_image import MedicalImage, geometry, require_medical, same_geometry, sitk_module
from .skimage_regions import INSTALL

_TV_DEFAULTS = {"attachment": 15.0, "tightness": 0.3, "num_iter": 10, "tol": 1e-4}
_TV_RANGES = {
    "attachment": NumericRange(1e-6, 1000),
    "tightness": NumericRange(1e-6, 10),
    "num_iter": NumericRange(1, 100, whole=True),
    "tol": NumericRange(0, 1),
}
_ILK_DEFAULTS = {"radius": 7, "gaussian": False}
_ILK_RANGES = {"radius": NumericRange(1, 32, whole=True)}
_SOLVER_HELP = {
    "attachment": "Weight of the TV-L1 data term relative to total variation.",
    "tightness": "Coupling strength between the flow and auxiliary estimates.",
    "num_iter": "TV-L1 fixed-point iterations per warp at each pyramid level.",
    "tol": "TV-L1 stopping tolerance for changes in the flow estimate.",
    "radius": "iLK integration window radius in pixels or voxels.",
    "gaussian": "Use Gaussian rather than uniform iLK neighborhood weighting.",
}


def _scikit():
    try:
        from skimage import registration, util
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    return registration, util


class _ScikitFlow(Block):
    category = block_type = "Inspection"
    subtype = "Registration"
    payload_reference = "reference"
    process_inputs_readonly = parallel_safe = preview_safe = True
    defaults = {"num_warp": 5, "prefilter": False, "precision": "float32"}
    parameter_choices = {"precision": ("float32", "float64")}
    parameter_ranges = {"num_warp": NumericRange(1, 30, whole=True)}
    parameter_help = {
        **_SOLVER_HELP,
        "num_warp": "Moving-image warps at each native pyramid level.",
        "prefilter": "Median-filter the native flow before each warp.",
        "precision": "Floating-point working and output depth.",
    }

    def _solve(self, reference, moving, registration, method):
        p = self.parameters
        tv = method == "tvl1"
        warps = int(p["num_warp"])
        passes = int(p["num_iter"]) if tv else int(p["radius"]) if p["gaussian"] else 1
        if reference.size * warps * passes > 120_000_000:
            raise ValidationError(
                "Optical-flow work limit exceeded. Crop the data or reduce iterations."
            )
        if tv:
            solver = registration.optical_flow_tvl1
            options = {
                "attachment": float(p["attachment"]),
                "tightness": float(p["tightness"]),
                "num_iter": int(p["num_iter"]),
                "tol": float(p["tol"]),
            }
        else:
            solver = registration.optical_flow_ilk
            options = {"radius": int(p["radius"]), "gaussian": p["gaussian"]}
        result = solver(
            reference,
            moving,
            num_warp=warps,
            prefilter=p["prefilter"],
            dtype=np.dtype(p["precision"]).type,
            **options,
        )
        if result.shape != (reference.ndim, *reference.shape) or not np.isfinite(result).all():
            raise ValidationError("Native optical flow returned invalid displacement vectors")
        return np.ascontiguousarray(np.moveaxis(result[::-1], 0, -1))


class _ImageFlow(_ScikitFlow):
    method: str
    inputs = (
        Port("reference"),
        Port("moving"),
        Port("mask", required=False, required_when_connected=True, visual_type="mask"),
        Port("region", "data", required=False, required_when_connected=True, visual_type="region"),
    )
    outputs = (
        Port("flow", "any"),
        Port("support", visual_type="mask"),
        Port("magnitude"),
        Port("visualization", required=False),
        Port("info", "data"),
    )
    defaults = {
        **_ScikitFlow.defaults,
        "warp_direction": "target_to_source",
        "visual_max_motion": 10.0,
    }
    parameter_choices = {
        **_ScikitFlow.parameter_choices,
        "warp_direction": ("target_to_source", "source_to_target"),
    }
    parameter_ranges = {
        **_ScikitFlow.parameter_ranges,
        "visual_max_motion": NumericRange(0.001, 1e9),
    }
    parameter_help = {
        **_ScikitFlow.parameter_help,
        "warp_direction": "Declare pull or forward warp roles. Vectors map reference to moving.",
        "visual_max_motion": "Motion magnitude in pixels mapped to full preview brightness.",
    }
    input_help = {
        "reference": "Reference image that indexes the displacement vectors.",
        "moving": "Same-size image sampled at reference position plus displacement.",
        "mask": "Limit output support on the reference grid after the full image solve.",
        "region": "Limit output support to the region and any wired mask on the reference grid.",
    }
    output_help = {"flow": "H×W×2 X/Y displacements in local pixels, indexed by the reference."}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_outputs.remove("visualization")

    def process(self, inputs):
        reference, moving = inputs["reference"], inputs["moving"]
        if reference.shape[:2] != moving.shape[:2]:
            raise ValidationError("Reference and moving images must have matching dimensions")
        registration, util = _scikit()
        gray = []
        for image in (reference, moving):
            samples = _color_samples(image, _image_samples(image))
            gray.append(
                samples if samples.ndim == 2 else _luminance(image, util.img_as_float(samples))
            )
        selected = selection_mask({**inputs, "image": reference}, reference)
        vectors = self._solve(*gray, registration, self.method)
        height, width = reference.shape[:2]
        x = vectors[..., 0] + np.arange(width, dtype=vectors.dtype)
        y = vectors[..., 1] + np.arange(height, dtype=vectors.dtype)[:, None]
        supported = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
        if selected is not None:
            supported &= selected != 0
            vectors[selected == 0] = np.nan

        direction = self.parameters["warp_direction"]
        reference_context = self.input_payloads["reference"]
        moving_context = self.input_payloads["moving"]
        context = copy.deepcopy(reference_context)
        context.pop("alpha_representation", None)
        pair = (
            (reference, reference_context, moving, moving_context)
            if direction == "source_to_target"
            else (moving, moving_context, reference, reference_context)
        )
        context["flow_association"] = {
            "model": MODEL,
            "direction": direction,
            "shape": list(vectors.shape),
            "sha256": field_hash(vectors),
            "source": endpoint(pair[0], pair[1]),
            "target": endpoint(pair[2], pair[3]),
        }
        magnitude = np.hypot(vectors[..., 0], vectors[..., 1])
        view = NO_VALUE
        if self.generate_graphics or "visualization" in self.exposed_outputs:
            view = preview(
                vectors.astype(np.float32, copy=False), float(self.parameters["visual_max_motion"])
            )
        count = int(np.count_nonzero(supported))
        info = {
            "direction": "reference_to_moving",
            "vector_order": ["dx", "dy"],
            "units": "pixels",
            "supported_pixels": count,
            "reference_spatial": reference_context["spatial"],
            "moving_spatial": moving_context["spatial"],
        }
        return Result(
            {
                "flow": StoredFlow(vectors, context),
                "magnitude": ImageArray(magnitude, "gray"),
                "support": ImageArray(supported.astype(np.uint8) * 255, "gray"),
                "visualization": view,
                "info": info,
            },
            payloads={"flow": context},
            graphics={"Flow field": view} if view is not NO_VALUE else {},
            message=f"{count:,} supported reference pixels",
        )


class TVL1Flow(_ImageFlow):
    type_id, title, method = (
        "skimage.optical_flow_tvl1",
        "TV-L1 optical flow (scikit-image)",
        "tvl1",
    )
    defaults = {**_ImageFlow.defaults, **_TV_DEFAULTS}
    parameter_ranges = {**_ImageFlow.parameter_ranges, **_TV_RANGES}


class IterativeLKFlow(_ImageFlow):
    type_id, title, method = "skimage.optical_flow_ilk", "Iterative Lucas–Kanade flow", "ilk"
    defaults = {**_ImageFlow.defaults, **_ILK_DEFAULTS, "num_warp": 10}
    parameter_ranges = {**_ImageFlow.parameter_ranges, **_ILK_RANGES}


def _volume(value):
    image = require_medical(value)
    if (
        image.GetDimension() != 3
        or image.GetNumberOfComponentsPerPixel() != 1
        or "vector" in image.GetPixelIDTypeAsString().lower()
        or min(image.GetSize()) < 3
        or np.prod(image.GetSize(), dtype=np.int64) > 250_000
    ):
        raise ValidationError(
            "Use scalar 3D images with axes of 3 or more and up to 250,000 voxels"
        )
    return image


class VolumeFlow(_ScikitFlow):
    type_id, title = "skimage.optical_flow_volume", "Optical flow on volumes"
    inputs = (
        Port("reference", "sitk"),
        Port("moving", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("flow", "sitk"), Port("support", "sitk"), Port("info", "data"))
    defaults = {
        **_ScikitFlow.defaults,
        **_TV_DEFAULTS,
        **_ILK_DEFAULTS,
        "method": "tvl1",
        "vector_units": "physical",
    }
    parameter_choices = {
        **_ScikitFlow.parameter_choices,
        "method": ("tvl1", "ilk"),
        "vector_units": ("voxels", "physical"),
    }
    parameter_ranges = {**_ScikitFlow.parameter_ranges, **_TV_RANGES, **_ILK_RANGES}
    parameter_help = {
        **_ScikitFlow.parameter_help,
        "vector_units": "XYZ voxel or physical displacement using spacing and direction.",
    }
    input_help = {
        "reference": "Scalar 3D source grid.",
        "moving": "Scalar 3D image on the same physical grid.",
        "mask": "Optional scalar reference-grid output selection.",
    }

    def process(self, inputs):
        reference, moving = (_volume(inputs[key]) for key in ("reference", "moving"))
        if not same_geometry(reference, moving):
            raise ValidationError("Reference and moving volumes must use the same physical grid")
        sitk = sitk_module()
        registration, _ = _scikit()
        dtype = np.dtype(self.parameters["precision"])
        samples = [sitk.GetArrayViewFromImage(value) for value in (reference, moving)]
        if any(
            not np.isfinite(a).all() or np.max(np.abs(a.astype(np.float64))) > 1e12 for a in samples
        ):
            raise ValidationError("Volume samples must be finite and within ±1e12")
        selected = None
        if "mask" in inputs:
            mask = _volume(inputs["mask"])
            if not same_geometry(reference, mask):
                raise ValidationError("The volume mask must share the reference grid")
            values = sitk.GetArrayViewFromImage(mask)
            if not np.isfinite(values).all():
                raise ValidationError("The volume mask must be finite")
            selected = values != 0
        vectors = self._solve(*samples, registration, self.parameters["method"])
        support = np.ones(vectors.shape[:-1], dtype=bool) if selected is None else selected.copy()
        for axis, size in enumerate(reference.GetSize()):
            shape = [1, 1, 1]
            shape[2 - axis] = size
            donor = vectors[..., axis] + np.arange(size, dtype=vectors.dtype).reshape(shape)
            support &= (donor >= 0) & (donor <= size - 1)
        units = self.parameters["vector_units"]
        if units == "physical":
            direction = np.asarray(reference.GetDirection()).reshape(3, 3)
            with np.errstate(over="ignore", invalid="ignore"):
                vectors = (vectors @ (direction * reference.GetSpacing()).T).astype(dtype)
        if not np.isfinite(vectors).all():
            raise ValidationError("Physical displacement exceeds the working range")
        if selected is not None:
            vectors[~selected] = 0
        flow = sitk.GetImageFromArray(vectors, isVector=True)
        mask = sitk.GetImageFromArray(support.astype(np.uint8) * 255)
        for value in (flow, mask):
            value.CopyInformation(reference)
        info = {
            "direction": "reference_to_moving",
            "vector_order": ["dx", "dy", "dz"],
            "units": units,
            "grid": geometry(reference),
            "supported_voxels": int(support.sum()),
        }
        return Result(
            {
                "flow": MedicalImage(flow),
                "support": MedicalImage(mask),
                "info": info,
            }
        )
