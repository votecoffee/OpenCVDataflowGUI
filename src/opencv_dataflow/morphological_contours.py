"""Native morphological active contours for images and scalar calibrated volumes."""

import math
from abc import ABC, abstractmethod
from itertools import cycle
from types import FunctionType

import numpy as np

from .active_contours import (
    _REGION,
    _boundary_drawing,
    _check_initializer,
    _color_samples,
    _image_samples,
    _luminance,
)
from .core import Block, Port, Result
from .images import ImageArray
from .parameter_validation import NumericRange, ValidationError
from .selection import selection_mask
from .simpleitk_image import MedicalImage, require_medical, same_geometry, sitk_module
from .skimage_labels import _segmentation_module
from .tickets import ticket_key

_MASK = Port("mask", required=False, visual_type="mask", required_when_connected=True)
_VOLUME_PORTS = (
    Port("image", "sitk"),
    Port("mask", "sitk", required=False, required_when_connected=True),
)
_VOLUME_ALIGNMENT = ("same_ticket", "physical_grid")
_VOLUME_ALIGNMENT_HELP = (
    "The mask and edge indicator always need the same physical grid as the image. "
    "Physical grid permits independently loaded inputs with different tickets."
)


def _run_native(solver, samples, *, num_iter, init_level_set, smoothing, **options):
    if smoothing and isinstance(solver, FunctionType) and "_curvop" in solver.__code__.co_names:
        # scikit-image 0.26 alternates SIoIS and ISoSI via a module-global iterator.
        # Give the native function a fresh cycle without altering its module or callers.
        namespace = solver.__globals__.copy()
        sup_inf, inf_sup = namespace["sup_inf"], namespace["inf_sup"]
        kernels = cycle((lambda u: sup_inf(inf_sup(u)), lambda u: inf_sup(sup_inf(u))))

        def smooth(mask):
            return next(kernels)(mask)

        namespace["_curvop"] = smooth
        solver = FunctionType(solver.__code__, namespace, solver.__name__, solver.__defaults__)
    return solver(samples, num_iter, init_level_set, smoothing, **options)


def _volume(value):
    native = require_medical(value)
    if (
        native.GetDimension() != 3
        or native.GetNumberOfComponentsPerPixel() != 1
        or "vector" in native.GetPixelIDTypeAsString().lower()
    ):
        raise ValidationError("Morphological contours require scalar 3D SimpleITK images")
    return native


def _intensity_values(samples):
    values = samples.astype(np.float64, copy=True)
    if samples.dtype.kind in "iu":
        values /= np.iinfo(samples.dtype).max
        if samples.dtype.kind == "i":
            np.maximum(values, -1.0, out=values)
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 1e12:
        raise ValidationError("Intensity values must be finite and within ±1e12")
    return values


class _MorphologicalContour(Block, ABC):
    category = block_type = "Image processing"
    subtype = "Segmentation"
    payload_reference = "image"
    parallel_safe = preview_safe = process_inputs_readonly = True
    volume = False
    inputs = (Port("image"), _MASK, _REGION)
    outputs = (Port("image"), Port("mask", visual_type="mask"), Port("info", "data"))
    defaults = {
        "iterations": 30,
        "smoothing": 1,
        "initializer": "disk",
        "seed_alignment": "same_frame",
    }
    parameter_choices = {
        "initializer": ("disk", "checkerboard"),
        "seed_alignment": ("same_frame", "pixel_grid"),
    }
    parameter_ranges = {
        "iterations": NumericRange(1, 500, whole=True),
        "smoothing": NumericRange(0, 8, whole=True),
    }
    parameter_help = {
        "iterations": "Number of evolution steps.",
        "smoothing": "Number of morphological smoothing operations per step.",
        "initializer": "Built-in shape when no mask or region is wired. Disk is a ball in 3D.",
        "seed_alignment": "Pixel grid accepts a separately loaded, pixel-aligned mask or "
        "edge indicator. A region always uses the image coordinate frame.",
    }
    input_help = {
        "image": "Gray or RGB/BGR(A) intensity image. Color uses luminance without alpha.",
        "mask": "Initial interior as a uint8 mask. Intersects a wired region.",
        "region": "Editable initial interior. The boundary can move outside the seed.",
    }

    def _aligned_volume(self, inputs, name):
        source, operand = _volume(inputs["image"]), _volume(inputs[name])
        if not same_geometry(source, operand):
            raise ValidationError(
                f"{name.capitalize().replace('_', ' ')} needs the image physical grid"
            )
        if self.parameters["seed_alignment"] == "same_ticket":
            first = self.input_payloads["image"].get("ticket")
            second = self.input_payloads[name].get("ticket")
            if first is not None and second is not None and ticket_key(first) != ticket_key(second):
                raise ValidationError(
                    f"{name.capitalize().replace('_', ' ')} has a different ticket"
                )
        return sitk_module().GetArrayViewFromImage(operand)

    def _seed(self, inputs, shape, segmentation):
        if self.volume:
            seed = None
            if "mask" in inputs:
                seed = self._aligned_volume(inputs, "mask")
                if seed.dtype.kind not in "iu" or int(seed.min()) < 0:
                    raise ValidationError("A volume mask must use nonnegative integer voxels")
        else:
            pixel_grid = self.parameters["seed_alignment"] == "pixel_grid"
            for name in ("mask", "region"):
                if name in inputs:
                    _check_initializer(self, inputs, name, pixel_grid=pixel_grid and name == "mask")
            seed = selection_mask(inputs, inputs["image"], match_mask_frame=not pixel_grid)
        if seed is not None:
            inside = seed != 0
        elif self.parameters["initializer"] == "disk":
            inside = segmentation.disk_level_set(shape).astype(bool)
        else:
            inside = segmentation.checkerboard_level_set(shape).astype(bool)
        if not inside.any() or inside.all():
            raise ValidationError("Initial mask needs both inside and outside samples")
        return inside

    @abstractmethod
    def _evolve(self, segmentation, samples, inputs, native_options):
        """Return the refined binary grid and optional data outputs."""

    def process(self, inputs):
        source = inputs["image"]
        native = _volume(source) if self.volume else None
        shape = tuple(reversed(native.GetSize())) if self.volume else source.shape[:2]
        p = self.parameters
        iterations, smoothing = int(p["iterations"]), int(p["smoothing"])
        size = math.prod(shape)
        limit, max_size, max_axis = (
            (75_000_000, 1_000_000, 1024) if self.volume else (120_000_000, 2_100_000, 8192)
        )
        if min(shape) < 3 or max(shape) > max_axis or size > max_size:
            raise ValidationError(f"Use grid axes of 3–{max_axis} and at most {max_size:,} samples")
        # The 3D curvature operators apply more structuring elements than the 2D ones.
        cost = size * iterations * (1 + smoothing * (9 if self.volume else 4))
        if cost > limit:
            raise ValidationError(
                "Reduce grid size, iterations, or smoothing to fit the work limit"
            )

        segmentation = _segmentation_module()
        if self.volume:
            sitk = sitk_module()
            samples = _intensity_values(sitk.GetArrayViewFromImage(native))

            def wrap(array):
                output = sitk.GetImageFromArray(array)
                output.CopyInformation(native)
                return MedicalImage(output, self.input_payloads["image"].copy())
        else:
            planes = _color_samples(source, _image_samples(source))
            samples = _luminance(source, _intensity_values(planes))

            def wrap(array):
                return ImageArray(array, "gray")

        initial = self._seed(inputs, shape, segmentation)
        native_options = {"num_iter": iterations, "init_level_set": initial, "smoothing": smoothing}
        refined, extras = self._evolve(segmentation, samples, inputs, native_options)
        mask = np.asarray(refined, dtype=np.uint8)
        count = int(np.count_nonzero(mask))
        info = {
            "iterations": iterations,
            "initial_foreground": int(np.count_nonzero(initial)),
            "foreground": count,
            "sample_units": "voxels" if self.volume else "pixels",
        }
        if not self.volume:
            mask *= 255
        outputs = {"image": source, "mask": wrap(mask), "info": info}
        if "edge_indicator" in extras:
            outputs["edge_indicator"] = wrap(extras["edge_indicator"])
            info["threshold"] = extras["threshold"]
        drawings = (
            {"boundary": _boundary_drawing(mask)}
            if self.generate_graphics and not self.volume
            else {}
        )
        return Result(
            outputs,
            drawings=drawings,
            message=f"{count} foreground {info['sample_units']} after {iterations} steps",
        )


class MorphologicalChanVese(_MorphologicalContour):
    type_id, title = "skimage.morphological_chan_vese", "Morphological Chan–Vese"
    defaults = {**_MorphologicalContour.defaults, "lambda1": 1.0, "lambda2": 1.0}
    parameter_ranges = {
        **_MorphologicalContour.parameter_ranges,
        "lambda1": NumericRange(0, 1000),
        "lambda2": NumericRange(0, 1000),
    }
    parameter_help = {
        **_MorphologicalContour.parameter_help,
        "lambda1": "Fit weight for intensities inside the contour.",
        "lambda2": "Fit weight for intensities outside the contour.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not (p["lambda1"] or p["lambda2"]):
            raise ValidationError(
                "At least one region weight must be positive", "lambda1", "lambda2"
            )

    def _evolve(self, segmentation, samples, inputs, native_options):
        p = self.parameters
        mask = _run_native(
            segmentation.morphological_chan_vese,
            samples,
            **native_options,
            lambda1=p["lambda1"],
            lambda2=p["lambda2"],
        )
        return mask, {}


class MorphologicalGeodesic(_MorphologicalContour):
    type_id = "skimage.morphological_geodesic_active_contour"
    title = "Morphological geodesic active contour"
    inputs = (
        *_MorphologicalContour.inputs,
        Port("edge_indicator", required=False, required_when_connected=True),
    )
    outputs = (*_MorphologicalContour.outputs, Port("edge_indicator"))
    defaults = {
        **_MorphologicalContour.defaults,
        "alpha": 100.0,
        "sigma": 5.0,
        "threshold_mode": "auto",
        "threshold": 0.5,
        "balloon": 0.0,
    }
    parameter_choices = {
        **_MorphologicalContour.parameter_choices,
        "threshold_mode": ("auto", "manual"),
    }
    parameter_ranges = {
        **_MorphologicalContour.parameter_ranges,
        "alpha": NumericRange(1e-6, 1e6),
        "sigma": NumericRange(0.1, 32.0),
        "threshold": NumericRange(0.0, 1.0),
        "balloon": NumericRange(-100, 100),
    }
    parameter_help = {
        **_MorphologicalContour.parameter_help,
        "alpha": "Strength of edge suppression in the generated indicator.",
        "sigma": "Gaussian derivative scale in pixels or voxels. Ignored with a wired indicator.",
        "threshold_mode": "Auto uses the 40th percentile of the edge indicator.",
        "threshold": "Manual balloon threshold, before scaling by the balloon magnitude.",
        "balloon": "Positive expands, negative shrinks, and zero disables the balloon term.",
    }
    input_help = {
        **_MorphologicalContour.input_help,
        "edge_indicator": "Optional aligned grayscale indicator. Values near zero identify "
        "edges and values near one identify flat areas. Otherwise computed from the image.",
    }

    def _evolve(self, segmentation, samples, inputs, native_options):
        p = self.parameters
        if "edge_indicator" not in inputs:
            indicator = segmentation.inverse_gaussian_gradient(
                samples, alpha=p["alpha"], sigma=p["sigma"]
            )
        else:
            if self.volume:
                plane = self._aligned_volume(inputs, "edge_indicator")
            else:
                _check_initializer(
                    self, inputs, "edge_indicator", pixel_grid=p["seed_alignment"] == "pixel_grid"
                )
                plane = _image_samples(inputs["edge_indicator"])
                if plane.shape != samples.shape:
                    raise ValidationError("Edge indicator needs an aligned grayscale image")
            indicator = _intensity_values(plane)
            if indicator.min() < 0 or indicator.max() > 1:
                raise ValidationError("Edge indicator values must lie in [0, 1]")
        threshold = (
            float(np.percentile(indicator, 40)) if p["threshold_mode"] == "auto" else p["threshold"]
        )
        mask = _run_native(
            segmentation.morphological_geodesic_active_contour,
            indicator,
            **native_options,
            threshold=threshold,
            balloon=p["balloon"],
        )
        return mask, {"edge_indicator": indicator, "threshold": threshold}


class MorphologicalChanVeseVolume(MorphologicalChanVese):
    type_id, title = "skimage.morphological_chan_vese_volume", "Morphological Chan–Vese volume"
    volume = True
    inputs = _VOLUME_PORTS
    outputs = (Port("image", "sitk"), Port("mask", "sitk"), Port("info", "data"))
    defaults = {**MorphologicalChanVese.defaults, "seed_alignment": "same_ticket"}
    parameter_choices = {
        **MorphologicalChanVese.parameter_choices,
        "seed_alignment": _VOLUME_ALIGNMENT,
    }
    parameter_help = {
        **MorphologicalChanVese.parameter_help,
        "seed_alignment": _VOLUME_ALIGNMENT_HELP,
    }
    input_help = {
        "image": "Scalar 3D SimpleITK intensity image.",
        "mask": "Optional positive integer voxels for the initial interior on the same grid.",
    }


class MorphologicalGeodesicVolume(MorphologicalGeodesic):
    type_id = "skimage.morphological_geodesic_active_contour_volume"
    title = "Morphological geodesic active contour volume"
    volume = True
    inputs = (
        *_VOLUME_PORTS,
        Port("edge_indicator", "sitk", required=False, required_when_connected=True),
    )
    outputs = (*MorphologicalChanVeseVolume.outputs, Port("edge_indicator", "sitk"))
    defaults = {**MorphologicalGeodesic.defaults, "seed_alignment": "same_ticket"}
    parameter_choices = {
        **MorphologicalGeodesic.parameter_choices,
        "seed_alignment": _VOLUME_ALIGNMENT,
    }
    parameter_help = {
        **MorphologicalGeodesic.parameter_help,
        "seed_alignment": _VOLUME_ALIGNMENT_HELP,
    }
    input_help = {
        **MorphologicalChanVeseVolume.input_help,
        "edge_indicator": "Optional scalar 3D edge indicator on the same physical grid.",
    }
