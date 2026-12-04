"""Spatial phase cross-correlation with image-grid transforms."""

from math import prod

import numpy as np
from scipy.fft import next_fast_len

from .active_contours import _color_samples, _image_samples, _luminance
from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .selection import selection_mask
from .skimage_regions import INSTALL


def _prepare(inputs, side):
    image = inputs[side]
    values = _luminance(image, _color_samples(image, _image_samples(image)))
    named = {"image": image}
    for key in ("mask", "region"):
        if f"{side}_{key}" in inputs:
            named[key] = inputs[f"{side}_{key}"]
    mask = selection_mask(named, image)
    return values.astype(np.float64, copy=False), mask


def _has_textured_overlap(reference, moving, reference_mask, moving_mask, shift):
    ref_slices, mov_slices = [], []
    for ref_size, mov_size, delta in zip(
        reference.shape, moving.shape, np.rint(shift).astype(int), strict=True
    ):
        start, stop = max(0, delta), min(ref_size, mov_size + delta)
        if start >= stop:
            return False
        ref_slices.append(slice(start, stop))
        mov_slices.append(slice(start - delta, stop - delta))
    ref_slices, mov_slices = tuple(ref_slices), tuple(mov_slices)
    valid = reference_mask[ref_slices] & moving_mask[mov_slices]
    return (
        np.count_nonzero(valid) >= 2
        and np.ptp(reference[ref_slices][valid]) > 0
        and np.ptp(moving[mov_slices][valid]) > 0
    )


class PhaseCrossCorrelation(Block):
    type_id, title = "skimage.phase_cross_correlation", "Phase cross-correlation"
    category = block_type = "Inspection"
    subtype = "Registration"
    inputs = (
        Port("reference"),
        Port("moving"),
        Port("reference_mask", required=False, required_when_connected=True, visual_type="mask"),
        Port("moving_mask", required=False, required_when_connected=True, visual_type="mask"),
        Port(
            "reference_region",
            "data",
            required=False,
            required_when_connected=True,
            visual_type="region",
        ),
        Port(
            "moving_region",
            "data",
            required=False,
            required_when_connected=True,
            visual_type="region",
        ),
    )
    outputs = (
        Port("alignment_transform", "data", required=False),
        Port("shift", "data", required=False),
        Port("error", "number", required=False),
        Port("phase_difference", "number", required=False),
        Port("status", "text"),
    )
    payload_reference = "moving"
    process_inputs_readonly = parallel_safe = preview_safe = True
    defaults = {
        "upsample_factor": 20,
        "normalization": "phase",
        "disambiguate": False,
        "overlap_ratio": 0.3,
    }
    parameter_choices = {"normalization": ("phase", "none")}
    parameter_ranges = {
        "upsample_factor": NumericRange(1, 100, whole=True),
        "overlap_ratio": NumericRange(0, 1),
    }
    parameter_help = {
        "upsample_factor": "Unmasked refinement step is one divided by this factor, in pixels.",
        "normalization": "Use phase-only or unnormalized spectra for unmasked correlation.",
        "disambiguate": "Check spatial overlap to resolve wrapped unmasked translations.",
        "overlap_ratio": "Native minimum overlap ratio when using masks or regions.",
    }
    input_help = {
        "reference": "Destination grayscale or color intensity image.",
        "moving": "Image to align. Its ticket is carried by the shift and transform.",
        "reference_mask": "Valid pixels on the reference image grid.",
        "moving_mask": "Valid pixels on the moving image grid.",
        "reference_region": "Optional reference-grid region. Intersects a wired reference mask.",
        "moving_region": "Optional moving-grid region. Intersects a wired moving mask.",
    }

    @staticmethod
    def _unavailable(reason, message):
        return Result(
            {
                "alignment_transform": NO_VALUE,
                "shift": NO_VALUE,
                "error": NO_VALUE,
                "phase_difference": NO_VALUE,
                "status": reason,
            },
            passed=False,
            fail_reasons=[reason],
            message=message,
        )

    def process(self, inputs):
        reference, reference_mask = _prepare(inputs, "reference")
        moving, moving_mask = _prepare(inputs, "moving")
        masked = reference_mask is not None or moving_mask is not None
        if not masked and reference.shape != moving.shape:
            raise ValidationError("Unmasked phase correlation requires matching image dimensions")
        options = {}
        p = self.parameters
        if masked:
            fft_size = prod(
                next_fast_len(a + b - 1) for a, b in zip(reference.shape, moving.shape, strict=True)
            )
            if fft_size > 4_194_304:
                raise ValidationError("The masked FFT grid exceeds 4,194,304 samples")
            reference_mask = (
                np.ones(reference.shape, dtype=bool)
                if reference_mask is None
                else reference_mask != 0
            )
            moving_mask = (
                np.ones(moving.shape, dtype=bool) if moving_mask is None else moving_mask != 0
            )
            options.update(
                reference_mask=reference_mask,
                moving_mask=moving_mask,
                overlap_ratio=float(p["overlap_ratio"]),
            )
            signals = reference[reference_mask], moving[moving_mask]
        else:
            options.update(
                upsample_factor=int(p["upsample_factor"]),
                disambiguate=p["disambiguate"],
                normalization="phase" if p["normalization"] == "phase" else None,
            )
            signals = reference, moving
        if any(signal.size < 2 or np.ptp(signal) == 0 for signal in signals):
            return self._unavailable(
                "phase_insufficient_texture", "Both selected images need intensity variation"
            )
        try:
            from skimage.registration import phase_cross_correlation
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        shift, error, phase = phase_cross_correlation(reference, moving, **options)
        if masked:
            # Native unequal-size masked shifts align centered grids. Warp uses pixel origins.
            shift = shift - (np.asarray(moving.shape) - reference.shape) / 2
        if not np.isfinite(shift).all() or (not masked and not np.isfinite([error, phase]).all()):
            return self._unavailable(
                "phase_unavailable", "Native phase correlation returned no finite alignment"
            )
        if masked and not _has_textured_overlap(
            reference, moving, reference_mask, moving_mask, shift
        ):
            return self._unavailable(
                "phase_no_supported_overlap", "Returned translation has no textured mask overlap"
            )
        dy, dx = map(float, shift)
        message = f"Moving to reference: X {dx:.4g}, Y {dy:.4g} px"
        transform = {
            "model": "image_affine_v1",
            "source_to_target": [[1, 0, dx], [0, 1, dy], [0, 0, 1]],
            "source_spatial": self.input_payloads["moving"]["spatial"],
            "target_spatial": self.input_payloads["reference"]["spatial"],
        }
        result = Result(
            {
                "alignment_transform": transform,
                "shift": {"x": dx, "y": dy, "direction": "moving to reference", "units": "pixels"},
                "error": NO_VALUE if masked else float(error),
                "phase_difference": NO_VALUE if masked else float(phase),
                "status": "masked" if masked else "ok",
            },
            message=message,
        )
        if self.generate_graphics:
            label = graphic_object("text", ((8, 22),), (60, 220, 140), text=message)
            result.drawings["alignment shift"] = GraphicDrawing((label,), source="moving")
        return result
