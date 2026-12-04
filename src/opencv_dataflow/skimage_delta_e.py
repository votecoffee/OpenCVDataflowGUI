"""Native CIE color distances on a sample grid with selectable inspection limits."""

import cv2
import numpy as np

from .color_measurement import image_lab, lab_value
from .core import Block, Port, Result
from .images import ImageArray
from .parameter_validation import NumericRange, ValidationError
from .payloads import require_same_frame
from .selection import selection_mask
from .skimage_regions import INSTALL

_MAX_PIXELS = 4_194_304
_BATCH_SIZE = 65_536
_CIE94_PRESETS = {"graphic_arts": (1.0, 0.045, 0.015), "textiles": (2.0, 0.048, 0.014)}


def _weights(p):
    metric = p["metric"]
    if metric == "cie76":
        return {}
    weights = {
        "kL": float(p["lightness_weight"]),
        "kC": float(p["chroma_weight"]),
        "kH": float(p["hue_weight"]),
    }
    if metric == "ciede94":
        preset = p["ciede94_preset"]
        if preset == "custom":
            weights.update(k1=float(p["ciede94_k1"]), k2=float(p["ciede94_k2"]))
        else:
            weights["kL"], weights["k1"], weights["k2"] = _CIE94_PRESETS[preset]
    return weights


def _difference_map(sample, reference, selection, metric, weights):
    try:
        from skimage import color
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc

    compare = getattr(color, f"deltaE_{metric}")
    # Match the input ranks for native CIEDE2000 when using a reference swatch.
    references = np.broadcast_to(reference, sample.shape).reshape(-1, 3)
    samples = sample.reshape(-1, 3)
    distances = np.zeros(len(samples), dtype=np.float64)
    active = selection.ravel() if selection is not None else None
    for start in range(0, distances.size, _BATCH_SIZE):
        window = slice(start, start + _BATCH_SIZE)
        ref, values, output = references[window], samples[window], distances[window]
        if active is None:
            output[:] = compare(ref, values, **weights)
        elif (keep := active[window]).any():
            output[keep] = compare(ref[keep], values[keep], **weights)
    if not np.isfinite(distances).all():
        raise ValidationError("The color comparison returned nonfinite Delta E values")
    return distances.reshape(sample.shape[:2])


class SkimageDeltaE(Block):
    type_id, title = "skimage.delta_e", "Lab color difference map"
    category = block_type = "Inspection"
    subtype = "Color"
    description = "Compare a sample to an aligned image or Lab swatch using CIE color distance."
    inputs = (
        Port("image"),
        Port("reference", required=False, required_when_connected=True),
        Port("reference_lab", "data", required=False, required_when_connected=True),
        Port("mask", required=False, visual_type="mask", required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("map"),
        Port("over_limit_mask", visual_type="mask"),
        Port("maximum", "number"),
        Port("statistics", "data"),
    )
    defaults = {
        "metric": "ciede2000",
        "reference_lab": [50.0, 0.0, 0.0],
        "alignment": "same_frame",
        "ciede94_preset": "graphic_arts",
        "lightness_weight": 1.0,
        "chroma_weight": 1.0,
        "hue_weight": 1.0,
        "ciede94_k1": 0.045,
        "ciede94_k2": 0.015,
        "maximum_delta_e": 2.0,
        "check_threshold": False,
        "maximum_failed_fraction": 0.0,
    }
    parameter_choices = {
        "metric": ("cie76", "ciede94", "ciede2000"),
        "alignment": ("same_frame", "pixel_grid"),
        "ciede94_preset": (*_CIE94_PRESETS, "custom"),
    }
    parameter_ranges = {
        "lightness_weight": NumericRange(1e-6, 100),
        "chroma_weight": NumericRange(1e-6, 100),
        "hue_weight": NumericRange(1e-6, 100),
        "ciede94_k1": NumericRange(0, 10),
        "ciede94_k2": NumericRange(0, 10),
        "maximum_delta_e": NumericRange(0),
        "maximum_failed_fraction": NumericRange(0, 1),
    }
    parameter_help = {
        "reference_lab": "Use [L, a, b] when no reference is wired. L ranges from 0 to 100.",
        "alignment": "Pixel grid aligns equal-size reference images and masks by index.",
        "ciede94_preset": "Graphic Arts and Textiles set kL, k1 and k2. Custom uses your values.",
        "lightness_weight": "kL divisor for CIEDE2000 and custom CIE94.",
        "chroma_weight": "kC divisor for CIE94 and CIEDE2000.",
        "hue_weight": "kH divisor for CIE94 and CIEDE2000.",
        "ciede94_k1": "Custom CIE94 coefficient for chroma scaling.",
        "ciede94_k2": "Custom CIE94 coefficient for hue scaling.",
        "maximum_delta_e": "Pixels above this Delta E are marked in the over-limit mask.",
        "check_threshold": "Use the permitted fraction of over-limit pixels to judge the result.",
        "maximum_failed_fraction": "Allowed fraction of selected pixels above the Delta E limit.",
    }
    input_help = {
        "image": "Sample image in Lab, gray or a supported OpenCV color encoding.",
        "reference": "Reference image on an aligned sample grid. CIE94 uses this color first.",
        "reference_lab": "Optional [L, a, b] swatch. Wire either this or the reference image.",
        "mask": "Optional uint8 sample mask.",
        "region": "Optional region in sample coordinates.",
    }
    output_help = {
        "map": "Full-size float64 Delta E map. Outside the selected region, values are zero.",
        "over_limit_mask": "Binary mask of selected pixels strictly above the configured limit.",
        "maximum": "Largest Delta E within the selected region.",
        "statistics": "Mean and maximum Delta E, tolerance counts and applied factors.",
    }
    payload_reference = "image"
    flow_primary = ("map",)
    parallel_safe = preview_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        try:
            lab_value(p["reference_lab"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValidationError(str(exc), "reference_lab") from exc

    def process(self, inputs):
        source, p = inputs["image"], self.parameters
        height, width = source.shape[:2]
        if not height or not width or max(height, width) > 16_384 or height * width > _MAX_PIXELS:
            raise ValidationError(f"Use up to {_MAX_PIXELS:,} sample pixels and 16,384 per axis")
        same_frame = p["alignment"] == "same_frame"
        if "reference" in inputs:
            if "reference_lab" in inputs:
                raise ValidationError("Wire one reference, either an image or a Lab swatch")
            reference_image = inputs["reference"]
            if reference_image.shape[:2] != (height, width):
                raise ValidationError("Sample and reference images need identical width and height")
            if same_frame:
                require_same_frame(
                    (source, reference_image), message="Reference uses a different coordinate frame"
                )
            reference = image_lab(reference_image)
            reference_kind = "image"
        else:
            reference = lab_value(inputs.get("reference_lab", p["reference_lab"]))
            reference_kind = "lab_swatch"
        mask = selection_mask(inputs, source, match_mask_frame=same_frame)
        active = mask != 0 if mask is not None else None
        count = height * width if active is None else int(np.count_nonzero(active))
        if not count:
            raise ValidationError("Color comparison requires at least one selected pixel")

        metric, weights = p["metric"], _weights(p)
        distances = _difference_map(image_lab(source), reference, active, metric, weights)
        maximum = float(distances.max())
        limit = float(p["maximum_delta_e"])
        defects = distances > limit
        failed_count = int(np.count_nonzero(defects))
        failed_fraction = failed_count / count
        allowed = float(p["maximum_failed_fraction"])
        passed = not p["check_threshold"] or failed_fraction <= allowed
        statistics = {
            "metric": metric,
            "weights": weights,
            "reference_kind": reference_kind,
            "selected_pixels": count,
            "over_limit_pixels": failed_count,
            "over_limit_fraction": failed_fraction,
            "maximum_delta_e": limit,
            "maximum_failed_fraction": allowed,
            "mean": float(distances.sum() / count),
            "maximum": maximum,
        }
        graphics = {}
        if self.capture_graphics:
            heatmap = cv2.applyColorMap(
                np.rint(np.minimum(distances / max(0.5, limit) * 0.5, 1.0) * 255).astype(np.uint8),
                cv2.COLORMAP_TURBO,
            )
            if active is not None:
                heatmap[~active] = 0
            graphics["Delta E heatmap"] = heatmap
        return Result(
            {
                "map": ImageArray(distances, "gray"),
                "over_limit_mask": defects.astype(np.uint8) * 255,
                "maximum": maximum,
                "statistics": statistics,
            },
            passed=passed,
            score=1 - failed_fraction,
            message=f"Max ΔE {maximum:.3f} · {failed_fraction:.1%} over {limit:g}",
            fail_reasons=[] if passed else ["color_difference_area_above_limit"],
            graphics=graphics,
        )
