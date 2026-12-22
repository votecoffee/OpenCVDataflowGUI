"""Camera-image preflight for the outer pattern and margin of Data Matrix symbols."""

import cv2
import numpy as np

from .code_quality import checked_code_inputs, symbol_quad
from .core import Block, Port, Result
from .features import overlay_image
from .graphics_layers import GraphicDrawing, draw_object, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .processing import gray_image
from .result_graphics import ACCEPTED, REJECTED

_CAUSES = {
    "datamatrix_grid_missing": "Data Matrix module dimensions are unavailable or unsupported",
    "datamatrix_symbol_unobserved": "The symbol's outer pattern is partly outside the camera image",
    "datamatrix_contrast": "Contrast between light and dark pattern cells is below the limit",
    "datamatrix_clock_pair_contrast": "Neighboring clock modules have insufficient local contrast",
    "datamatrix_resolution": "Estimated source pixels per module are below the limit",
    "datamatrix_pattern": "A solid or alternating outer edge disagrees with the expected pattern",
    "datamatrix_quiet_unobserved": "The one-module margin is partly outside the camera image",
    "datamatrix_quiet_dark": "The one-module margin contains too many dark cells",
    "datamatrix_no_symbol": "No matching decoded Data Matrix symbol",
}
_OFFSET_X, _OFFSET_Y = np.meshgrid([0.23, 0.5, 0.77], [0.23, 0.5, 0.77])
_APERTURE = np.column_stack((_OFFSET_X.ravel(), _OFFSET_Y.ravel()))


def _measure_cells(gray, matrix, cells):
    locations = (np.asarray(cells, np.float64)[:, None, :] + _APERTURE).reshape(-1, 9, 2)
    denom = locations @ matrix[2, :2] + matrix[2, 2]
    if not (np.all(denom > 1e-9) or np.all(denom < -1e-9)):
        raise ValidationError("Data Matrix margins cross the projection horizon")
    points = cv2.perspectiveTransform(locations, matrix)
    x, y = points[..., 0], points[..., 1]
    height, width = gray.shape
    observed = ((x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)).all(axis=1)
    samples = cv2.remap(gray, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)
    return np.median(samples, axis=1) / 255, observed


def _clock_pair_contrast(levels, cells, first_is_dark, limit, matrix):
    preceding_dark = (np.arange(len(levels) - 1) % 2 == 0) == first_is_dark
    contrast = np.diff(levels) * np.where(preceding_dark, 1, -1)
    weakest = int(np.argmin(contrast))
    below = []
    if limit > 0:
        indices = np.flatnonzero(contrast < limit)
        if indices.size:
            centers = np.asarray(cells, np.float64) + 0.5
            points = cv2.perspectiveTransform(centers[None, :, :], matrix)[0]
            below = [
                {
                    "modules": [list(cells[i]), list(cells[i + 1])],
                    "contrast": float(contrast[i]),
                    "camera_points": points[i:i + 2].tolist(),
                }
                for i in indices
            ]
    return {
        "minimum_contrast": float(contrast[weakest]),
        "weakest_pair": [list(cells[weakest]), list(cells[weakest + 1])],
        "pairs_below_limit": below,
    }


def _inspect_symbol(gray, code, p):
    quad = symbol_quad(code, "Data Matrix")
    grid = code.get("module_grid")
    result = {
        "text": code["text"], "corners": quad.tolist(), "module_grid": grid,
        "edge_match_fraction": {}, "image_contrast": None, "estimated_pixels_per_module": None,
        "quiet_observed_fraction": None, "quiet_light_fraction": None, "reasons": [],
        "clock_pair_contrast": {},
    }
    reasons = result["reasons"]
    if (
        not isinstance(grid, (list, tuple)) or len(grid) != 2
        or any(type(side) is not int or not 8 <= side <= 144 or side % 2 for side in grid)
    ):
        result["module_grid"] = None
        reasons.append("datamatrix_grid_missing")
        return result
    rows, cols = grid
    spans = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    pitch = float((spans / [cols, rows, cols, rows]).min())
    result["estimated_pixels_per_module"] = pitch
    if pitch < p["minimum_pixels_per_module"]:
        reasons.append("datamatrix_resolution")
    module_bounds = np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]])
    matrix = cv2.getPerspectiveTransform(module_bounds, quad)
    inner_rows = np.arange(1, rows - 1)
    groups = {
        "top_clock": ([(x, 0) for x in range(cols)], np.arange(cols) % 2 == 0),
        "right_clock": ([(cols - 1, y) for y in inner_rows], inner_rows % 2 == 1),
        "bottom_solid": ([(x, rows - 1) for x in range(cols)], np.ones(cols, bool)),
        "left_solid": ([(0, y) for y in range(1, rows - 1)], np.ones(rows - 2, bool)),
    }
    cells = [cell for group, _ in groups.values() for cell in group]
    expected_dark = np.concatenate([expected for _, expected in groups.values()])
    samples, observed = _measure_cells(gray, matrix, cells)
    if not observed.all():
        reasons.append("datamatrix_symbol_unobserved")
        return result
    dark, light = np.median(samples[expected_dark]), np.median(samples[~expected_dark])
    contrast = float(light - dark)
    result["image_contrast"] = contrast
    if contrast < p["minimum_image_contrast"] or contrast <= 0:
        reasons.append("datamatrix_contrast")
    threshold = (dark + light) / 2
    matches = (samples < threshold) == expected_dark
    fractions = result["edge_match_fraction"]
    edge_samples = {}
    start = 0
    for name, (_, expected) in groups.items():
        end = start + len(expected)
        fractions[name] = float(matches[start:end].mean())
        edge_samples[name] = samples[start:end]
        start = end
    if min(fractions.values()) < p["minimum_pattern_fraction"]:
        reasons.append("datamatrix_pattern")
    limit = p["minimum_clock_pair_contrast"]
    top = edge_samples["top_clock"]
    right = edge_samples["right_clock"]
    bottom = edge_samples["bottom_solid"]
    clock = {
        "top_clock": _clock_pair_contrast(top, groups["top_clock"][0], True, limit, matrix),
        "right_clock": _clock_pair_contrast(
            np.concatenate((top[-1:], right, bottom[-1:])),
            [(cols - 1, y) for y in range(rows)], False, limit, matrix,
        ),
    }
    result["clock_pair_contrast"] = clock
    if any(edge["pairs_below_limit"] for edge in clock.values()):
        reasons.append("datamatrix_clock_pair_contrast")

    margin = [
        *((column, row) for row in (-1, rows) for column in range(-1, cols + 1)),
        *((column, row) for column in (-1, cols) for row in range(rows)),
    ]
    samples, observed = _measure_cells(gray, matrix, margin)
    result["quiet_observed_fraction"] = float(observed.mean())
    if not observed.all():
        reasons.append("datamatrix_quiet_unobserved")
    if observed.any():
        fraction = float((samples[observed] >= threshold).mean())
        result["quiet_light_fraction"] = fraction
        if fraction < p["minimum_quiet_light_fraction"]:
            reasons.append("datamatrix_quiet_dark")
    return result


class DataMatrixPreflight(Block):
    type_id, title, category = (
        "inspect.datamatrix_preflight", "Data Matrix quality preflight", "Inspection",
    )
    block_type, subtype = "Inspection", "Code reading"
    inputs = (Port("image"), Port("codes", "data"))
    outputs = (Port("report", "data"), Port("overlay", required=False))
    composes_result_image = True
    preview_safe = parallel_safe = process_inputs_readonly = True
    payload_reference = "image"
    defaults = {
        "target_prefix": "",
        "polarity": "dark_on_light",
        "minimum_image_contrast": 0.4,
        "minimum_clock_pair_contrast": 0.0,
        "minimum_pixels_per_module": 2.0,
        "minimum_pattern_fraction": 0.9,
        "minimum_quiet_light_fraction": 0.9,
        "draw_overlay": True,
    }
    parameter_choices = {"polarity": ("dark_on_light", "light_on_dark")}
    parameter_ranges = {
        "minimum_image_contrast": NumericRange(0, 1),
        "minimum_clock_pair_contrast": NumericRange(0, 1),
        "minimum_pixels_per_module": NumericRange(0.25, 64),
        "minimum_pattern_fraction": NumericRange(0, 1),
        "minimum_quiet_light_fraction": NumericRange(0, 1),
    }
    parameter_help = {
        "target_prefix": "Select decoded text with this case-sensitive prefix, if supplied.",
        "polarity": "Expected printed module polarity.",
        "minimum_image_contrast": "Minimum light-minus-dark edge cell median on the 0..1 scale.",
        "minimum_clock_pair_contrast": "Minimum signed light-minus-dark contrast for each "
        "neighboring pair on the alternating edges. Zero disables the limit.",
        "minimum_pixels_per_module": "Minimum estimated mean pitch on any of the four edges.",
        "minimum_pattern_fraction": "Minimum agreement with the fixed pattern on each outer edge.",
        "minimum_quiet_light_fraction": "Minimum light fraction in the visible one-module margin.",
        "draw_overlay": "Show camera-space outlines with verdict colors on the output image.",
    }
    input_help = {
        "image": "Unmodified 8-bit camera image in the decoder's coordinate frame.",
        "codes": "Decoded Data Matrix records with oriented corners and [rows, columns].",
    }
    output_help = {
        "report": "Per-code edge, pooled and local contrast, pitch and margin measurements, "
        "plus reasons.",
        "overlay": "Camera image with outline and any measured verdicts.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.description = "Check the finder pattern, contrast, resolution and observed margin."
        self.documentation = (
            "<p>Send the same original camera image to this block and Read barcodes (ZXing). "
            "Wire the reader's codes here to supply the oriented corners and module grid.</p>"
            "<p>Keep one module of background inside the camera image on all four sides. "
            "Inspect the report for pattern agreement, contrast, pitch and separate failures "
            "for clipped or dark margins. Use the optional clock-pair contrast limit to find "
            "weak neighboring modules along either alternating edge. "
            "Route the report to Final ticket judgment.</p>"
        )

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["target_prefix"], str) or len(p["target_prefix"]) > 128:
            raise ValidationError("Use a text prefix of at most 128 characters", "target_prefix")
        if type(p["draw_overlay"]) is not bool:
            raise ValidationError("Draw overlay must be a checkbox value", "draw_overlay")

    def process(self, inputs):
        image, codes = checked_code_inputs(self, inputs)
        p = self.parameters
        gray = gray_image(image, (np.uint8,))
        if max(gray.shape) >= 32767:
            raise ValidationError("Use an image smaller than OpenCV's 32767-pixel remap limit")
        if p["polarity"] == "light_on_dark":
            gray = 255 - gray
        symbols = [
            _inspect_symbol(gray, code, p) for code in codes
            if code.get("symbology") == "DataMatrix" and code["text"].startswith(p["target_prefix"])
        ]
        codes_failed = {code for symbol in symbols for code in symbol["reasons"]}
        if not symbols:
            codes_failed.add("datamatrix_no_symbol")
        reasons = [{"code": code, "message": text} for code, text in _CAUSES.items()
                   if code in codes_failed]
        objects = weak_pairs = ()
        if p["draw_overlay"] or self.generate_graphics:
            objects = tuple(
                graphic_object("polyline", s["corners"], REJECTED if s["reasons"] else ACCEPTED,
                               closed=True)
                for s in symbols
            )
            weak_pairs = tuple(
                graphic_object("polyline", pair["camera_points"], REJECTED, thickness=3)
                for symbol in symbols for edge in symbol["clock_pair_contrast"].values()
                for pair in edge["pairs_below_limit"]
            )
        overlay = NO_VALUE
        if p["draw_overlay"]:
            overlay = overlay_image(image)
            transform = np.eye(3)
            for obj in (*objects, *weak_pairs):
                draw_object(overlay, obj, transform)
        drawings = {}
        if self.generate_graphics:
            if objects:
                drawings["Data Matrix preflight"] = GraphicDrawing(objects)
            if weak_pairs:
                drawings["Weak clock pairs"] = GraphicDrawing(weak_pairs)
        passing = sum(not symbol["reasons"] for symbol in symbols)
        return Result(
            {"report": {"model": "datamatrix_preflight_v1", "mode": "camera_image",
                        "symbols": symbols, "passed": not reasons}, "overlay": overlay},
            drawings=drawings,
            passed=not reasons,
            fail_reasons=reasons,
            score=passing / len(symbols) if symbols else 0.0,
            message=f"{passing} of {len(symbols)} symbols passed preflight",
        )
