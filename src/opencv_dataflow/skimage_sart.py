"""Bounded scikit-image SART updates with independent forward-projection receipts."""

import sys

import numpy as np

from .core import Block, Port, Result
from .image_quality import reduce_absolute_error
from .images import ImageArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, require_same_frame
from .processing import image_value
from .radon_projection import MAX_ROTATED_PIXELS
from .skimage_radon import (
    _MAX_ANGLES,
    _angle_array,
    _read_sinogram,
    _reconstruction_grid,
    _reconstruction_preview,
    _reconstruction_support,
    _sinogram_axes,
    _source_geometry,
)
from .skimage_regions import INSTALL

_MAX_ITERATIONS = 16


def _number_list(values, maximum, field):
    if (
        not isinstance(values, list)
        or len(values) > maximum
        or any(
            type(value) not in (int, float)
            or not -sys.float_info.max <= value <= sys.float_info.max
            for value in values
        )
    ):
        raise ValidationError(f"Use a list of up to {maximum} finite numbers", field)


def _difference(a, b):
    with np.errstate(over="ignore", invalid="ignore"):
        difference = a.astype(np.float64, copy=False) - b.astype(np.float64, copy=False)
    if not np.isfinite(difference).all():
        raise ValidationError("Difference exceeds the floating-point range")
    return difference


def _reproject(radon, image, support, theta, shifts):
    centered = radon(np.where(support, image, 0), theta=theta, circle=True, preserve_range=True)
    if not np.isfinite(centered).all():
        raise ValidationError("SART forward projection returned nonfinite samples")
    if not shifts.any():
        return centered
    # SART evaluates measured row i at detector position i + shift.
    rows = np.arange(centered.shape[0], dtype=np.float64)
    measured_grid = np.empty_like(centered)
    for index, shift in enumerate(shifts):
        measured_grid[:, index] = np.interp(
            rows + shift, rows, centered[:, index], left=0.0, right=0.0
        )
    return measured_grid


class SkimageSartReconstruction(Block):
    type_id, title = "skimage.iradon_sart", "SART reconstruction"
    category = block_type = "Inspection"
    subtype = "Measurements"
    description = "Run iterative reconstruction and measure its agreement with the sinogram."
    inputs = (
        Port("sinogram"),
        Port("axes", "data", required=False, required_when_connected=True),
        Port("initial", required=False, required_when_connected=True),
        Port("projection_shifts", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image"),
        Port("support_mask", visual_type="mask"),
        Port("reprojection", required=False),
        Port("residual", required=False),
        Port("info", "data"),
    )
    defaults = {
        "angle_degrees": [],
        "iterations": 4,
        "relaxation": 0.15,
        "projection_shifts": [],
        "clip": [],
        "working_depth": "auto",
        "reprojection": "each_iteration",
        "initial_alignment": "same_frame",
    }
    parameter_choices = {
        "working_depth": ("auto", "float32", "float64"),
        "reprojection": ("each_iteration", "final", "off"),
        "initial_alignment": ("same_frame", "pixel_grid"),
    }
    parameter_ranges = {
        "iterations": NumericRange(1, _MAX_ITERATIONS, whole=True),
        "relaxation": NumericRange(0.000001, 1),
    }
    parameter_help = {
        "angle_degrees": "One angle per column. Empty uses the axes or a regular half-turn.",
        "iterations": "Native SART passes through all projection angles.",
        "relaxation": "Fraction of the native update applied at each view.",
        "projection_shifts": "Signed detector shifts in pixels. A wired list takes precedence.",
        "clip": "Optional [minimum, maximum] applied by scikit-image after each view update.",
        "working_depth": "Auto uses the sinogram's float depth or float64 for integer input.",
        "reprojection": "Measure forward Radon residuals at each pass or at the end.",
        "initial_alignment": "Pixel grid accepts a separately loaded estimate on the same grid.",
    }
    input_help = {
        "sinogram": "Raw centered detector rows by view columns.",
        "axes": "Optional axis record for imported sinograms.",
        "initial": "Optional square estimate on the reconstruction grid, one side per detector.",
        "projection_shifts": "One signed shift in pixels per sinogram column, ordered by view.",
    }
    output_help = {
        "image": "Signed floating reconstruction on the detector-sized square grid.",
        "support_mask": "Circular support used for forward Radon diagnostics.",
        "reprojection": "Final Radon prediction at the measured detector positions.",
        "residual": "Measured sinogram minus final prediction, on the detector grid.",
        "info": "Settings, update RMSE and independent reprojection RMSE per pass.",
    }
    payload_reference = "sinogram"
    flow_primary = ("image",)
    parallel_safe = preview_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["angle_degrees"], list) or p["angle_degrees"]:
            _angle_array(p["angle_degrees"])
        _number_list(p["projection_shifts"], _MAX_ANGLES, "projection_shifts")
        clip = p["clip"]
        _number_list(clip, 2, "clip")
        if clip and (len(clip) != 2 or clip[0] > clip[1]):
            raise ValidationError("Clip needs [minimum, maximum] in ascending order", "clip")

    def process(self, inputs):
        p = self.parameters
        source = self.input_payloads["sinogram"]
        sinogram = _read_sinogram(inputs["sinogram"])
        rows, columns = sinogram.shape
        if rows < 4:
            raise ValidationError("SART needs at least four detector bins")
        axes, angles = _sinogram_axes(inputs, source, sinogram.shape, p["angle_degrees"])
        _, origin, spatial = _source_geometry(axes)
        context, offset = _reconstruction_grid(self.id, rows, origin, spatial)
        iterations = int(p["iterations"])
        diagnostics = p["reprojection"]
        reprojections = {"each_iteration": iterations, "final": 1, "off": 0}[diagnostics]
        passes = iterations + reprojections
        if passes * rows * rows * columns > MAX_ROTATED_PIXELS:
            raise ValidationError(
                "SART exceeds the work limit. Reduce iterations or sinogram size."
            )
        values = inputs.get("projection_shifts", p["projection_shifts"])
        _number_list(values, _MAX_ANGLES, "projection_shifts")
        if (values or "projection_shifts" in inputs) and (
            len(values) != columns or any(abs(shift) >= rows for shift in values)
        ):
            raise ValidationError(
                "Use one shift smaller than the detector width per view", "projection_shifts"
            )
        if p["working_depth"] == "auto":
            dtype = sinogram.dtype if sinogram.dtype.kind == "f" else np.dtype("float64")
        else:
            dtype = np.dtype(p["working_depth"])
        shifts = np.array(values, dtype=dtype) if values else np.zeros(columns, dtype=dtype)
        if any(abs(value) > float(np.finfo(dtype).max) for value in p["clip"]):
            raise ValidationError("Clip limits must fit the working depth", "clip")
        with np.errstate(over="ignore", invalid="ignore"):
            samples = sinogram.astype(dtype, copy=False)
        if not np.isfinite(samples).all():
            raise ValidationError("Sinogram samples must be finite at the working depth")

        if "initial" in inputs:
            initial = inputs["initial"]
            pixels = image_value(initial, require_finite=False)
            if pixels.shape != (rows, rows) or image_format(initial) != "gray":
                raise ValidationError(
                    f"Initial estimate must be a {rows} × {rows} monochrome image"
                )
            if spatial is not None and p["initial_alignment"] == "same_frame":
                require_same_frame(
                    (initial, ValuePacket(None, context)),
                    message="Initial estimate uses a different grid",
                )
            # iradon_sart updates its initial estimate in place.
            with np.errstate(over="ignore", invalid="ignore"):
                image = np.array(pixels, dtype=dtype, order="C", copy=True)
            if not np.isfinite(image).all():
                raise ValidationError("Initial estimate must be finite at the working depth")
        else:
            image = np.zeros((rows, rows), dtype=dtype)

        try:
            from skimage.transform import iradon_sart, radon
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        support = _reconstruction_support(rows, circle=True)
        history, predicted, residual = [], NO_VALUE, NO_VALUE
        for iteration in range(1, iterations + 1):
            if self._cancelled():
                return self._cancelled_result(history)
            previous = image.copy()
            image = iradon_sart(
                samples,
                theta=angles,
                image=image,
                projection_shifts=shifts,
                clip=p["clip"] or None,
                relaxation=float(p["relaxation"]),
                dtype=dtype,
            )
            if self._cancelled():
                return self._cancelled_result(history)
            if not np.isfinite(image).all():
                raise ValidationError(
                    "SART returned nonfinite values. Reduce relaxation or rescale."
                )
            update = reduce_absolute_error(np.abs(_difference(image, previous)), "rmse")
            record = {"iteration": iteration, "update_rmse": update, "reprojection_rmse": None}
            if diagnostics == "each_iteration" or (
                diagnostics == "final" and iteration == iterations
            ):
                predicted = _reproject(radon, image, support, angles, shifts)
                residual = _difference(samples, predicted)
                record["reprojection_rmse"] = reduce_absolute_error(np.abs(residual), "rmse")
            history.append(record)
        if self._cancelled():
            return self._cancelled_result(history)

        report = {
            "angle_degrees": angles.tolist(),
            "projection_shifts": shifts.tolist(),
            "working_depth": str(dtype),
            "relaxation": float(p["relaxation"]),
            "reprojection_mode": diagnostics,
            "source_offset": offset,
            "initial_used": "initial" in inputs,
            "history": history,
        }
        return Result(
            {
                "image": ImageArray(image, "gray"),
                "support_mask": support,
                "reprojection": ImageArray(predicted, "gray")
                if predicted is not NO_VALUE
                else NO_VALUE,
                "residual": ImageArray(residual, "gray") if residual is not NO_VALUE else NO_VALUE,
                "info": report,
            },
            payloads={
                "image": context,
                "support_mask": context,
                "info": context,
                "reprojection": {**source, "radon_samples": "sums"},
                "residual": {**source, "radon_samples": "residual"},
            },
            graphics=_reconstruction_preview(image) if self.capture_graphics else {},
            message=f"{iterations} SART passes · {rows} × {rows}",
        )

    def _cancelled_result(self, history):
        outputs = dict.fromkeys((port.name for port in self.outputs), NO_VALUE)
        outputs["info"] = {"status": "cancelled", "history": history}
        return Result(
            outputs,
            passed=False,
            fail_reasons=["sart_cancelled"],
            message="SART reconstruction cancelled",
        )
