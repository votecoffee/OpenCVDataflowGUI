"""Speed-weighted front propagation on the native 2D or 3D medical grid."""

import math
import sys

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_alignment import aligned_medical_input, require_integer_labels
from .simpleitk_coordinates import medical_coordinate_rows, medical_frame_id, medical_seed_indices
from .simpleitk_image import (
    MedicalImage,
    image_metadata,
    require_medical,
    set_information,
    sitk_module,
)

_UNREACHED = -1.0
# ITK reserves half the largest Float64 value for unreached samples.
_MAX_STOP_TIME = math.nextafter(sys.float_info.max / 2, 0.0)
_SCAN_BATCH_SIZE = 262_144


def _sample_slices(size):
    for start in range(0, size, _SCAN_BATCH_SIZE):
        yield slice(start, start + _SCAN_BATCH_SIZE)


class MedicalFastMarching(Block):
    type_id, title = "sitk.fast_marching", "Medical fast marching"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = (
        "Propagate a front on a physical grid and return a reached mask and arrival times."
    )
    inputs = (
        Port("speed", "sitk"),
        Port("seeds", "data", required=False, required_when_connected=True),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image", "sitk"),
        Port("arrival", "sitk"),
        Port("count", "integer"),
        Port("info", "data"),
    )
    payload_reference = "speed"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "seeds_xyz": [],
        "seed_space": "index",
        "frame_id": "",
        "stop_time": 10.0,
        "normalization_factor": 1.0,
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "seed_space": ("index", "physical"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_ranges = {
        "stop_time": NumericRange(0.0, _MAX_STOP_TIME),
        "normalization_factor": NumericRange(math.nextafter(0.0, 1.0)),
    }
    parameter_help = {
        "seeds_xyz": "Zero-based XY/XYZ index or physical rows. Wired seeds override these.",
        "seed_space": "Coordinate space for raw rows. A typed document declares its own space.",
        "frame_id": "Shared physical frame name used to validate wired coordinate documents.",
        "stop_time": "Include arrivals up to this time. Zero retains just the seeds.",
        "normalization_factor": "Divide input speeds by this value before front propagation.",
        "input_alignment": "Match mask grid. Same ticket mode also matches known tickets.",
    }
    input_help = {
        "speed": "Scalar finite nonnegative speeds. Zero forms a barrier.",
        "seeds": "Coordinate rows or a frame-checked physical or index coordinate document.",
        "mask": "Optional same-grid integer domain mask. Zero blocks propagation.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        medical_coordinate_rows(p["seeds_xyz"], "seeds_xyz")
        medical_frame_id(None, p["frame_id"])

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        if self._cancelled():
            raise InterruptedError("Fast marching stopped")
        source = inputs["speed"]
        native = require_medical(source)
        if native.GetPixelIDTypeAsString().startswith("vector"):
            raise ValidationError("Use a scalar medical speed image", "speed")
        samples = sitk.GetArrayViewFromImage(native).reshape(-1)
        for span in _sample_slices(samples.size):
            values = samples[span]
            if not np.isfinite(values).all() or np.any(values < 0):
                raise ValidationError("Speed samples must be finite and nonnegative", "speed")
        speeds = (
            native
            if native.GetPixelID() == sitk.sitkFloat64
            else sitk.Cast(native, sitk.sitkFloat64)
        )
        if "mask" in inputs:
            mask = aligned_medical_input(self, native, inputs, "mask")
            require_integer_labels(mask, "mask")
            included = sitk.GetImageFromArray(
                (sitk.GetArrayViewFromImage(mask) != 0).astype(np.uint8)
            )
            included.CopyInformation(native)
            speeds = sitk.Mask(speeds, included)

        seeds = medical_seed_indices(source, inputs, p)
        if any(speeds.GetPixel(seed) <= 0.0 for seed in seeds):
            field = "seeds" if "seeds" in inputs else "seeds_xyz"
            raise ValidationError("Seed is on zero speed or outside the traversal mask", field)
        stop_time, factor = float(p["stop_time"]), float(p["normalization_factor"])
        operator = sitk.FastMarchingImageFilter()
        operator.SetTrialPoints(seeds)
        operator.SetStoppingValue(stop_time)
        operator.SetNormalizationFactor(factor)
        operator.AddCommand(
            sitk.sitkProgressEvent, lambda: operator.Abort() if self._cancelled() else None
        )
        try:
            arrivals = operator.Execute(speeds)
        finally:
            operator.RemoveAllCommands()
        if self._cancelled():
            raise InterruptedError("Fast marching stopped")
        times = sitk.GetArrayFromImage(arrivals)
        reached = np.empty(times.shape, np.uint8)
        time_samples, reached_samples = times.reshape(-1), reached.reshape(-1)
        speed_samples = sitk.GetArrayViewFromImage(speeds).reshape(-1)
        for span in _sample_slices(time_samples.size):
            values = time_samples[span]
            valid = (values >= 0) & (values <= stop_time) & (speed_samples[span] > 0)
            reached_samples[span] = valid
            values[~valid] = _UNREACHED

        grid = image_metadata(native)
        outputs = {}
        for name, pixels in (("image", reached), ("arrival", times)):
            result = sitk.GetImageFromArray(pixels)
            set_information(result, grid)
            outputs[name] = MedicalImage(result, self.input_payloads["speed"])
        count = int(np.count_nonzero(reached))
        outputs.update(
            count=count,
            info={
                "seed_indices_xyz": [list(seed) for seed in seeds],
                "stop_time": stop_time,
                "normalization_factor": factor,
                "reached_count": count,
                "unreached_value": _UNREACHED,
            },
        )
        return Result(
            outputs,
            payloads={"info": {}, "count": {}},
            message=f"Reached {count} samples from {len(seeds)} seeds",
        )


class MedicalEdgeSpeed(Block):
    type_id, title = "sitk.edge_speed", "Build a medical edge speed image"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = "Build a speed surface that slows a front near strong intensity transitions."
    inputs = (Port("image", "sitk"),)
    outputs = (Port("image", "sitk"), Port("gradient", "sitk"), Port("info", "data"))
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "gradient_sigma": 0.7, "mapping": "sigmoid",
        "gradient_scale": 3.0, "midpoint": 8.0,
    }
    parameter_choices = {"mapping": ("sigmoid", "reciprocal")}
    parameter_ranges = {
        "gradient_sigma": NumericRange(0), "gradient_scale": NumericRange(1e-6, 1e12),
        "midpoint": NumericRange(0, 1e12),
    }
    parameter_help = {
        "gradient_sigma": "Physical Gaussian gradient sigma. Zero uses finite differences.",
        "mapping": "Choose a falling sigmoid or the reciprocal 1 / (1 + gradient / scale).",
        "gradient_scale": "Positive gradient scale. A smaller scale gives a steeper speed change.",
        "midpoint": "Gradient giving speed 0.5 with sigmoid mapping.",
    }
    output_help = {
        "image": "Native speed map from zero to one, on the input physical grid.",
        "gradient": "Native gradient magnitude before conversion to speed.",
        "info": "Mapping settings and resulting gradient and speed ranges.",
    }

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        source = require_medical(inputs["image"])
        if source.GetPixelIDTypeAsString().startswith("vector") or min(source.GetSize()) < 2:
            raise ValidationError("Use a scalar image with at least two voxels per axis", "image")
        values = sitk.GetArrayViewFromImage(source)
        limit = float(np.finfo(np.float32).max)
        if not -limit <= float(values.min()) <= float(values.max()) <= limit:
            raise ValidationError("Use finite intensities within the Float32 range", "image")
        sigma = float(p["gradient_sigma"])
        image = sitk.Cast(source, sitk.sitkFloat64)
        if sigma:
            if min(source.GetSize()) < 4:
                raise ValidationError("Gaussian gradient needs at least four voxels per axis")
            gradient = sitk.GradientMagnitudeRecursiveGaussian(image, sigma)
        else:
            gradient = sitk.GradientMagnitude(image, useImageSpacing=True)
        gradient_values = sitk.GetArrayViewFromImage(gradient)
        low, high = float(gradient_values.min()), float(gradient_values.max())
        if not 0.0 <= low <= high <= limit:
            raise ValidationError("Computed gradient is outside the finite Float32 range", "image")
        scale = float(p["gradient_scale"])
        if p["mapping"] == "sigmoid":
            speed = sitk.Sigmoid(
                gradient, alpha=-scale, beta=float(p["midpoint"]),
                outputMinimum=0.0, outputMaximum=1.0,
            )
        else:
            speed = 1.0 / (1.0 + sitk.Cast(gradient, sitk.sitkFloat64) / scale)
        speed_values = sitk.GetArrayViewFromImage(speed)
        grid = image_metadata(source)
        payload = self.input_payloads["image"]
        set_information(gradient, grid)
        set_information(speed, grid)
        return Result(
            {
                "image": MedicalImage(speed, payload),
                "gradient": MedicalImage(gradient, payload),
                "info": {
                    "mapping": p["mapping"], "gradient_range": [low, high],
                    "speed_range": [float(speed_values.min()), float(speed_values.max())],
                },
            },
            message=f"Computed medical speed using {p['mapping']} mapping",
        )
