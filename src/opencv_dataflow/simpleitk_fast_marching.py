"""Speed-weighted front propagation on the native 2D or 3D medical grid."""

import math
import sys

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_image import (
    MedicalImage,
    image_metadata,
    medical_coordinate_rows,
    medical_frame_id,
    medical_seed_indices,
    require_medical,
    set_information,
    sitk_module,
)
from .simpleitk_label_data import aligned_medical_input, chunks, require_integer_labels

_UNREACHED = -1.0
# ITK reserves half the largest Float64 value for unreached samples.
_MAX_STOP_TIME = math.nextafter(sys.float_info.max / 2, 0.0)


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
        source = inputs["speed"]
        native = require_medical(source)
        if native.GetPixelIDTypeAsString().startswith("vector"):
            raise ValidationError("Use a scalar medical speed image", "speed")
        samples = sitk.GetArrayViewFromImage(native).reshape(-1)
        for span in chunks(samples):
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
        times = sitk.GetArrayFromImage(operator.Execute(speeds))
        reached = np.empty(times.shape, np.uint8)
        time_samples, reached_samples = times.reshape(-1), reached.reshape(-1)
        speed_samples = sitk.GetArrayViewFromImage(speeds).reshape(-1)
        for span in chunks(time_samples):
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
