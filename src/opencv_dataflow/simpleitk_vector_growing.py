"""Compose registered medical channels and grow seed-connected vector regions."""

import math

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_alignment import aligned_medical_input, require_integer_labels
from .simpleitk_coordinates import medical_coordinate_rows, medical_frame_id, medical_seed_indices
from .simpleitk_image import (
    MedicalImage,
    check_allocation,
    image_metadata,
    require_medical,
    set_information,
    sitk_module,
)

_CHANNELS = ("first", "second", "third", "fourth")
# ITK's Mahalanobis membership uses a fallback distance below this determinant.
_MIN_DETERMINANT = 1e-6


def _float64_samples(sitk, image, port):
    pixels = sitk.GetArrayViewFromImage(image)
    low, high = pixels.min().item(), pixels.max().item()
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValidationError("Use finite intensity samples", port)
    if pixels.dtype.kind in "iu" and max(abs(low), abs(high)) > 2**53:
        raise ValidationError("Use integer intensities within ±2^53 for Float64 conversion", port)
    return pixels


def _check_covariance(matrix, stage):
    if np.isfinite(matrix).all():
        eigenvalues = np.linalg.eigvalsh(matrix)
        if (
            eigenvalues[0] > eigenvalues[-1] * 1e-10
            and eigenvalues[0] > 0
            and np.log(eigenvalues).sum() > math.log(_MIN_DETERMINANT)
        ):
            return
    raise ValidationError(
        f"{stage} covariance is singular or ill-conditioned. "
        "Review redundant channels, intensity scales and seed neighborhoods.",
        "initial_radius",
    )


def _seed_covariance(values, seeds, radius):
    components = values.shape[-1]
    total = np.zeros((components, components))
    for seed in seeds:
        # ITK uses the closest image value for neighborhood offsets across the boundary.
        axes = (
            np.clip(np.arange(center - radius, center + radius + 1), 0, length - 1)
            for center, length in zip(reversed(seed), values.shape[:-1], strict=True)
        )
        samples = values[np.ix_(*axes)].reshape(-1, components).astype(np.float64, copy=False)
        mean = samples.mean(axis=0)
        total += samples.T @ samples / len(samples) - np.outer(mean, mean)
    return total / len(seeds)


class ComposeMedicalChannels(Block):
    type_id, title = "sitk.compose_channels", "Compose medical image channels"
    category, block_type, subtype = "SimpleITK", "Image processing", "Converters"
    description = "Combine registered scalar volumes into ordered medical vector channels."
    inputs = (
        Port("first", "sitk"),
        Port("second", "sitk"),
        Port("third", "sitk", required=False, required_when_connected=True),
        Port("fourth", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"),)
    payload_reference = "first"
    process_inputs_readonly = parallel_safe = True
    defaults = {"input_alignment": "same_ticket"}
    parameter_choices = {"input_alignment": ("same_ticket", "physical_grid")}
    parameter_help = {
        "input_alignment": "Always require the exact physical grid. "
        "Same ticket also compares known tickets.",
    }
    input_help = {
        "first": "First scalar channel. "
        "Its physical grid, tags and ticket are used for the result.",
        "second": "Second scalar channel, already registered to the first.",
        "third": "Optional third scalar channel, already registered to the first.",
        "fourth": "Optional fourth scalar channel, already registered to the first.",
    }
    output_help = {"image": "Vector Float64 image ordered by the connected channel ports."}

    def process(self, inputs):
        sitk = sitk_module()
        first = require_medical(inputs["first"])
        names = [name for name in _CHANNELS if name in inputs]
        check_allocation(list(first.GetSize()), len(names), 8)
        channels = []
        for name in names:
            image = first if name == "first" else aligned_medical_input(self, first, inputs, name)
            if image.GetPixelIDTypeAsString().startswith("vector"):
                raise ValidationError("Each channel must be a scalar medical image", name)
            _float64_samples(sitk, image, name)
            channels.append(
                image
                if image.GetPixelID() == sitk.sitkFloat64
                else sitk.Cast(image, sitk.sitkFloat64)
            )
        vector = sitk.Compose(channels)
        set_information(vector, image_metadata(first))
        return Result(
            {"image": MedicalImage(vector, self.input_payloads["first"])},
            message=f"Composed {len(channels)} channels",
        )


class MedicalVectorConfidenceGrow(Block):
    type_id, title = "sitk.vector_confidence", "Grow medical regions from vector intensities"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = "Grow from seeds using the joint intensity distribution of multiple channels."
    inputs = (
        Port("image", "sitk"),
        Port("seeds", "data", required=False, required_when_connected=True),
        Port("output_mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("count", "integer"), Port("info", "data"))
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "seeds_xyz": [],
        "seed_space": "index",
        "frame_id": "",
        "initial_radius": 1,
        "iterations": 2,
        "multiplier": 4.0,
        "replace_value": 1,
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "seed_space": ("index", "physical"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_ranges = {
        "initial_radius": NumericRange(1, 8, whole=True),
        "iterations": NumericRange(0, 32, whole=True),
        "multiplier": NumericRange(1e-6),
        "replace_value": NumericRange(1, 255, whole=True),
    }
    parameter_help = {
        "seeds_xyz": "Zero-based XY/XYZ voxel indices or physical point rows. "
        "Wired seeds take priority.",
        "seed_space": "Coordinate space of raw rows. A typed document declares its own space.",
        "frame_id": "Expected physical frame of a wired coordinate document.",
        "initial_radius": "Voxel radius used to estimate initial per-channel means and covariance.",
        "iterations": "Number of re-estimations after the initial grow.",
        "multiplier": "Mahalanobis distance limit. The native filter includes the seed samples.",
        "replace_value": "Nonzero UInt8 label assigned to grown samples.",
        "input_alignment": "Check the output mask grid and, in Same ticket mode, known tickets.",
    }
    input_help = {
        "image": "Vector medical image of spatially aligned intensity channels.",
        "seeds": "XY/XYZ rows or a coordinate document in the image's physical frame.",
        "output_mask": "Optional matching integer mask applied after region growing.",
    }
    output_help = {
        "image": "UInt8 segmentation on the source grid, with zero background.",
        "count": "Retained foreground voxel count.",
        "info": "Resolved seed indices and native fitted channel means and covariance.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        medical_coordinate_rows(p["seeds_xyz"], "seeds_xyz")
        medical_frame_id(None, p["frame_id"])

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        if self._cancelled():
            raise InterruptedError("Vector region growing stopped")
        image = require_medical(inputs["image"])
        components = image.GetNumberOfComponentsPerPixel()
        if components < 2:
            raise ValidationError("Use a medical image with at least two vector channels", "image")
        check_allocation(list(image.GetSize()), components, 8)
        mask = None
        if "output_mask" in inputs:
            mask = aligned_medical_input(self, image, inputs, "output_mask")
            require_integer_labels(mask, "output_mask")

        values = _float64_samples(sitk, image, "image")
        seeds = medical_seed_indices(inputs["image"], inputs, p)
        radius = int(p["initial_radius"])
        # Avoid an unbounded number of covariance products over large seed neighborhoods.
        if len(seeds) * (2 * radius + 1) ** image.GetDimension() * components**2 > 500_000_000:
            raise ValidationError("Seed neighborhood work limit exceeded; reduce seeds or radius")
        with np.errstate(over="ignore", invalid="ignore"):
            _check_covariance(_seed_covariance(values, seeds, radius), "Initial")

        native = (
            image
            if image.GetPixelID() == sitk.sitkVectorFloat64
            else sitk.Cast(image, sitk.sitkVectorFloat64)
        )
        operator = sitk.VectorConfidenceConnectedImageFilter()
        operator.SetSeedList(seeds)
        operator.SetInitialNeighborhoodRadius(radius)
        operator.SetNumberOfIterations(int(p["iterations"]))
        operator.SetMultiplier(float(p["multiplier"]))
        operator.SetReplaceValue(int(p["replace_value"]))
        operator.AddCommand(
            sitk.sitkProgressEvent, lambda: operator.Abort() if self._cancelled() else None
        )
        try:
            output = operator.Execute(native)
        except RuntimeError as exc:
            if self._cancelled():
                raise InterruptedError("Vector region growing stopped") from exc
            raise
        finally:
            operator.RemoveAllCommands()
        if self._cancelled():
            raise InterruptedError("Vector region growing stopped")
        mean = np.asarray(operator.GetMean())
        covariance = np.asarray(operator.GetCovariance()).reshape(components, components)
        if not np.isfinite(mean).all():
            raise ValidationError("Native vector fit returned nonfinite means")
        _check_covariance(covariance, "Fitted")
        if mask is not None:
            output = sitk.Mask(output, sitk.Cast(mask != 0, sitk.sitkUInt8))
        count = int(np.count_nonzero(sitk.GetArrayViewFromImage(output)))
        set_information(output, image_metadata(image))
        return Result(
            {
                "image": MedicalImage(output, self.input_payloads["image"]),
                "count": count,
                "info": {
                    "seed_indices_xyz": [list(seed) for seed in seeds],
                    "components": components,
                    "fit_mean": mean.tolist(),
                    "fit_covariance": covariance.tolist(),
                },
            },
            payloads={"count": {}, "info": {}},
            message=f"Grew {count} samples from {len(seeds)} seeds",
        )
