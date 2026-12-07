"""Native seeded region growing on calibrated scalar medical images."""

import math

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_image import (
    MedicalImage,
    geometry,
    image_metadata,
    medical_coordinate_rows,
    medical_coordinates_in_frame,
    medical_frame_id,
    nearest_medical_voxels,
    require_medical,
    set_information,
    sitk_module,
)
from .simpleitk_label_data import aligned_medical_input, chunks, require_integer_labels

_METHODS = {
    "connected_threshold": "ConnectedThresholdImageFilter",
    "confidence_connected": "ConfidenceConnectedImageFilter",
    "neighborhood_connected": "NeighborhoodConnectedImageFilter",
}
_MAX_NEIGHBORHOOD_WORK = 500_000_000


def _neighborhood_radii(value):
    if (
        not isinstance(value, list)
        or len(value) not in (1, 2, 3)
        or any(type(radius) is not int or not 0 <= radius <= 8 for radius in value)
    ):
        raise ValidationError("Enter one to three whole voxel radii from 0 to 8", "radius_xyz")
    return value


def _seeds(image, inputs, parameters):
    field = "seeds" if "seeds" in inputs else "seeds_xyz"
    supplied = inputs.get("seeds", parameters["seeds_xyz"])
    space = supplied.get("space") if isinstance(supplied, dict) else parameters["seed_space"]
    if space not in ("index", "physical"):
        raise ValidationError("Seeds must declare physical or index space", field)
    native = require_medical(image)
    frame_id = medical_frame_id(image, parameters["frame_id"])
    points = medical_coordinates_in_frame(supplied, field, space, frame_id, geometry(native))
    if not len(points):
        raise ValidationError("Supply at least one seed point", field)
    indices = points
    if space == "physical":
        indices = np.array(
            [native.TransformPhysicalPointToContinuousIndex(row.tolist()) for row in points]
        )
    if not np.isfinite(indices).all():
        raise ValidationError("Seed coordinates exceed the finite index range", field)
    rounded = nearest_medical_voxels(indices)
    if not np.all((rounded >= 0) & (rounded < np.array(native.GetSize()))):
        raise ValidationError("Seed is outside the medical image", field)
    return list(dict.fromkeys(tuple(row) for row in rounded.astype(int).tolist()))


def _configure_filter(sitk, p, shape, seeds, info):
    method = p["method"]
    operator = getattr(sitk, _METHODS[method])()
    operator.SetSeedList(seeds)
    operator.SetReplaceValue(int(p["replace_value"]))
    if method == "confidence_connected":
        radius, iterations = int(p["initial_radius"]), int(p["iterations"])
        multiplier = float(p["multiplier"])
        operator.SetInitialNeighborhoodRadius(radius)
        operator.SetNumberOfIterations(iterations)
        operator.SetMultiplier(multiplier)
        info.update(
            connectivity="face", initial_radius=radius, iterations=iterations, multiplier=multiplier
        )
    else:
        lower, upper = float(p["lower"]), float(p["upper"])
        operator.SetLower(lower)
        operator.SetUpper(upper)
        info.update(lower=lower, upper=upper)
        if method == "connected_threshold":
            connectivity = p["connectivity"]
            operator.SetConnectivity(
                operator.FaceConnectivity if connectivity == "face" else operator.FullConnectivity
            )
            info["connectivity"] = connectivity
        else:
            radii = _neighborhood_radii(p["radius_xyz"])
            if len(radii) == 1:
                radii = radii * len(shape)
            if len(radii) != len(shape):
                raise ValidationError(
                    "Neighborhood radius dimension must match the image", "radius_xyz"
                )
            if math.prod(shape) * math.prod(2 * r + 1 for r in radii) > _MAX_NEIGHBORHOOD_WORK:
                raise ValidationError("Neighborhood work limit exceeded; reduce radius or crop")
            operator.SetRadius(radii)
            info.update(connectivity="face", radius_xyz=radii)
    return operator


class MedicalRegionGrow(Block):
    type_id, title = "sitk.region_grow", "Grow medical regions from seeds"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = "Grow connected regions on a medical grid from voxel or physical seeds."
    inputs = (
        Port("image", "sitk"),
        Port("seeds", "data", required=False, required_when_connected=True),
        Port("output_mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("image", "sitk"), Port("count", "integer"), Port("info", "data"))
    payload_reference = "image"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "method": "connected_threshold",
        "seeds_xyz": [],
        "seed_space": "index",
        "frame_id": "",
        "lower": 0.0,
        "upper": 255.0,
        "connectivity": "face",
        "radius_xyz": [1],
        "initial_radius": 1,
        "iterations": 4,
        "multiplier": 2.5,
        "replace_value": 1,
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "method": tuple(_METHODS),
        "seed_space": ("index", "physical"),
        "connectivity": ("face", "full"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_ranges = {
        "lower": NumericRange(),
        "upper": NumericRange(),
        "initial_radius": NumericRange(1, 8, whole=True),
        "iterations": NumericRange(0, 32, whole=True),
        "multiplier": NumericRange(0.000001),
        "replace_value": NumericRange(1, 255, whole=True),
    }
    parameter_help = {
        "seeds_xyz": "Zero-based XY/XYZ index or physical rows. Wired seeds override these.",
        "seed_space": "Coordinate space for raw rows. A typed document declares its own space.",
        "frame_id": "Shared physical frame name used to validate wired coordinate documents.",
        "lower": "Inclusive lower intensity for connected threshold and neighborhood connected.",
        "upper": "Inclusive upper intensity for connected threshold and neighborhood connected.",
        "connectivity": "Use face or full neighbors in connected threshold.",
        "radius_xyz": "Neighborhood connected radii in voxels, one value or one per native axis.",
        "initial_radius": "Confidence connected seed neighborhood radius in voxels.",
        "iterations": "Confidence connected re-estimations after the initial interval.",
        "multiplier": "Confidence interval width in standard deviations.",
        "replace_value": "Foreground label value in the UInt8 output. Background is zero.",
        "input_alignment": "Match mask grid. Same ticket mode also matches known tickets.",
    }
    input_help = {
        "seeds": "Coordinate rows or a frame-checked physical or index coordinate document.",
        "output_mask": "Optional same-grid integer mask clipped onto the result after growth.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        medical_coordinate_rows(p["seeds_xyz"], "seeds_xyz")
        medical_frame_id(None, p["frame_id"])
        if p["method"] != "confidence_connected" and float(p["lower"]) > float(p["upper"]):
            raise ValidationError("Lower intensity must be at most Upper", "lower", "upper")
        if p["method"] == "neighborhood_connected":
            _neighborhood_radii(p["radius_xyz"])

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        source = inputs["image"]
        image = require_medical(source)
        if image.GetPixelIDTypeAsString().startswith("vector"):
            raise ValidationError("Region growing requires a scalar medical image", "image")
        values = sitk.GetArrayViewFromImage(image).reshape(-1)
        if values.dtype.kind == "f" and any(
            not np.isfinite(values[s]).all() for s in chunks(values)
        ):
            raise ValidationError("Region growing needs finite intensities", "image")
        if values.dtype.kind in "iu" and values.dtype.itemsize == 8:
            if int(values.min()) < -(2**53) or int(values.max()) > 2**53:
                raise ValidationError(
                    "Region growing requires integer samples within ±2^53", "image"
                )
        mask = None
        if "output_mask" in inputs:
            mask = aligned_medical_input(self, image, inputs, "output_mask")
            require_integer_labels(mask, "output_mask")

        seeds = _seeds(source, inputs, p)
        info = {"method": p["method"], "seed_indices_xyz": [list(seed) for seed in seeds]}
        operator = _configure_filter(sitk, p, image.GetSize(), seeds, info)
        # Float64 keeps fractional thresholds precise for integer input images.
        intensity = (
            image if image.GetPixelID() == sitk.sitkFloat64 else sitk.Cast(image, sitk.sitkFloat64)
        )
        output = sitk.Cast(operator.Execute(intensity), sitk.sitkUInt8)
        if p["method"] == "confidence_connected":
            mean, variance = float(operator.GetMean()), float(operator.GetVariance())
            if not math.isfinite(mean) or not math.isfinite(variance) or variance < 0:
                raise ValidationError(
                    "Confidence fitting could not estimate a finite interval",
                    "seeds",
                    "initial_radius",
                )
            info.update(fit_mean=mean, fit_variance=variance)
        if mask is not None:
            binary = sitk.GetImageFromArray(
                (sitk.GetArrayViewFromImage(mask) != 0).astype(np.uint8)
            )
            binary.CopyInformation(image)
            output = sitk.Mask(output, binary)
        count = int(np.count_nonzero(sitk.GetArrayViewFromImage(output)))
        set_information(output, image_metadata(image))
        wrapped = MedicalImage(output, self.input_payloads["image"])
        return Result(
            {"image": wrapped, "count": count, "info": info},
            payloads={"info": {}, "count": {}},
            message=f"Grew {count} samples from {len(seeds)} seeds",
        )
