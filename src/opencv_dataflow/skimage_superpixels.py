"""Native SLIC on masked images and calibrated scalar volumes."""

from math import prod

import numpy as np
from scipy.ndimage import label as connected_labels

from .active_contours import _boundary_drawing
from .core import Block, Port, Result
from .images import image_format, label_color_map
from .parameter_validation import NumericRange, ValidationError
from .processing import image_value
from .selection import selection_mask
from .simpleitk_image import MedicalImage, require_medical, same_geometry, sitk_module
from .skimage_labels import _segmentation_module
from .tickets import ticket_key


def _check_grid(shape):
    max_size, max_axis = (2_100_000, 8192) if len(shape) == 2 else (1_000_000, 1024)
    if min(shape) < 2 or max(shape) > max_axis or prod(shape) > max_size:
        raise ValidationError(f"Use grid axes of 2–{max_axis} and at most {max_size:,} samples")


def _check_mask_ticket(block):
    image = block.input_payloads["image"].get("ticket")
    mask = block.input_payloads["mask"].get("ticket")
    if image is not None and mask is not None and ticket_key(image) != ticket_key(mask):
        raise ValidationError("SLIC mask belongs to a different ticket")


def _slic_maps(samples, mask, spacing, p, *, channel_axis=None, convert2lab=False):
    shape = samples.shape if channel_axis is None else samples.shape[:-1]
    size = prod(shape)
    active = size if mask is None else int(np.count_nonzero(mask))
    if not active:
        raise ValidationError("SLIC selection contains no samples")

    axes = "yx" if len(shape) == 2 else "zyx"
    if p["sigma_mode"] == "physical":
        sigma = p["sigma"]
        sigma_samples = np.asarray(sigma) / spacing
    else:
        sigma = tuple(p[f"sigma_{axis}"] for axis in axes)
        sigma_samples = np.array(sigma)
    if sigma_samples.max() > 32 or sigma_samples.sum() * samples.size > 95_000_000:
        raise ValidationError("Reduce Gaussian sigma or grid size to fit the smoothing work limit")

    target = min(int(p["n_segments"]), active)
    iterations = int(p["max_num_iter"])
    if size * iterations * (2 if mask is not None else 1) > 100_000_000:
        raise ValidationError("Reduce grid size or maximum iterations to fit the SLIC work limit")
    if mask is not None:
        # Native mask initialization runs k-means followed by pairwise centroid distances.
        dense_factor = 100 if channel_axis is not None else 1000
        if target > 2048 or 5 * target * min(active, dense_factor * target) > 250_000_000:
            raise ValidationError("Reduce the segment count or selection size for masked SLIC")

    if mask is None or sigma_samples.any():
        checked = samples
    else:
        checked = samples[mask]
    if (
        not np.isfinite(checked).all()
        or float(checked.min()) < -1e12
        or float(checked.max()) > 1e12
    ):
        raise ValidationError(
            "SLIC intensities must be finite and within ±1e12 in the working area"
        )
    if mask is not None and not sigma_samples.any() and samples.dtype.kind == "f":
        # Segmentation ignores excluded intensities. Clear them before upstream rescaling and Lab.
        samples = samples.copy()
        samples[~mask] = 0

    segmentation = _segmentation_module()
    start = int(p["start_label"])
    background = start - 1
    if target == 1 and mask is not None:
        # Native mask seed spacing is undefined with just one centroid.
        if p["enforce_connectivity"]:
            labels, _ = connected_labels(mask)
            labels += background
        else:
            labels = np.where(mask, start, background).astype(np.int32)
    else:
        labels = segmentation.slic(
            samples,
            n_segments=target,
            compactness=p["compactness"],
            max_num_iter=iterations,
            sigma=sigma,
            spacing=spacing,
            convert2lab=convert2lab,
            enforce_connectivity=p["enforce_connectivity"],
            min_size_factor=p["min_size_factor"],
            max_size_factor=p["max_size_factor"],
            slic_zero=p["algorithm"] == "slico",
            start_label=start,
            mask=mask,
            channel_axis=channel_axis,
        )
    labels = labels.astype(np.int32, copy=False)
    if mask is not None:
        labels[~mask] = background
    unique = np.unique(labels)
    if np.count_nonzero(labels >= start) != active:
        raise ValidationError(
            "SLIC left active samples unassigned. Try more segments or iterations"
        )
    boundaries = segmentation.find_boundaries(
        labels, connectivity=1, mode=p["boundary_mode"], background=background
    )
    if mask is not None:
        boundaries &= mask
    count = int(np.count_nonzero(unique >= start))
    info = {
        "active_samples": active,
        "requested_segments": int(p["n_segments"]),
        "background_label": background,
        "spacing": list(spacing),
        "axis_order": axes,
    }
    return labels, boundaries.astype(np.uint8) * 255, count, info


class _SLIC(Block):
    category = block_type = "Image processing"
    subtype = "Segmentation"
    parallel_safe = preview_safe = process_inputs_readonly = True
    payload_reference = "image"
    defaults = {
        "n_segments": 100,
        "algorithm": "slic",
        "compactness": 10.0,
        "max_num_iter": 10,
        "sigma_mode": "physical",
        "sigma": 0.0,
        "sigma_x": 0.0,
        "sigma_y": 0.0,
        "enforce_connectivity": True,
        "min_size_factor": 0.5,
        "max_size_factor": 3.0,
        "start_label": 1,
        "boundary_mode": "thick",
    }
    parameter_choices = {
        "algorithm": ("slic", "slico"),
        "sigma_mode": ("physical", "per_axis"),
        "start_label": (1, 0),
        "boundary_mode": ("thick", "inner", "outer"),
    }
    parameter_ranges = {
        "n_segments": NumericRange(1, 10_000, whole=True),
        "compactness": NumericRange(1e-6, 1e6),
        "max_num_iter": NumericRange(1, 100, whole=True),
        "sigma": NumericRange(0, 1000),
        "sigma_x": NumericRange(0, 32),
        "sigma_y": NumericRange(0, 32),
        "min_size_factor": NumericRange(0, 10),
        "max_size_factor": NumericRange(1, 20),
        "start_label": NumericRange(0, 1, whole=True),
    }
    parameter_help = {
        "n_segments": "Approximate segment count. The seed grid and connectivity can change it.",
        "algorithm": "SLIC uses a fixed compactness weight. SLICO adapts it by segment.",
        "compactness": "Relative weight of spatial distance. Higher values favor regular patches.",
        "max_num_iter": "Maximum refinement iterations per pass.",
        "sigma_mode": "Physical divides a shared Gaussian sigma by each axis spacing. "
        "Per axis uses sigma directly in samples.",
        "sigma": "Shared Gaussian sigma in spacing units. Zero skips smoothing.",
        "sigma_x": "Per-axis Gaussian sigma in column samples.",
        "sigma_y": "Per-axis Gaussian sigma in row samples.",
        "enforce_connectivity": "Require spatially connected labels and merge small components.",
        "min_size_factor": "Minimum component size as a multiple of the expected segment size.",
        "max_size_factor": "Maximum component size as a multiple of the expected segment size.",
        "start_label": "First active ID. Excluded samples use one less, so zero can be a valid ID.",
        "boundary_mode": "Native boundary thickness and background handling. Output stays in mask.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["enforce_connectivity"]) is not bool:
            raise ValidationError("Enforce connectivity must be on or off", "enforce_connectivity")
        if p["min_size_factor"] > p["max_size_factor"]:
            raise ValidationError("Minimum size factor must not exceed maximum", "min_size_factor")


class SLICSuperpixels(_SLIC):
    type_id, title = "skimage.slic", "SLIC superpixels (scikit-image)"
    inputs = (
        Port("image"),
        Port("mask", required=False, visual_type="mask", required_when_connected=True),
        Port("region", "data", required=False, visual_type="region", required_when_connected=True),
    )
    outputs = (
        Port("labels"),
        Port("boundaries", visual_type="mask"),
        Port("count", "integer"),
        Port("image"),
        Port("preview"),
        Port("info", "data"),
    )
    defaults = {
        **_SLIC.defaults,
        "color_space": "auto",
        "spacing_x": 1.0,
        "spacing_y": 1.0,
        "mask_alignment": "same_frame",
    }
    parameter_choices = {
        **_SLIC.parameter_choices,
        "color_space": ("auto", "lab", "rgb"),
        "mask_alignment": ("same_frame", "pixel_grid"),
    }
    parameter_ranges = {
        **_SLIC.parameter_ranges,
        "spacing_x": NumericRange(1e-6, 1e6),
        "spacing_y": NumericRange(1e-6, 1e6),
    }
    parameter_help = {
        **_SLIC.parameter_help,
        "color_space": "Auto uses Lab for RGB/BGR(A) and scalar intensities for gray.",
        "spacing_x": "Distance between columns.",
        "spacing_y": "Distance between rows.",
        "mask_alignment": "Pixel grid accepts an independently loaded, aligned mask.",
    }
    input_help = {
        "image": "Grayscale or RGB/BGR(A). Alpha is excluded from clustering.",
        "mask": "Seed and assign segments inside nonzero samples of this optional uint8 mask.",
        "region": "Restrict segmentation to this region. Intersects a wired mask.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_outputs = ["labels", "boundaries", "count"]

    def process(self, inputs):
        source, p = inputs["image"], self.parameters
        _check_grid(source.shape[:2])
        samples = image_value(source, require_finite=False)
        color = samples.ndim == 3
        if color:
            order = image_format(source)
            if order not in ("rgb", "rgba", "bgr", "bgra"):
                raise ValidationError("Convert HSV/Lab to RGB or extract a grayscale channel")
            samples = samples[..., :3]
            if order.startswith("bgr"):
                samples = samples[..., ::-1]
        elif p["color_space"] != "auto":
            raise ValidationError("Use Auto color space on a grayscale input", "color_space")

        same_frame = p["mask_alignment"] == "same_frame"
        if same_frame and "mask" in inputs:
            _check_mask_ticket(self)
        selection = selection_mask(inputs, source, match_mask_frame=same_frame)
        mask = selection != 0 if selection is not None else None
        labels, boundaries, count, info = _slic_maps(
            samples,
            mask,
            (p["spacing_y"], p["spacing_x"]),
            p,
            channel_axis=-1 if color else None,
            convert2lab=color and p["color_space"] != "rgb",
        )
        preview = label_color_map(labels - info["background_label"])
        drawings = {"boundaries": _boundary_drawing(boundaries)} if self.generate_graphics else {}
        return Result(
            dict(
                labels=labels,
                boundaries=boundaries,
                count=count,
                image=source,
                preview=preview,
                info=info,
            ),
            drawings=drawings,
            message=f"{count} superpixels in {info['active_samples']} pixels",
        )


def _scalar_volume(value):
    volume = require_medical(value)
    if (
        volume.GetDimension() != 3
        or volume.GetNumberOfComponentsPerPixel() != 1
        or "vector" in volume.GetPixelIDTypeAsString().lower()
    ):
        raise ValidationError("SLIC volume requires a scalar 3D SimpleITK image and mask")
    return volume


class SLICVolume(_SLIC):
    type_id, title = "skimage.slic_volume", "SLIC supervoxels"
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (
        Port("labels", "sitk"),
        Port("boundaries", "sitk"),
        Port("count", "integer"),
        Port("info", "data"),
    )
    defaults = {**_SLIC.defaults, "sigma_z": 0.0, "mask_alignment": "same_ticket"}
    parameter_choices = {
        **_SLIC.parameter_choices,
        "mask_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_ranges = {**_SLIC.parameter_ranges, "sigma_z": NumericRange(0, 32)}
    parameter_help = {
        **_SLIC.parameter_help,
        "sigma_z": "Per-axis Gaussian sigma in slice samples.",
        "mask_alignment": "Physical grid permits a separate mask on the same geometry.",
    }
    input_help = {
        "image": "Scalar 3D SimpleITK intensity volume. Uses the stored XYZ spacing.",
        "mask": "Optional aligned volume. Positive integer voxels enable segmentation.",
    }

    def process(self, inputs):
        source = _scalar_volume(inputs["image"])
        _check_grid(source.GetSize())
        sitk = sitk_module()
        mask = None
        if "mask" in inputs:
            operand = _scalar_volume(inputs["mask"])
            if not same_geometry(source, operand):
                raise ValidationError("SLIC volume mask needs the image physical grid")
            if self.parameters["mask_alignment"] == "same_ticket":
                _check_mask_ticket(self)
            values = sitk.GetArrayViewFromImage(operand)
            if values.dtype.kind not in "iu" or int(values.min()) < 0:
                raise ValidationError("SLIC volume mask must contain nonnegative integer voxels")
            mask = values != 0
        samples = sitk.GetArrayViewFromImage(source)
        labels, boundaries, count, info = _slic_maps(
            samples, mask, source.GetSpacing()[::-1], self.parameters
        )

        def wrap(data):
            native = sitk.GetImageFromArray(data)
            native.CopyInformation(source)
            return MedicalImage(native, self.input_payloads["image"].copy())

        return Result(
            dict(labels=wrap(labels), boundaries=wrap(boundaries), count=count, info=info),
            message=f"{count} supervoxels in {info['active_samples']} voxels",
        )
