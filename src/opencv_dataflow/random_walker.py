"""Bounded random walker segmentation for images and calibrated scalar volumes."""

import importlib
import math
import warnings

import numpy as np
from scipy import ndimage

from .core import Block, Port, Result
from .images import ImageArray, image_format
from .label_measurement import check_label_plane
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, FlowGroup, ValuePacket, require_same_frame
from .processing import image_value
from .selection import selection_mask
from .simpleitk_image import MedicalImage, require_medical, same_geometry, sitk_module
from .skimage_labels import _segmentation_module
from .tickets import ticket_key

_MAX_SAMPLES = 250_000
_MAX_PROBABILITY_SAMPLES = 2_000_000
_MAX_CLASSES = 16
_UNKNOWN_LIMITS = {2: (30_000, 120_000), 3: (10_000, 60_000)}


def _check_grid(shape):
    if min(shape) < 2 or max(shape) > 4096 or math.prod(shape) > _MAX_SAMPLES:
        raise ValidationError("Random walker needs axes of 2–4096 and at most 250000 samples")


def _native_probabilities(work, seeds, ids, domain, unknown, spacing, channel_axis, p):
    segmentation = _segmentation_module()
    mode = p["mode"]
    if mode == "cg_mg":
        try:
            importlib.import_module("pyamg")
        except ImportError as exc:
            raise ValidationError("Install PyAMG to use the cg_mg solver", "mode") from exc
    solver_markers = np.full(seeds.shape, -1, dtype=np.int32)
    solver_markers[unknown] = 0
    fixed = domain & (seeds > 0)
    solver_markers[fixed] = np.searchsorted(ids, seeds[fixed]) + 1

    from skimage.util import img_as_float

    data = img_as_float(work).astype(np.float64, copy=True)
    values = data[domain]
    data[~domain] = values.mean(axis=0)
    beta = float(p["beta"])
    if np.std(data) <= np.finfo(np.float64).tiny:
        # Uniform intensities imply equal weights. Native divides by the
        # standard deviation, so use beta zero with an unused intensity scale.
        data.fill(0)
        data.flat[0], beta = 1, 0.0
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error",
                message=(
                    r'Conjugate gradient convergence|The probability range|"cg_mg" not available'
                ),
            )
            full = segmentation.random_walker(
                data,
                solver_markers,
                beta=beta,
                mode=mode,
                tol=float(p["tolerance"]),
                copy=False,
                return_full_prob=True,
                spacing=spacing,
                prob_tol=float(p["probability_tolerance"]),
                channel_axis=channel_axis,
            )
    except Warning as exc:
        raise ValidationError(f"Random walker solver: {exc}") from exc
    probabilities = full[:, unknown]
    if not np.isfinite(probabilities).all():
        raise ValidationError("Random walker produced nonfinite probabilities")
    total = probabilities.sum(axis=0)
    tolerance = max(float(p["probability_tolerance"]), 10 * float(p["tolerance"]))
    if np.any(np.abs(total - 1) > tolerance):
        raise ValidationError("Random walker probabilities did not sum to one within tolerance")
    np.clip(probabilities, 0, 1, out=probabilities)
    return probabilities / probabilities.sum(axis=0)


def _walk(image, markers, p, spacing, channel_axis):
    if not all(1e-9 <= value <= 1e6 for value in spacing):
        raise ValidationError("Random walker spacing must be between 1e-9 and 1e6")
    seeded = markers > 0
    ids = np.unique(markers[seeded])
    if not 1 <= len(ids) <= _MAX_CLASSES:
        raise ValidationError("Supply positive markers for 1 to 16 classes inside the active area")
    if markers.size * len(ids) > _MAX_PROBABILITY_SAMPLES:
        raise ValidationError("Random walker class-by-sample count exceeds 2 million")
    reachable = ndimage.binary_propagation(seeded, mask=markers >= 0)
    unknown = (markers == 0) & reachable
    count = int(np.count_nonzero(unknown))
    limits = _UNKNOWN_LIMITS[markers.ndim]
    if count > limits[0 if p["mode"] == "bf" else 1]:
        raise ValidationError("Random walker exceeds this solver's unknown-sample limit", "mode")
    active_data = image[reachable]
    if (
        not np.isfinite(active_data).all()
        or np.min(active_data) < -1e6
        or np.max(active_data) > 1e6
    ):
        raise ValidationError("Active intensities must be finite and within +/-1e6")

    labels = np.full(markers.shape, -1, dtype=np.int32)
    labels[seeded] = markers[seeded]
    planes = np.zeros((len(ids), *markers.shape), dtype=np.float32) if p["probabilities"] else None
    if planes is not None:
        for plane, label in zip(planes, ids, strict=True):
            plane[markers == label] = 1
    if count:
        # Preserve seeds on islands that contain no unknown samples. Removing
        # those islands from the actual solve also removes zero-RHS classes.
        domain = ndimage.binary_propagation(unknown, mask=reachable)
        solver_ids = np.unique(markers[seeded & domain])
        if len(solver_ids) == 1:
            labels[unknown] = solver_ids[0]
            if planes is not None:
                planes[np.searchsorted(ids, solver_ids[0])][unknown] = 1
        else:
            estimates = _native_probabilities(
                image, markers, solver_ids, domain, unknown, spacing, channel_axis, p
            )
            labels[unknown] = solver_ids[np.argmax(estimates, axis=0)]
            if planes is not None:
                for index, values in zip(np.searchsorted(ids, solver_ids), estimates, strict=True):
                    planes[index][unknown] = values
    return labels, ids, planes, int(np.count_nonzero((markers == 0) & ~reachable))


class _RandomWalker(Block):
    category = block_type = "Image processing"
    subtype = "Segmentation"
    process_inputs_readonly = True
    payload_reference = "image"
    defaults = {
        "mode": "cg_j",
        "beta": 130.0,
        "tolerance": 1e-5,
        "probability_tolerance": 1e-3,
        "probabilities": False,
    }
    parameter_choices = {"mode": ("cg_j", "bf", "cg", "cg_mg")}
    parameter_ranges = {
        "beta": NumericRange(0, 1e6),
        "tolerance": NumericRange(1e-12, 0.01),
        "probability_tolerance": NumericRange(1e-12, 0.01),
    }
    parameter_help = {
        "mode": "Jacobi-preconditioned CG, direct LU, plain CG, or PyAMG-preconditioned CG.",
        "beta": "Higher values impede diffusion across gradients. Zero uses equal weights.",
        "tolerance": "Relative residual tolerance for conjugate gradient modes.",
        "probability_tolerance": "Maximum solver excursion beyond the [0, 1] probability range.",
        "probabilities": "Emit one probability plane per original class ID, in ascending ID order.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["probabilities"]) is not bool:
            raise ValidationError("Probabilities must be on or off", "probabilities")

    def _result(self, solved, wrap_labels, wrap_probability):
        labels, ids, planes, unreachable = solved
        probabilities = NO_VALUE
        if planes is not None:
            payload = self.input_payloads["image"]
            probabilities = FlowGroup(
                tuple(
                    ValuePacket(wrap_probability(plane), {**payload, "class_id": int(label)})
                    for plane, label in zip(planes, ids, strict=True)
                ),
                tuple(str(label) for label in ids),
            )
        return Result(
            {
                "labels": wrap_labels(labels),
                "probabilities": probabilities,
                "info": {"class_ids": ids.tolist(), "unreachable_samples": unreachable},
            },
            message=f"{len(ids)} marker classes · {unreachable} unreachable samples",
        )


class RandomWalker(_RandomWalker):
    type_id, title = "skimage.random_walker", "Random walker segmentation"
    process_inputs_readonly = True
    inputs = (
        Port("image"),
        Port("markers"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("labels"), Port("probabilities", "any", required=False), Port("info", "data"))
    defaults = {
        **_RandomWalker.defaults,
        "spacing_y": 1.0,
        "spacing_x": 1.0,
        "marker_alignment": "same_frame",
        "channel_axis": "auto",
    }
    parameter_choices = {
        **_RandomWalker.parameter_choices,
        "marker_alignment": ("same_frame", "pixel_grid"),
        "channel_axis": ("auto", "none", "last"),
    }
    parameter_ranges = {
        **_RandomWalker.parameter_ranges,
        "spacing_y": NumericRange(1e-9, 1e6),
        "spacing_x": NumericRange(1e-9, 1e6),
    }
    parameter_help = {
        **_RandomWalker.parameter_help,
        "spacing_y": "Distance between adjacent rows.",
        "spacing_x": "Distance between adjacent columns.",
        "marker_alignment": "Pixel grid accepts an independently loaded, already aligned raster.",
        "channel_axis": "Auto detects monochrome or last-axis color channels. Alpha is excluded.",
    }
    input_help = {
        "markers": "Integer plane. Positive values are fixed class IDs, zero is unknown, "
        "and negative values are inactive. Watershed Seeds can supply editable markers.",
        "mask": "Nonzero pixels are eligible for segmentation. Outside pixels are inactive.",
        "region": "Optional eligible region, intersected with a wired mask.",
    }

    def process(self, inputs):
        source, markers = inputs["image"], inputs["markers"]
        check_label_plane(markers)
        if source.shape[:2] != markers.shape:
            raise ValidationError("Image and markers must have matching dimensions")
        _check_grid(markers.shape)
        p = self.parameters
        if p["marker_alignment"] == "same_frame":
            require_same_frame((source, markers), message="Image and markers must share a frame")
            _check_tickets(self)
        array = image_value(source, require_finite=False)
        color = array.ndim == 3
        if color and image_format(source) not in ("rgb", "bgr", "rgba", "bgra"):
            raise ValidationError("Convert HSV/Lab to grayscale or RGB/BGR before random walker")
        if p["channel_axis"] not in ("auto", "last" if color else "none"):
            raise ValidationError("Channel axis disagrees with the image layout", "channel_axis")
        seeds = np.asarray(markers, dtype=np.int32).copy()
        scope = selection_mask(inputs, source)
        if scope is not None:
            seeds[scope == 0] = -1
        solved = _walk(
            array[..., :3] if color else array,
            seeds,
            p,
            (float(p["spacing_y"]), float(p["spacing_x"])),
            -1 if color else None,
        )
        return self._result(solved, lambda labels: labels, lambda plane: ImageArray(plane, "gray"))


def _check_tickets(block):
    image_ticket, seed_ticket = (
        block.input_payloads[name].get("ticket") for name in ("image", "markers")
    )
    if (
        image_ticket is not None
        and seed_ticket is not None
        and ticket_key(image_ticket) != ticket_key(seed_ticket)
    ):
        raise ValidationError("Image and markers have different tickets")


class RandomWalkerVolume(_RandomWalker):
    type_id, title = "skimage.random_walker_volume", "Random walker volume"
    process_inputs_readonly = True
    inputs = (Port("image", "sitk"), Port("markers", "sitk"))
    outputs = (
        Port("labels", "sitk"),
        Port("probabilities", "any", required=False),
        Port("info", "data"),
    )
    defaults = {**_RandomWalker.defaults, "marker_alignment": "same_ticket"}
    parameter_choices = {
        **_RandomWalker.parameter_choices,
        "marker_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_help = {
        **_RandomWalker.parameter_help,
        "marker_alignment": "Physical grid allows independently loaded markers on the same "
        "physical grid. Same ticket also checks known ticket identities.",
    }
    input_help = {
        "image": "Scalar 3D SimpleITK intensity image. Uses its physical voxel spacing.",
        "markers": "Scalar integer volume on the same physical grid. Positive IDs are fixed, "
        "zero is unknown, and negative values are inactive.",
    }

    def process(self, inputs):
        image = require_medical(inputs["image"])
        markers = require_medical(inputs["markers"])
        if any(
            x.GetDimension() != 3
            or x.GetNumberOfComponentsPerPixel() != 1
            or "vector" in x.GetPixelIDTypeAsString()
            for x in (image, markers)
        ):
            raise ValidationError("Random walker volume requires scalar 3D images")
        if not same_geometry(image, markers):
            raise ValidationError("Image and markers must share the same physical grid")
        _check_grid(image.GetSize())
        if self.parameters["marker_alignment"] == "same_ticket":
            _check_tickets(self)
        sitk = sitk_module()
        seeds = sitk.GetArrayViewFromImage(markers)
        if (
            seeds.dtype.kind not in "iu"
            or int(seeds.min()) < -(2**31)
            or int(seeds.max()) > 2**31 - 1
        ):
            raise ValidationError("Volume markers must contain int32-compatible integer IDs")
        solved = _walk(
            sitk.GetArrayViewFromImage(image),
            seeds.astype(np.int32, copy=False),
            self.parameters,
            tuple(reversed(image.GetSpacing())),
            None,
        )

        def wrap(array):
            native = sitk.GetImageFromArray(array)
            native.CopyInformation(image)
            return MedicalImage(native, self.input_payloads["image"].copy())

        return self._result(solved, wrap, wrap)
