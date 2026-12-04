"""Raster convex hulls for binary images and calibrated scalar volumes."""

from abc import ABC, abstractmethod

import numpy as np
from scipy.ndimage import find_objects
from scipy.spatial import ConvexHull, QhullError

from .active_contours import _boundary_drawing
from .core import Block, Port, Result
from .label_measurement import check_label_plane
from .parameter_validation import NumericRange, ValidationError
from .selection import selection_mask
from .simpleitk_image import MedicalImage, require_medical, sitk_module
from .skimage_morphology import _IMAGE_SELECTION_INPUTS, _morphology_module

_MAX_OBJECTS = 4096
_MAX_OBJECT_BOX_PIXELS = 40_000_000
_MAX_VOLUME_SAMPLES = 1_000_000
_MAX_FACET_VOXELS = 80_000_000


def _binary(array):
    return (array != 0).astype(np.uint8) * 255


def _box_size(box):
    height, width = box
    return (height.stop - height.start) * (width.stop - width.start)


def _have_area(foreground):
    xy = np.argwhere(foreground)
    if len(xy) < 3:
        return False
    vectors = xy - xy[0]
    y, x = vectors[-1]
    return bool(np.any(vectors[:, 0] * x != vectors[:, 1] * y))


class _Hull2D(Block, ABC):
    category = block_type = "Image processing"
    subtype = "Morphology"
    process_inputs_readonly = preview_safe = parallel_safe = True
    payload_reference = "image"
    inputs = _IMAGE_SELECTION_INPUTS
    outputs = (
        Port("mask", visual_type="mask"),
        Port("added", visual_type="mask"),
        Port("info", "data"),
    )
    defaults = {"clip_to_selection": False}
    parameter_help = {
        "clip_to_selection": "Clip the raster to the input selection after fitting the hull.",
    }
    input_help = {
        "image": "Binary or single-channel integer mask. Nonzero samples contribute to the hull.",
        "mask": "Optional uint8 selection of input foreground samples.",
        "region": "Optional geometry selecting foreground samples. Intersects a wired mask.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["clip_to_selection"]) is not bool:
            raise ValidationError("Clip to selection must be on or off", "clip_to_selection")

    @abstractmethod
    def _fit(self, morphology, foreground):
        """Return a binary hull, optional overlap mask, and information."""

    def process(self, inputs):
        source = inputs["image"]
        data = np.asarray(source)
        if data.dtype == np.bool_:
            data = data.astype(np.uint8)
        check_label_plane(data)
        foreground = data != 0
        selection = selection_mask(inputs, source)
        if selection is not None:
            foreground &= selection != 0
        hull, overlap, info = self._fit(_morphology_module(), foreground)
        if selection is not None and self.parameters["clip_to_selection"]:
            hull &= selection != 0
            if overlap is not None:
                overlap &= selection != 0
        info.update(
            source_pixels=int(np.count_nonzero(foreground)),
            hull_pixels=int(np.count_nonzero(hull)),
        )
        added = hull & ~foreground
        info["added_pixels"] = int(np.count_nonzero(added))
        mask = _binary(hull)
        outputs = {"mask": mask, "added": _binary(added), "info": info}
        if overlap is not None:
            info["overlap_pixels"] = int(np.count_nonzero(overlap))
            outputs["overlap"] = _binary(overlap)
        return Result(
            outputs,
            drawings={"hull": _boundary_drawing(mask)} if self.generate_graphics else {},
            message=f"Hull contains {info['hull_pixels']} pixels",
        )


class ConvexHullImage(_Hull2D):
    type_id, title = "skimage.convex_hull_image", "Convex hull of mask"
    defaults = {**_Hull2D.defaults, "offset_coordinates": True, "include_borders": True}
    parameter_help = {
        **_Hull2D.parameter_help,
        "offset_coordinates": "Include half-pixel offsets along each axis when fitting.",
        "include_borders": "Include samples exactly on polygon edges and vertices.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        for name in ("offset_coordinates", "include_borders"):
            if type(p[name]) is not bool:
                raise ValidationError("Use an on/off value", name)

    def _fit(self, morphology, foreground):
        p = self.parameters
        occupied = foreground.any()
        degenerate = bool(occupied and not p["offset_coordinates"] and not _have_area(foreground))
        if not occupied or degenerate:
            hull = np.zeros_like(foreground)
        else:
            hull = morphology.convex_hull_image(
                foreground,
                offset_coordinates=p["offset_coordinates"],
                include_borders=p["include_borders"],
            )
        return hull, None, {"degenerate": degenerate}


class ConvexHullObjects(_Hull2D):
    type_id, title = "skimage.convex_hull_object", "Convex hulls of connected objects"
    outputs = (*_Hull2D.outputs, Port("overlap", visual_type="mask"))
    defaults = {**_Hull2D.defaults, "connectivity": "8"}
    parameter_choices = {"connectivity": ("4", "8")}
    parameter_help = {
        **_Hull2D.parameter_help,
        "connectivity": "Use 4-neighbor or 8-neighbor connectivity to identify input objects.",
    }

    def _fit(self, morphology, foreground):
        rank = 1 if self.parameters["connectivity"] == "4" else 2
        labels, count = morphology.label(foreground, connectivity=rank, return_num=True)
        if count > _MAX_OBJECTS:
            raise ValidationError("Too many objects for convex hulls. Narrow or clean the input")
        boxes = find_objects(labels, max_label=count)
        if sum(_box_size(box) for box in boxes) > _MAX_OBJECT_BOX_PIXELS:
            raise ValidationError("Object boxes exceed the convex hull work limit")

        hull, overlap = np.zeros_like(foreground), np.zeros_like(foreground)
        # Work in each object's bounding box. Integer sample centers outside that
        # box cannot fall inside its hull with the native half-pixel offsets.
        for label, box in enumerate(boxes, start=1):
            component = labels[box] == label
            solid = component if component.all() else morphology.convex_hull_image(component)
            overlap[box] |= hull[box] & solid
            hull[box] |= solid
        return hull, overlap, {"object_count": int(count)}


class ConvexHullVolume(Block):
    type_id, title = "skimage.convex_hull_volume", "Convex hull of volume mask"
    category = block_type = "Image processing"
    subtype = "Morphology"
    payload_reference = "image"
    process_inputs_readonly = preview_safe = parallel_safe = True
    inputs = (Port("image", "sitk"),)
    outputs = (Port("mask", "sitk"), Port("added", "sitk"), Port("info", "data"))
    defaults = {"offset_coordinates": True, "tolerance": 1e-10}
    parameter_ranges = {"tolerance": NumericRange(0, 0.1)}
    parameter_help = {
        "offset_coordinates": "Use half-voxel offsets along the grid axes.",
        "tolerance": "Tolerance in voxel coordinates for accepting centers near a hull facet.",
    }
    input_help = {"image": "Scalar 3D SimpleITK integer mask. Nonzero voxels contribute."}

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["offset_coordinates"]) is not bool:
            raise ValidationError("Offset coordinates must be on or off", "offset_coordinates")

    def process(self, inputs):
        source = require_medical(inputs["image"])
        if (
            source.GetDimension() != 3
            or source.GetNumberOfComponentsPerPixel() != 1
            or "vector" in source.GetPixelIDTypeAsString().lower()
        ):
            raise ValidationError("A volume hull requires a scalar 3D SimpleITK image")
        sitk = sitk_module()
        values = sitk.GetArrayViewFromImage(source)
        if values.dtype.kind not in "iu":
            raise ValidationError("A volume hull requires integer mask samples")
        if values.size > _MAX_VOLUME_SAMPLES:
            raise ValidationError("Convex hull volumes support up to one million voxels")
        foreground = values != 0
        coords = np.argwhere(foreground)
        hull = np.zeros_like(foreground)
        degenerate = False
        morphology = _morphology_module()
        p = self.parameters
        if len(coords):
            try:
                center_hull = ConvexHull(coords) if len(coords) >= 4 else None
            except QhullError:
                center_hull = None
            degenerate = center_hull is None
            if not degenerate:
                box = tuple(
                    slice(int(a), int(b) + 1)
                    for a, b in zip(coords.min(axis=0), coords.max(axis=0), strict=True)
                )
                crop = foreground[box]
                # In 3D a triangulation has fewer than twice as many facets as vertices.
                # Half-voxel offsets expand each initial vertex into at most six vertices.
                facet_bound = (
                    12 * len(center_hull.vertices)
                    if p["offset_coordinates"]
                    else (len(center_hull.simplices))
                )
                if crop.size * facet_bound > _MAX_FACET_VOXELS:
                    raise ValidationError(
                        "Reduce the volume or hull complexity to fit the work limit"
                    )
                hull[box] = morphology.convex_hull_image(
                    crop, offset_coordinates=p["offset_coordinates"], tolerance=p["tolerance"]
                )

        def output(mask):
            native = sitk.GetImageFromArray(mask.astype(np.uint8))
            native.CopyInformation(source)
            return MedicalImage(native, self.input_payloads["image"].copy())

        added = hull & ~foreground
        info = {
            "hull_voxels": int(np.count_nonzero(hull)),
            "added_voxels": int(np.count_nonzero(added)),
            "source_voxels": len(coords),
            "degenerate": degenerate,
        }
        return Result(
            {"mask": output(hull), "added": output(added), "info": info},
            message=f"Hull contains {info['hull_voxels']} voxels",
        )
