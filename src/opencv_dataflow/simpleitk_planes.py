"""Shared sampling for graph planes and the linked medical volume viewer."""

import numpy as np

from .parameter_validation import ValidationError
from .simpleitk_image import medical_display, pixel_types, same_geometry, sitk_module

ORTHOGONAL_AXES = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
_LABEL_COLOR_BGR = np.array([32, 180, 255], np.float64)


def review_plane_geometry(center, u, v, size, spacing):
    width, height = size
    origin = center - (u * ((width - 1) / 2) + v * ((height - 1) / 2)) * spacing
    if not np.isfinite(origin).all() or not np.isfinite(spacing * max(width, height)):
        raise ValidationError("Review plane exceeds the finite coordinate range", "pixel_spacing")
    return {
        "center_xyz": center.tolist(),
        "origin_xyz": origin.tolist(),
        "column_step_xyz": (u * spacing).tolist(),
        "row_step_xyz": (v * spacing).tolist(),
        "size_xy": [width, height],
        "pixel_spacing": spacing,
    }


def validate_review_labels(labels, volume):
    if labels is not None and (
        not same_geometry(labels, volume)
        or labels.GetPixelIDTypeAsString().startswith("vector")
        or pixel_types()[labels.GetPixelID()].kind not in "iu"
    ):
        raise ValidationError(
            "Labels must be scalar integers on the volume's physical grid", "labels"
        )


def sample_review_plane(volume, labels, plane, display, *, work_units=None):
    """Sample a one-slice physical grid and color the selected label, if supplied."""
    sitk = sitk_module()
    spacing = plane["pixel_spacing"]
    u = np.asarray(plane["column_step_xyz"]) / spacing
    v = np.asarray(plane["row_step_xyz"]) / spacing
    basis = np.column_stack((u, v, np.cross(u, v)))
    operator = sitk.ResampleImageFilter()
    if work_units is not None:
        operator.SetNumberOfWorkUnits(work_units)
    operator.SetSize([*plane["size_xy"], 1])
    operator.SetOutputOrigin(plane["origin_xyz"])
    operator.SetOutputDirection(basis.ravel().tolist())
    operator.SetOutputSpacing([spacing, spacing, 1.0])
    operator.SetOutputPixelType(sitk.sitkFloat64)
    linear = display["interpolation"] == "linear"
    operator.SetInterpolator(sitk.sitkLinear if linear else sitk.sitkNearestNeighbor)
    samples = sitk.GetArrayFromImage(operator.Execute(volume))[0]
    color = np.repeat(medical_display(samples, display["window"])[..., None], 3, axis=2)
    mask = None
    if labels is not None:
        operator.SetInterpolator(sitk.sitkNearestNeighbor)
        section = sitk.GetArrayFromImage(operator.Execute(labels))[0]
        foreground = section == display["label"]
        opacity = display["label_opacity"]
        color[foreground] = np.rint((1 - opacity) * color[foreground] + opacity * _LABEL_COLOR_BGR)
        mask = foreground.astype(np.uint8) * 255
    return samples, color, mask
