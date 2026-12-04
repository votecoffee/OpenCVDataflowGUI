"""Region measurements on calibrated SimpleITK label volumes."""

import math

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_image import geometry, same_geometry, sitk_module
from .skimage_histogram_match import _volume_array, _volume_selection
from .skimage_regions import INSTALL, MAX_ROI_WORK
from .tickets import ticket_key


def _measure_region(prop, label, low, high, spacing, direction, origin, with_intensity):
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        centroid = np.asarray(prop.centroid)[::-1]
        # Native coordinates are ZYX, scaled along the image axes.
        tensor = direction @ prop.inertia_tensor[::-1, ::-1] @ direction.T
        row = {
            "label": label,
            "voxel_count": int(prop.num_pixels),
            "volume": float(prop.area),
            "bbox_min_xyz": low.tolist(),
            "bbox_stop_xyz": high.tolist(),
            "bbox_size_physical_xyz": ((high - low) * spacing).tolist(),
            "centroid_index_xyz": (centroid / spacing).tolist(),
            "centroid_physical_xyz": (origin + direction @ centroid).tolist(),
            "inertia_tensor_physical_xyz": tensor.tolist(),
            "inertia_eigenvalues": [float(value) for value in prop.inertia_tensor_eigvals],
            "axis_major_length": float(prop.axis_major_length),
            "axis_minor_length": float(prop.axis_minor_length),
            "extent": float(prop.extent),
        }
        if with_intensity:
            row["intensity"] = {
                "minimum": float(prop.intensity_min),
                "maximum": float(prop.intensity_max),
                "mean": float(prop.intensity_mean),
                "median": float(prop.intensity_median),
                "standard_deviation": float(prop.intensity_std),
            }
    return row


class VolumeRegionProperties(Block):
    type_id, title = "skimage.region_properties_volume", "Measure volume regions"
    category = block_type = "Inspection"
    subtype = "Measurements"
    description = "Measure size, location, and inertia of labeled 3D regions in calibrated units."
    inputs = (
        Port("labels", "sitk"),
        Port("intensity_image", "sitk", required=False, required_when_connected=True),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("labels", "sitk"), Port("measurements", "data"), Port("count", "integer"))
    defaults = {
        "ignored_labels": [-1, 0],
        "units": "source units",
        "intensity_alignment": "same_ticket",
        "maximum_regions": 1000,
        "cache": True,
    }
    parameter_ranges = {"maximum_regions": NumericRange(1, 10000, whole=True)}
    parameter_choices = {"intensity_alignment": ("same_ticket", "physical_grid")}
    parameter_help = {
        "ignored_labels": "Source IDs excluded from measurements. All other IDs are retained.",
        "units": "Length unit for the existing grid calibration, such as mm. Does not rescale.",
        "intensity_alignment": (
            "Both modes require the same physical grid. Same ticket also checks known tickets."
        ),
        "maximum_regions": "Maximum distinct measured label IDs.",
        "cache": "Cache native intermediate properties during this invocation.",
    }
    input_help = {
        "labels": "Scalar 3D integer labels. Label binary volumes before measuring.",
        "intensity_image": "Optional same-grid scalar volume for raw-sample intensity statistics.",
        "mask": "Optional same-grid selection. Only selected voxels contribute to measurements.",
    }
    output_help = {
        "labels": "Original calibrated label volume with its source IDs.",
        "measurements": "Per-label XYZ geometry, physical volume and inertia, and intensity.",
        "count": "Number of measured label IDs.",
    }
    payload_reference = "labels"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        ignored = p["ignored_labels"]
        if (
            not isinstance(ignored, list)
            or len(ignored) > 256
            or any(type(value) is not int or not -(2**31) <= value < 2**32 for value in ignored)
        ):
            raise ValidationError("Ignored labels must be up to 256 integer IDs", "ignored_labels")
        units = p["units"]
        if not isinstance(units, str) or not units.strip() or len(units) > 64:
            raise ValidationError("Enter a length unit of up to 64 characters", "units")
        if type(p["cache"]) is not bool:
            raise ValidationError("Cache must be on or off", "cache")

    def process(self, inputs):
        try:
            from skimage.measure import regionprops
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc

        sitk, p = sitk_module(), self.parameters
        source, labels = _volume_array(inputs["labels"], sitk)
        if labels.dtype.kind not in "iu":
            raise ValidationError("Volume measurements require integer labels")
        mask = _volume_selection(inputs.get("mask"), source, sitk)
        selected = ~np.isin(labels, np.asarray(p["ignored_labels"], dtype=np.int64))
        if mask is not None:
            selected &= mask
        # regionprops locates regions by ID, so compact sparse source labels first.
        ids, inverse = np.unique(labels[selected], return_inverse=True)
        if ids.size > p["maximum_regions"]:
            raise ValidationError("Too many measured regions; tighten the mask or label selection")
        dense = np.zeros(labels.shape, dtype=np.int32)
        dense[selected] = inverse + 1

        intensity = None
        if "intensity_image" in inputs:
            native, intensity = _volume_array(inputs["intensity_image"], sitk)
            if not same_geometry(source, native):
                raise ValidationError(
                    "Intensity and labels must share the same physical voxel grid"
                )
            a, b = (self.input_payloads[key].get("ticket") for key in ("labels", "intensity_image"))
            if p["intensity_alignment"] == "same_ticket" and a is not None and b is not None:
                if ticket_key(a) != ticket_key(b):
                    raise ValidationError("Intensity and labels have different tickets")
            intensity = intensity.astype(np.float64, copy=False)

        grid = geometry(source)
        spacing = np.asarray(grid["spacing_xyz"])
        direction = np.asarray(grid["direction_xyz"]).reshape(3, 3)
        origin = np.asarray(grid["origin_xyz"])
        voxel_volume = math.prod(grid["spacing_xyz"])
        if not math.isfinite(voxel_volume) or voxel_volume <= 0:
            raise ValidationError("Voxel volume is outside the finite numeric range")
        props = regionprops(dense, intensity, cache=p["cache"], spacing=spacing[::-1])
        work, rows = 0, []
        for prop in props:
            low, high = np.reshape(prop.bbox, (2, 3))[:, ::-1]
            work += math.prod((high - low).tolist())
            if work > MAX_ROI_WORK:
                raise ValidationError("Volume region bounding boxes exceed the work budget")
            ident = int(ids[prop.label - 1])
            try:
                rows.append(
                    _measure_region(
                        prop, ident, low, high, spacing, direction, origin, intensity is not None
                    )
                )
            except (FloatingPointError, np.linalg.LinAlgError) as exc:
                raise ValidationError(
                    f"Region {ident} exceeds the finite measurement range"
                ) from exc
        return Result(
            {
                "labels": inputs["labels"],
                "measurements": {
                    "model": "skimage_volume_region_properties_v1",
                    "grid": grid,
                    "length_unit": p["units"].strip(),
                    "voxel_volume": voxel_volume,
                    "rows": rows,
                },
                "count": len(rows),
            },
            message=f"Measured {len(rows):,} volume regions",
        )
