"""Native SimpleITK shape and intensity measurements on calibrated labels."""

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_alignment import aligned_medical_input, require_integer_labels
from .simpleitk_coordinates import MEDICAL_COORDINATE_MODEL, medical_frame_id
from .simpleitk_image import geometry, require_medical, sitk_module
from .simpleitk_label_data import (
    MAX_LABELS,
    compact_labels,
    discover_labels,
    validate_label_settings,
)
from .simpleitk_label_inputs import chunks


def _shape_row(shape, ident, label, image, *, perimeter, oriented_box):
    n = image.GetDimension()
    bbox = list(shape.GetBoundingBox(ident))
    physical = list(shape.GetCentroid(ident))
    metrics = {
        "sample_count": int(shape.GetNumberOfPixels(ident)),
        "physical_size": float(shape.GetPhysicalSize(ident)),
        "samples_on_image_border": int(shape.GetNumberOfPixelsOnBorder(ident)),
    }
    if perimeter:
        metrics["perimeter_estimate" if n == 2 else "surface_area_estimate"] = float(
            shape.GetPerimeter(ident)
        )
    coordinates = {
        "centroid_physical_xyz": physical,
        "centroid_index_xyz": list(image.TransformPhysicalPointToContinuousIndex(physical)),
        "bbox_start_index_xyz": bbox[:n],
        "bbox_size_xyz": bbox[n:],
        "principal_moments": list(shape.GetPrincipalMoments(ident)),
        "principal_axes_xyz": np.array(shape.GetPrincipalAxes(ident)).reshape(n, n).tolist(),
    }
    if oriented_box:
        coordinates["oriented_box"] = {
            "origin_xyz": list(shape.GetOrientedBoundingBoxOrigin(ident)),
            "side_lengths": list(shape.GetOrientedBoundingBoxSize(ident)),
            "vertices_xyz": (
                np.array(shape.GetOrientedBoundingBoxVertices(ident)).reshape(-1, n).tolist()
            ),
        }
    return {"id": label, "geometry": coordinates, "metrics": metrics}


def _intensity_row(stats, ident):
    return {
        "minimum": float(stats.GetMinimum(ident)),
        "maximum": float(stats.GetMaximum(ident)),
        "sum": float(stats.GetSum(ident)),
        "mean": float(stats.GetMean(ident)),
        "histogram_median": float(stats.GetMedian(ident)),
        "sample_variance": float(stats.GetVariance(ident)),
        "sample_standard_deviation": float(stats.GetStandardDeviation(ident)),
    }


class MedicalLabelStatistics(Block):
    type_id, title = "sitk.label_statistics", "Measure medical label shape and intensity"
    category, block_type, subtype = "SimpleITK", "Image processing", "Measurements"
    description = (
        "Measure each selected label in physical units, with optional intensity statistics."
    )
    inputs = (
        Port("labels", "sitk"),
        Port("intensity", "sitk", required=False, required_when_connected=True),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (
        Port("labels", "sitk"),
        Port("measurements", "data"),
        Port("centroids", "data"),
        Port("count", "integer"),
    )
    payload_reference = "labels"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "label_ids": [],
        "background_label": 0,
        "require_all_labels": True,
        "compute_perimeter": True,
        "compute_oriented_box": False,
        "histogram_bins": 128,
        "length_unit": "source units",
        "frame_id": "",
        "input_alignment": "same_ticket",
    }
    parameter_choices = {"input_alignment": ("same_ticket", "physical_grid")}
    parameter_ranges = {"histogram_bins": NumericRange(2, 4096, whole=True)}
    parameter_help = {
        "label_ids": f"Integer IDs to measure. Empty selects up to {MAX_LABELS} nonbackground IDs.",
        "background_label": "Label ID excluded in all selections.",
        "require_all_labels": "Fail if an explicitly requested label is absent after masking.",
        "compute_perimeter": "Estimate the perimeter in 2D or the surface area in 3D.",
        "compute_oriented_box": "Measure the box fitted to the physical principal axes.",
        "histogram_bins": "Number of bins used for the approximate intensity median.",
        "length_unit": "Name of the grid's existing length unit. This setting does not rescale.",
        "frame_id": "Shared physical frame name for wiring centroids into other medical tools.",
        "input_alignment": "Match grids. Same ticket mode also matches known tickets.",
    }
    input_help = {
        "labels": "Scalar integer 2D or 3D label image. Each ID yields one measurement row.",
        "intensity": "Optional calibrated scalar image on the label grid.",
        "mask": "Optional same-grid integer mask. Only nonzero mask samples contribute.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        validate_label_settings(p)
        medical_frame_id(None, p["frame_id"])
        for name in ("require_all_labels", "compute_perimeter", "compute_oriented_box"):
            if type(p[name]) is not bool:
                raise ValidationError("Use a checkbox value", name)

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        source = inputs["labels"]
        labels = require_medical(source)
        require_integer_labels(labels, "labels")
        mask = None
        if "mask" in inputs:
            native = aligned_medical_input(self, labels, inputs, "mask")
            require_integer_labels(native, "mask")
            mask = sitk.GetArrayViewFromImage(native).reshape(-1)
        intensity = None
        if "intensity" in inputs:
            intensity = aligned_medical_input(self, labels, inputs, "intensity")
            if intensity.GetPixelIDTypeAsString().startswith("vector"):
                raise ValidationError("Intensity must be scalar", "intensity")
            levels = sitk.GetArrayViewFromImage(intensity).reshape(-1)
            if levels.dtype.kind == "f" and any(
                not np.isfinite(levels[s]).all() for s in chunks(levels)
            ):
                raise ValidationError("Intensity samples must be finite", "intensity")

        values = sitk.GetArrayViewFromImage(labels)
        ids = sorted(p["label_ids"] or discover_labels(values, p["background_label"], mask))
        rows = []
        if ids:
            compact = sitk.GetImageFromArray(compact_labels(values, ids, mask))
            compact.CopyInformation(labels)
            shape = sitk.LabelShapeStatisticsImageFilter()
            shape.SetComputePerimeter(p["compute_perimeter"])
            shape.SetComputeOrientedBoundingBox(p["compute_oriented_box"])
            shape.Execute(compact)
            stats = None
            if intensity is not None and shape.GetNumberOfLabels():
                stats = sitk.LabelIntensityStatisticsImageFilter()
                stats.SetComputePerimeter(False)
                stats.SetNumberOfBins(int(p["histogram_bins"]))
                stats.Execute(compact, intensity)
            for ident in sorted(shape.GetLabels()):
                row = _shape_row(
                    shape,
                    ident,
                    ids[ident - 1],
                    labels,
                    perimeter=p["compute_perimeter"],
                    oriented_box=p["compute_oriented_box"],
                )
                if stats is not None:
                    row["intensity"] = _intensity_row(stats, ident)
                rows.append(row)

        found = [row["id"] for row in rows]
        missing = sorted(set(p["label_ids"]) - set(found))
        frame_id = medical_frame_id(source, p["frame_id"])
        report = {
            "model": "simpleitk_label_statistics_v1",
            "frame_id": frame_id,
            "grid": geometry(labels),
            "length_unit": p["length_unit"].strip(),
            "missing_label_ids": missing,
            "items": rows,
        }
        centroids = {
            "model": MEDICAL_COORDINATE_MODEL,
            "space": "physical",
            "frame_id": frame_id,
            "label_ids": found,
            "points_xyz": [row["geometry"]["centroid_physical_xyz"] for row in rows],
        }
        passed = not (missing and p["require_all_labels"])
        message = f"Measured {len(rows)} labels"
        if missing:
            message += f", {len(missing)} requested labels absent"
        # Keep ticket/provenance while avoiding a stale pixel-plane mapping on numeric results.
        payload = {
            key: value
            for key, value in self.input_payloads["labels"].items()
            if key not in ("spatial", "simpleitk", "pyramid")
        }
        return Result(
            {"labels": source, "measurements": report, "centroids": centroids, "count": len(rows)},
            payloads={name: payload for name in ("measurements", "centroids", "count")},
            passed=passed,
            message=message,
            fail_reasons=[] if passed else [{"code": "missing_medical_labels", "message": message}],
        )
