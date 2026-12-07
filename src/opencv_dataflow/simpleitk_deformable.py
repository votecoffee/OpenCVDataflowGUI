"""Physical B-spline registration and fixed-grid displacement fields."""

import math

import numpy as np

from .core import Port, Result
from .parameter_validation import ValidationError
from .simpleitk_image import MedicalImage, geometry, same_geometry
from .simpleitk_registration import _MedicalRegistration, _physical_center
from .simpleitk_transforms import (
    MAX_SPLINE_COEFFICIENTS,
    read_transform_record,
    spline_transform_record,
)

DISPLACEMENT_MODEL = "simpleitk_displacement_v1"
MAX_DEFORMABLE_VOXELS = 2_000_000
_MAX_SAMPLE_ITERATIONS = 50_000_000


def displacement_vectors(sitk, field):
    if field.GetPixelID() not in (sitk.sitkVectorFloat32, sitk.sitkVectorFloat64) or (
        field.GetNumberOfComponentsPerPixel() != field.GetDimension()
    ):
        raise ValidationError(
            "Use a floating displacement vector with one component per image dimension",
            "displacement",
        )
    vectors = sitk.GetArrayViewFromImage(field)
    if not math.isfinite(vectors.min()) or not math.isfinite(vectors.max()):
        raise ValidationError("Displacement field includes nonfinite vectors", "displacement")
    return vectors


def displacement_transform(sitk, field, reference, moving, descriptor=None):
    if not same_geometry(field, reference, tolerance=0):
        raise ValidationError(
            "Displacement field must match the exact reference grid", "displacement"
        )
    if descriptor is not None and (
        not isinstance(descriptor, dict)
        or descriptor.get("model") != DISPLACEMENT_MODEL
        or descriptor.get("direction") != "fixed_to_moving"
    ):
        raise ValidationError(
            "Displacement field must map fixed points to moving points", "displacement"
        )
    if descriptor is not None and descriptor.get("moving_grid") != geometry(moving):
        raise ValidationError(
            "Displacement field is bound to a different moving grid", "displacement"
        )
    displacement_vectors(sitk, field)
    # The native transform takes ownership of the field. Give it a separate image.
    return sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64))


class MedicalBSplineRegistration(_MedicalRegistration):
    type_id, title = "sitk.register_bspline", "Register medical B-spline deformation"
    description = "Fit a smooth local deformation and emit fixed-to-moving physical vectors."
    transform_name = "B-spline deformation"
    physical_optimizer_scales = True
    outputs = (
        Port("image", "sitk"),
        Port("displacement", "sitk"),
        Port("info", "data"),
        Port("transform_record", "data"),
    )
    defaults = {
        **_MedicalRegistration.defaults,
        "mesh_size_xyz": [],
        "spline_order": 3,
    }
    parameter_choices = {**_MedicalRegistration.parameter_choices, "spline_order": (1, 2, 3)}
    parameter_help = {
        **_MedicalRegistration.parameter_help,
        "mesh_size_xyz": "B-spline mesh intervals per axis. Empty uses two intervals per axis.",
        "spline_order": (
            "Degree of the local deformation basis, independent of image interpolation."
        ),
        "initial_offset_xyz": "Starting uniform physical displacement. Empty starts at zero.",
    }
    output_help = {
        "image": "Moving intensities aligned on the fixed physical grid.",
        "displacement": "Fixed-to-moving XY or XYZ vectors on the fixed grid, in physical units.",
        "info": "Grid, mesh, displacement magnitude and per-level metric diagnostics.",
        "transform_record": "Exact fitted B-spline lattice, physical grids and intensity settings.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        mesh = p["mesh_size_xyz"]
        if (
            not isinstance(mesh, list)
            or len(mesh) not in (0, 2, 3)
            or any(type(count) is not int or count < 1 for count in mesh)
        ):
            raise ValidationError("Supply positive integer XY or XYZ mesh sizes", "mesh_size_xyz")

    def _registration_images(self, inputs):
        fixed, moving, levels = super()._registration_images(inputs)
        samples = sum(level["planned_samples"] for level in levels)
        if (
            max(fixed.GetNumberOfPixels(), moving.GetNumberOfPixels()) > MAX_DEFORMABLE_VOXELS
            or samples * int(self.parameters["iterations"]) > _MAX_SAMPLE_ITERATIONS
        ):
            raise ValidationError(
                "B-spline work budget exceeded; crop or reduce sampling or iterations"
            )
        return fixed, moving, levels

    def _initial_transform(self, sitk, fixed, moving, inputs):
        dimension = fixed.GetDimension()
        mesh = self.parameters["mesh_size_xyz"] or [2] * dimension
        order = int(self.parameters["spline_order"])
        if len(mesh) != dimension:
            raise ValidationError("B-spline mesh dimension must match the images", "mesh_size_xyz")
        per_component = math.prod(count + order for count in mesh)
        if per_component * dimension > MAX_SPLINE_COEFFICIENTS:
            raise ValidationError(
                "B-spline mesh exceeds 4096 control coefficients", "mesh_size_xyz"
            )
        transform = sitk.BSplineTransformInitializer(fixed, mesh, order)
        if self.parameters["initialization"] == "geometry_centers":
            offset = _physical_center(moving) - _physical_center(fixed)
        else:
            offset = self._explicit_offset(dimension)
        if not np.isfinite(offset).all():
            raise ValidationError("Initial offset must be finite", "initial_offset_xyz")
        transform.SetParameters(np.repeat(offset, per_component).tolist())
        return transform

    def _set_optimizer_transform(self, operator, transform):
        # Keep the control mesh fixed as the intensity pyramid advances.
        operator.SetInitialTransformAsBSpline(transform, inPlace=True)

    def _transform_fields(self, sitk, transform):
        coefficients = np.asarray(transform.GetParameters())
        return coefficients, {
            "mesh_size_xyz": list(transform.GetTransformDomainMeshSize()),
            "spline_order": transform.GetOrder(),
            "coefficient_count": int(coefficients.size),
        }

    def _finish_registration(self, sitk, fixed, output, transform, initial, fitted, info):
        rasterize = sitk.TransformToDisplacementFieldFilter()
        rasterize.SetReferenceImage(fixed)
        rasterize.SetOutputPixelType(sitk.sitkVectorFloat64)
        field = self._execute_registration_filter(
            sitk, rasterize, "displacement", "Evaluating displacement on the fixed grid", transform
        )
        vectors = displacement_vectors(sitk, field)
        magnitudes = np.hypot.reduce(vectors, axis=-1)
        if not np.isfinite(magnitudes).all():
            raise ValidationError("Displacement magnitude exceeds the finite numeric range")
        maximum = float(magnitudes.max())
        info.update(
            initial_offset_xyz=initial.reshape(fixed.GetDimension(), -1)[:, 0].tolist(),
            mean_displacement=maximum * float((magnitudes / maximum).mean()) if maximum else 0.0,
            max_displacement=maximum,
        )
        spline = {
            "order": transform.GetOrder(),
            "grid": geometry(transform.GetCoefficientImages()[0]),
            "coefficients": fitted.tolist(),
        }
        return self._displacement_result(output, field, info, spline)

    def _displacement_result(self, output, field, info, spline):
        payload = self._aligned_payload()
        vector_payload = {
            **payload,
            "medical_displacement": {
                "model": DISPLACEMENT_MODEL,
                "direction": "fixed_to_moving",
                "moving_grid": info["moving_grid"],
            },
        }
        aligned = MedicalImage(output, payload)
        displacement = MedicalImage(field, vector_payload)
        record = spline_transform_record(spline, **self._record_context(output, info))
        read_transform_record(record)
        self._check_registration_stop("displacement")
        return Result(
            {
                "image": aligned,
                "displacement": displacement,
                "info": info,
                "transform_record": record,
            },
            payloads={
                "image": payload,
                "displacement": vector_payload,
                "info": payload,
                "transform_record": payload,
            },
            message=f"Estimated B-spline deformation in {info['iterations']} iterations",
        )
