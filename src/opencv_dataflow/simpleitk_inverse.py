"""Bounded inverse displacement with physical round-trip coverage checks."""

import math

import numpy as np
from scipy.ndimage import map_coordinates

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .simpleitk_deformable import MAX_DEFORMABLE_VOXELS
from .simpleitk_displacement import DISPLACEMENT_MODEL, displacement_vectors
from .simpleitk_image import (
    META_MODEL,
    MedicalImage,
    geometry,
    require_medical,
    set_information,
    sitk_module,
    validate_metadata,
)
from .simpleitk_jacobian import displacement_jacobian

_CHUNK_SIZE = 32768
_MAX_INVERSE_UPDATES = 50_000_000
_POSITIVE = math.nextafter(0.0, 1.0)


def _axes(grid):
    dimension = grid["dimension"]
    return np.asarray(grid["direction_xyz"]).reshape(dimension, dimension) * grid["spacing_xyz"]


def _solve_chunk(
    vectors, target, axes, inverse_axes, last, iterations, relaxation, tolerance, cancelled
):
    # Project trial points onto the measured field. Boundary projection alone
    # never certifies coverage. Each accepted point must pass the residual check.
    estimate = np.clip(target, 0.0, last)
    count = len(target)
    active = np.arange(count)
    error = np.empty(count, dtype=np.float64)
    valid = np.zeros(count, dtype=bool)
    components = np.moveaxis(vectors, -1, 0)
    for step in range(iterations + 1):
        if cancelled():
            raise InterruptedError("Inverse displacement cancelled")
        points = estimate[active]
        coordinates = points[:, ::-1].T
        sampled = np.column_stack(
            [
                map_coordinates(
                    component,
                    coordinates,
                    output=np.float64,
                    order=1,
                    mode="nearest",
                    prefilter=False,
                )
                for component in components
            ]
        )
        delta = (target[active] - points) @ axes.T - sampled
        residual = np.hypot.reduce(delta, axis=1)
        if not np.isfinite(residual).all():
            raise ValidationError("Inverse displacement residual exceeds the finite numeric range")
        error[active] = residual
        converged = residual <= tolerance
        valid[active[converged]] = True
        if converged.all() or step == iterations:
            break
        remaining = active[~converged]
        previous = estimate[remaining]
        candidate = np.clip(previous + relaxation * (delta[~converged] @ inverse_axes.T), 0.0, last)
        changed = np.any(candidate != previous, axis=1)
        active = remaining[changed]
        if not len(active):
            break
        estimate[active] = candidate[changed]
    inverse = np.zeros_like(estimate)
    inverse[valid] = (estimate[valid] - target[valid]) @ axes.T
    return inverse, valid, error


class InvertMedicalDisplacement(Block):
    type_id, title = "sitk.invert_displacement", "Invert medical displacement field"
    category, block_type, subtype = "SimpleITK", "Image processing", "Geometry"
    description = "Estimate a reverse physical displacement and check forward composition."
    payload_reference = "displacement"
    process_inputs_readonly = parallel_safe = True
    inputs = (
        Port("displacement", "sitk"),
        Port("reference", "sitk", required=False, required_when_connected=True),
    )
    outputs = (
        Port("displacement", "sitk"),
        Port("valid_mask", "sitk"),
        Port("residual", "sitk"),
        Port("info", "data"),
    )
    defaults = {
        "iterations": 32,
        "relaxation": 0.8,
        "tolerance": 0.005,
        "minimum_valid_fraction": 1.0,
    }
    parameter_ranges = {
        "iterations": NumericRange(1, 200, whole=True),
        "relaxation": NumericRange(_POSITIVE, 1.0),
        "tolerance": NumericRange(_POSITIVE),
        "minimum_valid_fraction": NumericRange(0.0, 1.0),
    }
    parameter_help = {
        "iterations": "Maximum inverse updates per target voxel.",
        "relaxation": "Damping applied to each inverse update.",
        "tolerance": "Maximum accepted forward round-trip residual in physical units.",
        "minimum_valid_fraction": (
            "Required validated fraction. When partial output is allowed, consult Valid mask."
        ),
    }
    input_help = {
        "displacement": "Forward physical fixed-to-moving vectors on their original grid.",
        "reference": "Image on the moving grid to use for the inverse. Optional.",
    }
    output_help = {
        "displacement": (
            "Reverse physical vectors. Invalid locations are zero when partial is allowed."
        ),
        "valid_mask": "Voxels whose forward round-trip residual satisfies the tolerance.",
        "residual": "Physical round-trip error at the last evaluated estimate on the inverse grid.",
        "info": "Forward and inverse grids, fold count, valid coverage and round-trip statistics.",
    }

    def _target_grid(self, inputs, source_grid):
        descriptor = self.input_payloads["displacement"].get("medical_displacement")
        bound = None
        if descriptor is not None:
            if (
                not isinstance(descriptor, dict)
                or descriptor.get("model") != DISPLACEMENT_MODEL
                or descriptor.get("direction") != "fixed_to_moving"
                or not isinstance(descriptor.get("moving_grid"), dict)
            ):
                raise ValidationError("Invalid forward displacement grid binding", "displacement")
            if descriptor.get("valid_fraction", 1.0) != 1.0:
                raise ValidationError(
                    "Inverse estimation needs a complete forward field", "displacement"
                )
            bound = descriptor["moving_grid"]
        if "reference" in inputs:
            target = geometry(require_medical(inputs["reference"]))
            if bound is not None and target != bound:
                raise ValidationError(
                    "Inverse reference differs from the bound moving grid", "reference"
                )
        else:
            target = bound if bound is not None else source_grid
        if target.keys() != source_grid.keys():
            raise ValidationError("Invalid inverse reference grid geometry", "reference")
        validate_metadata({"model": META_MODEL, **target})
        if target["dimension"] != source_grid["dimension"]:
            raise ValidationError("Inverse reference dimension must match the field", "reference")
        return target

    def _empty(self, info, code, message):
        outputs = {port.name: NO_VALUE for port in self.outputs}
        outputs["info"] = info
        return Result(
            outputs,
            passed=False,
            fail_reasons=[{"code": code, "message": message}],
            message=message,
        )

    def process(self, inputs):
        try:
            return self._invert(inputs)
        except InterruptedError:
            return self._empty(
                {"status": "cancelled"},
                "displacement_inverse_cancelled",
                "Inverse displacement cancelled",
            )

    def _invert(self, inputs):
        sitk, p = sitk_module(), self.parameters
        if self._cancelled():
            raise InterruptedError
        field = require_medical(inputs["displacement"])
        vectors = displacement_vectors(sitk, field)
        source_grid = geometry(field)
        target_grid = self._target_grid(inputs, source_grid)
        dimension = source_grid["dimension"]
        size = target_grid["size_xyz"]
        count = math.prod(size)
        iterations = int(p["iterations"])
        if count > MAX_DEFORMABLE_VOXELS or count * iterations > _MAX_INVERSE_UPDATES:
            raise ValidationError("Inverse work budget exceeded; crop or reduce iterations")
        info = {
            "forward_grid": source_grid,
            "inverse_grid": target_grid,
            "transform_direction": "moving_to_fixed",
            "target_voxels": count,
            "tolerance": float(p["tolerance"]),
        }
        jacobian = displacement_jacobian(sitk, field)
        fold_count = int(np.count_nonzero(sitk.GetArrayViewFromImage(jacobian) <= 0))
        info["forward_fold_voxels"] = fold_count
        if fold_count:
            info["status"] = "folded"
            return self._empty(
                info,
                "forward_displacement_folded",
                "Forward field has nonpositive Jacobian determinants",
            )

        axes = _axes(source_grid)
        inverse_axes = np.linalg.inv(axes)
        target_axes = inverse_axes @ _axes(target_grid)
        target_offset = inverse_axes @ (
            np.asarray(target_grid["origin_xyz"]) - source_grid["origin_xyz"]
        )
        last = np.asarray(source_grid["size_xyz"]) - 1
        array_shape = tuple(reversed(size))
        inverse = np.zeros((count, dimension), dtype=np.float64)
        covered = np.zeros(count, dtype=bool)
        residual = np.empty(count, dtype=np.float64)
        for start in range(0, count, _CHUNK_SIZE):
            stop = min(start + _CHUNK_SIZE, count)
            rows = np.column_stack(np.unravel_index(np.arange(start, stop), array_shape)[::-1])
            target = rows @ target_axes.T + target_offset
            if not np.isfinite(target).all():
                raise ValidationError("Inverse reference exceeds the finite field coordinate range")
            inverse[start:stop], covered[start:stop], residual[start:stop] = _solve_chunk(
                vectors,
                target,
                axes,
                inverse_axes,
                last,
                iterations,
                float(p["relaxation"]),
                info["tolerance"],
                self._cancelled,
            )
            self.report_event(
                "inverse_displacement_progress",
                {"processed_voxels": stop, "total_voxels": count},
            )
        if self._cancelled():
            raise InterruptedError
        if not np.isfinite(inverse).all():
            raise ValidationError("Inverse displacement exceeds the finite numeric range")
        return self._result(sitk, inverse, covered, residual, array_shape, info)

    def _result(self, sitk, inverse, covered, residual, array_shape, info):
        target_grid = info["inverse_grid"]
        valid_count = int(np.count_nonzero(covered))
        fraction = valid_count / len(covered)
        passed = bool(valid_count and fraction >= float(self.parameters["minimum_valid_fraction"]))
        maximum = float(residual.max())
        valid_maximum = float(residual[covered].max()) if valid_count else None
        info.update(
            status="complete"
            if covered.all()
            else "partial"
            if passed
            else "insufficient_coverage",
            valid_voxels=valid_count,
            valid_fraction=fraction,
            maximum_residual=maximum,
            maximum_valid_residual=valid_maximum,
        )
        payload = {
            key: value
            for key, value in self.input_payloads["displacement"].items()
            if key not in ("spatial", "pyramid", "simpleitk", "medical_displacement")
        }
        inverse_payload = {
            **payload,
            "medical_displacement": {
                "model": DISPLACEMENT_MODEL,
                "direction": "fixed_to_moving",
                "moving_grid": info["forward_grid"],
                "valid_fraction": fraction,
            },
        }
        medical_grid = {"model": META_MODEL, **target_grid}
        outputs = {"displacement": NO_VALUE, "info": info}
        for name, pixels in (("valid_mask", covered.astype(np.uint8)), ("residual", residual)):
            native = sitk.GetImageFromArray(pixels.reshape(array_shape))
            set_information(native, medical_grid)
            outputs[name] = MedicalImage(native, payload)
        if passed:
            native = sitk.GetImageFromArray(inverse.reshape(*array_shape, -1), isVector=True)
            set_information(native, medical_grid)
            outputs["displacement"] = MedicalImage(native, inverse_payload)
        message = f"Validated inverse at {valid_count} of {len(covered)} voxels"
        return Result(
            outputs,
            passed=passed,
            payloads={
                name: inverse_payload if name == "displacement" else payload for name in outputs
            },
            fail_reasons=[] if passed else [{"code": "inverse_coverage", "message": message}],
            message=message,
        )
