"""Apply grid-bound registration fits to physical coordinate documents."""

from .core import Block, Port, Result
from .parameter_validation import ValidationError
from .simpleitk_alignment import require_matching_medical_ticket
from .simpleitk_coordinates import (
    MEDICAL_COORDINATE_MODEL,
    medical_coordinate_rows,
    medical_coordinates_in_frame,
    medical_frame_id,
)
from .simpleitk_image import (
    geometry,
    inside_medical_grid,
    require_medical,
    sitk_module,
    transform_medical_rows,
)
from .simpleitk_transforms import transform_for_images


class MapMedicalPoints(Block):
    type_id, title = "sitk.map_points", "Map medical physical points"
    category, block_type, subtype = "SimpleITK", "Image processing", "Geometry"
    description = "Apply a grid-bound registration record to physical XY or XYZ points."
    process_inputs_readonly = parallel_safe = True
    inputs = (
        Port("fixed", "sitk"),
        Port("moving", "sitk"),
        Port("record", "data"),
        Port("points", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("points", "data"), Port("inside", "data"), Port("info", "data"))
    defaults = {
        "direction": "fixed_to_moving",
        "rows": [],
        "fixed_frame_id": "",
        "moving_frame_id": "",
        "input_alignment": "same_ticket",
        "fail_if_outside": True,
    }
    parameter_choices = {
        "direction": ("fixed_to_moving", "moving_to_fixed"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_help = {
        "direction": "Use the saved point mapping or invert an affine-only record.",
        "rows": "Physical coordinates on the source side when Points is unwired.",
        "fixed_frame_id": "Blank scopes fixed coordinates to the supplied fixed image.",
        "moving_frame_id": "Blank scopes moving coordinates to the supplied moving image.",
        "input_alignment": "Compare point and source-image tickets when both are present.",
        "fail_if_outside": "Flag points outside either endpoint grid. Coordinates stay available.",
    }
    input_help = {
        "fixed": "Image on the transform's exact saved fixed grid.",
        "moving": "Image on the transform's exact saved moving grid.",
        "record": "Verified affine, B-spline or composite transform record.",
        "points": "Raw physical rows or a coordinate document tagged for the source image.",
    }
    output_help = {
        "points": "Physical-coordinate document in the destination frame with its image ticket.",
        "inside": "One boolean per point confirming it is inside both endpoint grids.",
        "info": "Transform revision, direction, frames and per-endpoint in-bounds counts.",
    }

    @property
    def payload_reference(self):
        return "moving" if self.parameters["direction"] == "fixed_to_moving" else "fixed"

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        medical_coordinate_rows(p["rows"], "rows")
        medical_frame_id(None, p["fixed_frame_id"])
        medical_frame_id(None, p["moving_frame_id"])
        if type(p["fail_if_outside"]) is not bool:
            raise ValidationError("Fail if outside must be a checkbox value", "fail_if_outside")

    def process(self, inputs):
        fixed = require_medical(inputs["fixed"])
        moving = require_medical(inputs["moving"])
        record = inputs["record"]
        transform, _ = transform_for_images(sitk_module(), record, fixed, moving)
        source_name, destination_name = "fixed", "moving"
        source, destination = fixed, moving
        p = self.parameters
        if p["direction"] == "moving_to_fixed":
            if not transform.IsLinear():
                raise ValidationError(
                    "Reverse point mapping requires an affine-only record", "record"
                )
            try:
                transform = transform.GetInverse()
            except RuntimeError as exc:
                raise ValidationError(
                    "Medical affine transform has no usable inverse", "record"
                ) from exc
            source_name, destination_name = destination_name, source_name
            source, destination = destination, source

        source_frame = medical_frame_id(inputs[source_name], p[f"{source_name}_frame_id"])
        destination_frame = medical_frame_id(
            inputs[destination_name], p[f"{destination_name}_frame_id"]
        )
        field = "points" if "points" in inputs else "rows"
        points = medical_coordinates_in_frame(
            inputs.get("points", p["rows"]), field, "physical", source_frame, geometry(source)
        )
        if field == "points":
            require_matching_medical_ticket(self, "points", source_name)
        if len(points) == 0:
            raise ValidationError("Supply at least one physical point", field)
        mapped = transform_medical_rows(transform.TransformPoint, points)
        source_inside = inside_medical_grid(
            transform_medical_rows(source.TransformPhysicalPointToContinuousIndex, points),
            source.GetSize(),
        )
        destination_inside = inside_medical_grid(
            transform_medical_rows(destination.TransformPhysicalPointToContinuousIndex, mapped),
            destination.GetSize(),
        )
        inside = source_inside & destination_inside
        count = int(inside.sum())
        passed = not p["fail_if_outside"] or bool(inside.all())
        message = f"{count} of {len(points)} mapped points inside both grids"
        payload = {
            name: value
            for name, value in self.input_payloads[destination_name].items()
            if name not in ("spatial", "pyramid", "simpleitk")
        }
        return Result(
            {
                "points": {
                    "model": MEDICAL_COORDINATE_MODEL,
                    "space": "physical",
                    "frame_id": destination_frame,
                    "points_xyz": mapped.tolist(),
                },
                "inside": inside.tolist(),
                "info": {
                    "transform_revision": record["revision"],
                    "direction": p["direction"],
                    "source_frame_id": source_frame,
                    "destination_frame_id": destination_frame,
                    "point_count": len(points),
                    "source_inside_count": int(source_inside.sum()),
                    "destination_inside_count": int(destination_inside.sum()),
                    "inside_count": count,
                },
            },
            payloads={port.name: payload for port in self.outputs},
            passed=passed,
            fail_reasons=[] if passed else [{"code": "outside_medical_grid", "message": message}],
            message=message,
        )
