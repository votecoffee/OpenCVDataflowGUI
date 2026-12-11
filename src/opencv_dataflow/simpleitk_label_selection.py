"""Select exact integer labels without resampling their medical grid."""

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import ValidationError
from .simpleitk_alignment import aligned_medical_input, require_integer_labels
from .simpleitk_image import (
    MedicalImage,
    image_metadata,
    require_medical,
    set_information,
    sitk_module,
)
from .simpleitk_label_data import MAX_LABELS, compact_labels, validate_label_ids
from .simpleitk_label_inputs import chunks


class MedicalLabelSelect(Block):
    type_id, title = "sitk.label_select", "Select medical labels"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = "Keep or exclude integer labels and create a binary mask on the same grid."
    inputs = (
        Port("labels", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image", "sitk"),
        Port("mask", "sitk"),
        Port("count", "integer"),
        Port("info", "data"),
    )
    payload_reference = "labels"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "label_ids": [],
        "background_label": 0,
        "mode": "include",
        "require_all_labels": False,
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "mode": ("include", "exclude"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_help = {
        "label_ids": f"Up to {MAX_LABELS} IDs to include or exclude. Empty keeps all foreground.",
        "background_label": "Background ID in the label image. Removed samples take this value.",
        "mode": "Include keeps the listed IDs. Exclude keeps the other foreground IDs.",
        "require_all_labels": "Fail the result if a listed ID is absent in the selection domain.",
        "input_alignment": "Match grids. Same ticket mode also matches known tickets.",
    }
    input_help = {
        "labels": "Scalar integer labels on a 2D or 3D medical grid.",
        "mask": "Optional same-grid integer mask. Nonzero samples are eligible for selection.",
    }
    output_help = {
        "image": "Retained labels keep their original IDs and pixel type.",
        "mask": "UInt8 mask with one at each retained sample and zero elsewhere.",
        "count": "Number of retained samples.",
        "info": "Requested IDs, their counts in the domain and missing IDs.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        validate_label_ids(p["background_label"], p["label_ids"])
        if type(p["require_all_labels"]) is not bool:
            raise ValidationError("Use a checkbox value", "require_all_labels")

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        labels = require_medical(inputs["labels"])
        require_integer_labels(labels, "labels")
        values = sitk.GetArrayViewFromImage(labels)
        limits = np.iinfo(values.dtype)
        background = p["background_label"]
        if not limits.min <= background <= limits.max:
            raise ValidationError("Background ID must fit the input label type", "background_label")
        domain = None
        if "mask" in inputs:
            mask = aligned_medical_input(self, labels, inputs, "mask")
            require_integer_labels(mask, "mask")
            domain = sitk.GetArrayViewFromImage(mask)

        ids = sorted(p["label_ids"])
        retained = values != background
        if domain is not None:
            retained &= domain != 0
        requested_counts = []
        if ids:
            slots = compact_labels(values, ids, None if domain is None else domain.reshape(-1))
            totals = np.zeros(len(ids) + 1, np.int64)
            flat = slots.reshape(-1)
            for span in chunks(flat):
                totals += np.bincount(flat[span], minlength=len(totals))
            requested_counts = [
                {"id": label, "count": int(total)}
                for label, total in zip(ids, totals[1:], strict=True)
            ]
            retained &= slots != 0 if p["mode"] == "include" else slots == 0

        count = int(np.count_nonzero(retained))
        selected = np.full_like(values, background)
        np.copyto(selected, values, where=retained)
        grid = image_metadata(labels)
        outputs = {}
        for name, pixels in (("image", selected), ("mask", retained.astype(np.uint8))):
            native = sitk.GetImageFromArray(pixels)
            set_information(native, grid)
            outputs[name] = MedicalImage(native, self.input_payloads["labels"])
        missing_ids = [row["id"] for row in requested_counts if not row["count"]]
        outputs.update(
            count=count,
            info={
                "mode": p["mode"],
                "background_label": background,
                "requested_counts": requested_counts,
                "missing_label_ids": missing_ids,
                "selected_count": count,
            },
        )
        passed = not (p["require_all_labels"] and missing_ids)
        message = f"Selected {count} samples"
        if missing_ids:
            message += f", {len(missing_ids)} requested labels absent"
        return Result(
            outputs,
            passed=passed,
            message=message,
            fail_reasons=[] if passed else [{"code": "missing_medical_labels", "message": message}],
            payloads={"count": {}, "info": {}},
        )
