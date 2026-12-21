"""Score aligned semantic label maps, with explicit reference void and predicted unknown IDs."""

import numpy as np

from .core import Block, Port, Result
from .images import preview_rgb
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, require_same_frame
from .processing import image_value
from .selection import selection_mask
from .tickets import ticket_key

_MAX_PIXELS = 4_194_304


class EvaluateSegmentation(Block):
    type_id, title = "ml.evaluate_segmentation", "Evaluate semantic segmentation"
    category = block_type = "ML"
    subtype = "Semantic segmentation"
    parallel_safe = preview_safe = process_inputs_readonly = True
    payload_reference = "prediction"
    inputs = (
        Port("reference", "image"),
        Port("prediction", "image"),
        Port("image", "image", required=False, required_when_connected=True),
        Port("mask", "image", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("errors", "image", visual_type="region"),
        Port("mean_iou", "number", required=False),
        Port("report", "data"),
    )
    defaults = {
        "class_names": ["Background", "Foreground"],
        "reference_void_ids": [-1, 255],
        "include_background": True,
        "alignment": "same_frame",
        "minimum_mean_iou": 0.0,
    }
    parameter_choices = {"alignment": ("same_frame", "pixel_grid")}
    parameter_ranges = {"minimum_mean_iou": NumericRange(0, 1)}
    parameter_help = {
        "class_names": "List 1–64 unique class names in class ID order starting at zero.",
        "reference_void_ids": "Integer reference IDs excluded from all counts.",
        "include_background": "Include class zero in the macro averages.",
        "alignment": "Use a common known frame or explicitly compare registered pixels by index.",
        "minimum_mean_iou": "Inclusive pass threshold on mean intersection over union.",
    }
    input_help = {
        "reference": "Ground truth integer class IDs. The configured void IDs are excluded.",
        "prediction": "Integer class IDs on the same grid. ID -1 is an abstention.",
        "image": "Optional registered image for the error overlay.",
        "mask": "Score only selected pixels.",
        "region": "Intersect the scored area with a spatial region.",
    }
    output_help = {
        "errors": "255 where an evaluated prediction differs and zero elsewhere.",
        "mean_iou": "Mean IoU over included classes with nonempty unions.",
        "report": "Confusion counts by reference ID, with unknown predictions in the last column.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.description = "Check semantic class agreement with an annotated image."
        self.documentation = (
            "<p>Wire aligned reference and predicted label maps. Reference void pixels are "
            "excluded. Unknown predictions on scored pixels count as errors. The report "
            "contains the confusion matrix and per-class IoU. "
            "See docs/semantic-segmentation.md.</p>"
        )

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        names, void = p["class_names"], p["reference_void_ids"]
        if (
            not isinstance(names, list) or not 1 <= len(names) <= 64
            or any(
                not isinstance(name, str) or not name.strip() or len(name) > 80 for name in names
            )
            or len(set(names)) != len(names)
        ):
            raise ValidationError("Provide 1–64 distinct class names", "class_names")
        if (
            not isinstance(void, list) or len(void) > 64
            or any(type(i) is not int or not -(2**31) <= i < 2**31
                   or 0 <= i < len(names) for i in void)
            or len(set(void)) != len(void)
        ):
            raise ValidationError(
                "Reference void IDs must be distinct and outside the class list",
                "reference_void_ids",
            )
        if type(p["include_background"]) is not bool:
            raise ValidationError("Include background must be boolean", "include_background")

    def process(self, inputs):
        p = self.parameters
        reference, prediction = (inputs[key] for key in ("reference", "prediction"))
        for labels in (reference, prediction):
            image_value(labels, (np.uint8, np.uint16, np.int16, np.int32))
            if labels.ndim != 2 or not 0 < labels.size <= _MAX_PIXELS:
                raise ValidationError(
                    "Label maps need a monochrome grid of at most 4,194,304 pixels"
                )
        if reference.shape != prediction.shape:
            raise ValidationError("Reference and prediction must have matching pixel dimensions")
        image = inputs.get("image")
        if image is not None and image.shape[:2] != prediction.shape:
            raise ValidationError("Display image must match the prediction pixel dimensions")
        frame_values = [reference, prediction]
        if image is not None:
            frame_values.append(image)
        if p["alignment"] == "same_frame":
            require_same_frame(frame_values, message="Semantic label maps use different frames")
        tickets = {
            ticket_key(payload["ticket"])
            for payload in self.input_payloads.values() if "ticket" in payload
        }
        if len(tickets) > 1:
            raise ValidationError("Semantic evaluation inputs must use the same ticket")

        selection = selection_mask({**inputs, "image": prediction}, prediction)
        selected = np.ones(prediction.shape, bool) if selection is None else selection != 0
        evaluated = selected & ~np.isin(reference, p["reference_void_ids"])
        known = len(p["class_names"])
        refs, preds = reference[evaluated], prediction[evaluated]
        if np.any((refs < 0) | (refs >= known)):
            raise ValidationError("Reference contains an undeclared class on a scored pixel")
        if np.any((preds < -1) | (preds >= known)):
            raise ValidationError("Prediction contains an undeclared class on a scored pixel")
        columns = np.where(preds == -1, known, preds).astype(np.int32, copy=False)
        confusion = np.bincount(
            refs.astype(np.int32) * (known + 1) + columns, minlength=known * (known + 1),
        ).reshape(known, known + 1)

        rows, ious, recalls = [], [], []
        for i, name in enumerate(p["class_names"]):
            tp = int(confusion[i, i])
            actual, predicted = int(confusion[i].sum()), int(confusion[:, i].sum())
            union = actual + predicted - tp
            iou = tp / union if union else None
            recall = tp / actual if actual else None
            included = bool(i or p["include_background"])
            if included and iou is not None:
                ious.append(iou)
            if included and recall is not None:
                recalls.append(recall)
            rows.append({
                "id": i, "name": name, "true_positive": tp, "reference_pixels": actual,
                "predicted_pixels": predicted, "iou": iou, "recall": recall, "include": included,
            })
        scored, selected_count = len(refs), int(selected.sum())
        mean = sum(ious) / len(ious) if ious else None
        wrong = evaluated & (reference != prediction)
        report = {
            "model": "semantic_pixel_evaluation_v1",
            "selected_pixels": selected_count,
            "scored_pixels": scored,
            "void_pixels": selected_count - scored,
            "unknown_predictions": int(confusion[:, -1].sum()),
            "pixel_accuracy": int(confusion.trace()) / scored if scored else None,
            "mean_iou": mean,
            "mean_class_accuracy": sum(recalls) / len(recalls) if recalls else None,
            "classes": rows,
            "confusion": confusion.tolist(),
            "prediction_ids": [*range(known), -1],
        }
        reasons = []
        if mean is None:
            reasons.append("segmentation.no_evaluable_classes")
        elif mean < p["minimum_mean_iou"]:
            reasons.append("segmentation.mean_iou_below_minimum")
        graphics = {}
        if self.capture_graphics:
            review = (np.zeros((*prediction.shape, 3), np.uint8) if image is None
                      else np.ascontiguousarray(preview_rgb(image)[:, :, ::-1]).copy())
            review[evaluated & ~wrong] = (42, 143, 53)
            review[wrong] = (60, 52, 218)
            review[evaluated & (prediction == -1)] = (14, 170, 246)
            graphics["Pixel agreement"] = review
        return Result(
            {"errors": wrong.astype(np.uint8) * 255,
             "mean_iou": mean if mean is not None else NO_VALUE, "report": report},
            graphics=graphics, passed=not reasons, score=mean, fail_reasons=reasons,
            message=f"Mean IoU {mean:.1%} on {scored:,} pixels" if mean is not None
            else "No evaluable semantic classes",
        )
