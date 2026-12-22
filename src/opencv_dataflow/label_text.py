"""Read a printed line near a Code 128 symbol and compare the two inspections."""

import string
from difflib import SequenceMatcher
from numbers import Real

import cv2
import numpy as np

from .code_quality import symbol_quad
from .core import Block, Port, Result
from .graphics_layers import GraphicDrawing, graphic_box, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, ValuePacket, require_same_frame
from .registration import warped
from .result_graphics import REJECTED
from .tickets import ticket_key

_CODE_LIMIT = 32
_TEXT_LIMIT = 4096
_DIFFERENCE_LIMIT = 512
_WORD_LIMIT = 128
_MODES = ("literal", "ignore_ascii_whitespace", "ignore_ascii_whitespace_and_case")
_REMOVE_SPACE = str.maketrans("", "", string.whitespace)
_UPPER_ASCII = str.maketrans(string.ascii_lowercase, string.ascii_uppercase)
_CROP_COLOR = (255, 170, 35)
_LOW_CONFIDENCE = (235, 166, 35)


def barcode_records(value):
    if (
        not isinstance(value, list)
        or len(value) > _CODE_LIMIT
        or any(
            not isinstance(record, dict)
            or not isinstance(record.get("text"), str)
            or len(record["text"]) > _TEXT_LIMIT
            for record in value
        )
    ):
        raise ValidationError(f"Use up to {_CODE_LIMIT} barcode records with bounded text")
    return value


def check_ticket(first, second):
    a, b = first.get("ticket"), second.get("ticket")
    if a is not None and b is not None and ticket_key(a) != ticket_key(b):
        raise ValidationError("Barcode and printed text must belong to the same image ticket")


def projected_text_quad(rect, quad, image_size):
    x, y, width, height = rect
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    local = np.float32([[x, y], [x + width, y], [x + width, y + height], [x, y + height]])
    transform = cv2.getPerspectiveTransform(unit, quad)
    depths = local @ transform[2, :2] + transform[2, 2]
    if not np.all(depths > 1e-9):
        return None
    points = cv2.perspectiveTransform(local[None, :, :], transform)[0]
    if (
        not np.isfinite(points).all()
        or np.any(points < 0)
        or np.any(points > np.asarray(image_size) - 1)
        or not cv2.isContourConvex(points)
        or cv2.contourArea(points) < 2
    ):
        return None
    return points


def regions_for(image_size, corners=()):
    items = [{"id": 0, "corners": corners}] if corners else []
    return {"model": "ocr_regions_v1", "image_size": list(image_size), "items": items}


class CropCode128Text(Block):
    """Rectify an expected printed-text region positioned relative to one decoded symbol."""

    type_id, title = "inspect.crop_code128_text", "Crop text near Code 128"
    category = block_type = "Inspection"
    subtype = "Code reading"
    inputs = (Port("image"), Port("codes", "data"))
    outputs = (
        Port("image"),
        Port("regions", "data"),
        Port("selected", "data"),
        Port("geometry", "data", required=False),
    )
    defaults = {
        "target_prefix": "",
        "relative_rect": [0.28, 1.085, 0.43, 0.18],
        "width": 760,
        "height": 72,
        "interpolation": "cubic",
    }
    parameter_ranges = {
        "width": NumericRange(16, 2048, whole=True),
        "height": NumericRange(8, 512, whole=True),
    }
    parameter_choices = {"interpolation": ("linear", "cubic")}
    parameter_help = {
        "target_prefix": "Case-sensitive prefix used to select exactly one decoded Code 128.",
        "relative_rect": "Normalized [x, y, width, height] in the barcode frame. "
        "The barcode spans [0, 0] to [1, 1]. Values beyond 1 reach outside the barcode.",
        "width": "Width of the rectified text patch in pixels.",
        "height": "Height of the rectified text patch in pixels.",
    }
    output_help = {
        "image": "Rectified text image, or the source image when no region is available.",
        "regions": "OCR regions in the output image. Empty when the text cannot be located.",
        "selected": "Matching barcode records with their original camera coordinates.",
        "geometry": "Transform from the rectified crop back to the input image.",
    }
    payload_reference = "image"
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        prefix = p["target_prefix"]
        if not isinstance(prefix, str) or len(prefix) > 128:
            raise ValidationError("Use a text prefix of at most 128 characters", "target_prefix")
        rect = p["relative_rect"]
        if (
            not isinstance(rect, list)
            or len(rect) != 4
            or any(isinstance(value, bool) or not isinstance(value, Real) for value in rect)
            or not all(-4 <= value <= 4 for value in rect[:2])
            or not all(0 < value <= 4 for value in rect[2:])
        ):
            raise ValidationError("Use a bounded [x, y, width, height] rectangle", "relative_rect")

    def process(self, inputs):
        image, codes = inputs["image"], barcode_records(inputs["codes"])
        image_context, code_context = (self.input_payloads[name] for name in ("image", "codes"))
        check_ticket(image_context, code_context)
        require_same_frame(
            (image, ValuePacket(None, code_context)),
            message="Code corners must share the source image frame",
        )
        p = self.parameters
        selected = [
            record
            for record in codes
            if record.get("symbology") == "Code128"
            and record["text"].startswith(p["target_prefix"])
        ]
        image_size = image.shape[1::-1]
        reason = anchor_failure(selected)
        if reason is None:
            quad = projected_text_quad(p["relative_rect"], symbol_quad(selected[0]), image_size)
            if quad is None:
                reason = {"code": "label_text_out_of_view", "message": "Text region is out of view"}
        if reason is not None:
            return Result(
                {
                    "image": image,
                    "regions": regions_for(image_size),
                    "selected": selected,
                    "geometry": NO_VALUE,
                },
                passed=False,
                fail_reasons=[reason],
                message=reason["message"],
            )
        width, height = p["width"], p["height"]
        target = [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        transform = cv2.getPerspectiveTransform(quad, np.float32(target))
        result = warped(image, transform, (width, height), p["interpolation"], "constant", 255)
        result.outputs.update(
            regions=regions_for((width, height), target),
            selected=selected,
        )
        result.payloads["selected"] = image_context
        if self.generate_graphics:
            outline = graphic_object("polyline", quad, _CROP_COLOR, closed=True)
            result.drawings["Printed field"] = GraphicDrawing((outline,))
        result.message = f"Rectified the printed field to {width} × {height}"
        return result


def anchor_failure(codes):
    if not codes:
        return {"code": "label_code_missing", "message": "No matching barcode was decoded"}
    if len(codes) != 1:
        return {
            "code": "label_code_ambiguous",
            "message": "Multiple matching barcodes were decoded",
        }
    if not codes[0]["text"].strip():
        return {"code": "label_code_empty", "message": "The recognized code has no text"}
    return None


def normalized(text, mode):
    if mode == "literal":
        return text
    compact = text.translate(_REMOVE_SPACE)
    return compact.translate(_UPPER_ASCII) if mode == _MODES[2] else compact


def _comparison_spans(printed, encoded):
    spans = []
    for tag, start, stop, encoded_start, encoded_stop in SequenceMatcher(
        None, printed, encoded, autojunk=False,
    ).get_opcodes():
        if tag != "equal":
            spans.append({
                "kind": tag,
                "printed_span": [start, stop],
                "encoded_span": [encoded_start, encoded_stop],
                "printed_text": printed[start:stop],
                "encoded_text": encoded[encoded_start:encoded_stop],
            })
    return spans


def _matching_words(words, printed, mode, text_payload, words_payload):
    """Use word evidence only when it belongs to the inspected OCR read."""
    spatial = words_payload.get("spatial")
    if (
        not isinstance(words, dict) or words.get("model") != "tesseract_words_v1"
        or not isinstance(words.get("items"), list) or len(words["items"]) > _WORD_LIMIT
        or not spatial
    ):
        return None
    try:
        require_same_frame((ValuePacket(None, text_payload), ValuePacket(None, words_payload)))
    except ValueError:
        return None
    items = words["items"]
    if any(
        not isinstance(row, dict) or not isinstance(row.get("text"), str)
        or not 1 <= len(row["text"]) <= _DIFFERENCE_LIMIT for row in items
    ):
        return None
    texts = [normalized(row["text"], mode) for row in items]
    separator = normalized(" ", mode)
    if separator.join(texts) != printed:
        return None

    return items, texts, separator


def _word_bounds(word, words_payload):
    bounds = word.get("bounds")
    if (
        not isinstance(bounds, (list, tuple)) or len(bounds) != 4
        or any(type(v) is not int for v in bounds)
    ):
        return None
    x, y, width, height = bounds
    image_width, image_height = words_payload["spatial"]["image_size"]
    if not (0 <= x < x + width <= image_width and 0 <= y < y + height <= image_height):
        return None
    return list(bounds)


def _word_boxes(matched_words, spans, words_payload):
    if matched_words is None:
        return None
    items, texts, separator = matched_words
    start = 0
    boxes = []
    for index, (word, token) in enumerate(zip(items, texts, strict=True)):
        stop = start + len(token)
        overlaps = any(
            first < last and start < last and first < stop
            for first, last in (span["printed_span"] for span in spans)
        )
        if token and overlaps:
            bounds = _word_bounds(word, words_payload)
            if bounds is None:
                return None
            boxes.append({"word_index": index, "text": word["text"], "bounds": bounds})
        start = stop + len(separator)
    return boxes


def _word_confidence(matched_words, words_payload, minimum):
    report = {"status": "unavailable", "limit": minimum, "lowest": None, "low_words": []}
    if matched_words is None:
        return report
    items, tokens, _ = matched_words
    observed = [
        (i, word, word.get("confidence"))
        for i, (word, token) in enumerate(zip(items, tokens, strict=True)) if token
    ]
    if not observed or any(
        isinstance(score, bool) or not isinstance(score, Real) or not 0 <= score <= 1
        for _, _, score in observed
    ):
        return report
    low = [
        {
            "word_index": index, "text": word["text"], "confidence": float(score),
            "bounds": _word_bounds(word, words_payload),
        }
        for index, word, score in observed if score < minimum
    ]
    report.update(
        lowest=float(min(score for _, _, score in observed)),
        status="below_minimum" if low else "passed", low_words=low,
    )
    return report


class VerifyPrintedCodeText(Block):
    """Compare a printed OCR field with the text from one selected decoded barcode."""

    type_id, title = "inspect.verify_printed_code", "Compare printed text with barcode"
    category = block_type = "Inspection"
    subtype = "Code reading"
    inputs = (
        Port("text", "text"), Port("codes", "data"),
        Port("words", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("report", "data"), Port("matched", "boolean"))
    defaults = {
        "normalization": "ignore_ascii_whitespace",
        "diagnose_differences": False,
        "minimum_word_confidence": 0.0,
    }
    parameter_ranges = {"minimum_word_confidence": NumericRange(0, 1)}
    parameter_choices = {"normalization": _MODES}
    parameter_help = {
        "normalization": "Choose literal equality, remove ASCII whitespace, or also ignore "
        "the case of ASCII letters. Digits and punctuation retain their identities.",
        "diagnose_differences": "Report differing text spans and locate disagreeing OCR words.",
        "minimum_word_confidence": "Require every compared word to meet this OCR score on [0,1]. "
        "Zero disables the confidence check.",
    }
    input_help = {
        "text": "Recognized text for the printed field, in reading order.",
        "codes": "Exactly one decoded barcode record for the same ticket.",
        "words": "Tesseract words from the same Text recognition for graphics or confidence.",
    }
    output_help = {
        "report": "Raw text, normalization mode, compared values and pass/fail result.",
        "matched": "Whether the text agrees and any enabled confidence check passes.",
    }
    payload_reference = "codes"
    preview_safe = parallel_safe = process_inputs_readonly = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_inputs.remove("words")

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["diagnose_differences"]) is not bool:
            raise ValidationError("Diagnose differences must be a checkbox", "diagnose_differences")

    def process(self, inputs):
        text, codes = inputs["text"], barcode_records(inputs["codes"])
        text_payload, code_payload = (self.input_payloads[name] for name in ("text", "codes"))
        check_ticket(text_payload, code_payload)
        words_payload = self.input_payloads.get("words", {})
        if "words" in inputs:
            check_ticket(words_payload, text_payload)
            check_ticket(words_payload, code_payload)
        if not isinstance(text, str) or len(text) > _TEXT_LIMIT:
            raise ValidationError("Use recognized text of at most 4096 characters")
        mode = self.parameters["normalization"]
        printed = normalized(text, mode)
        reason = anchor_failure(codes)
        encoded = None if reason else normalized(codes[0]["text"], mode)
        if reason is None:
            if not printed.strip():
                reason = {"code": "label_print_missing", "message": "No accepted printed text"}
            elif printed != encoded:
                reason = {
                    "code": "label_text_mismatch",
                    "message": "Printed text differs from the decoded barcode",
                }
        text_matches = reason is None
        minimum = self.parameters["minimum_word_confidence"]
        matched_words = None
        if minimum > 0 and "words" in inputs and text_payload.get("spatial"):
            matched_words = _matching_words(
                inputs["words"], printed, mode, text_payload, words_payload,
            )
        confidence = None
        if minimum > 0:
            confidence = _word_confidence(
                matched_words, words_payload, minimum,
            )
            if text_matches and confidence["status"] == "unavailable":
                reason = {
                    "code": "label_word_confidence_unavailable",
                    "message": "The matching text has no verified word confidence",
                }
            elif text_matches and confidence["status"] == "below_minimum":
                reason = {
                    "code": "label_word_confidence_below_minimum",
                    "message": f"Lowest OCR word confidence {confidence['lowest']:.3f} "
                               f"is below {minimum:g}",
                }
        passed = reason is None
        report = {
            "model": "printed_code_comparison_v1",
            "printed_text": text,
            "decoded_text": codes[0]["text"] if len(codes) == 1 else None,
            "normalized_printed": printed,
            "normalized_decoded": encoded,
            "normalization": mode,
            "matched": passed,
        }
        drawings = {}
        if confidence is not None:
            report.update(text_matches=text_matches, confidence=confidence)
            if text_matches and self.generate_graphics:
                boxes = tuple(
                    graphic_box(*word["bounds"], _LOW_CONFIDENCE)
                    for word in confidence["low_words"] if word["bounds"] is not None
                )
                if boxes:
                    drawings["Low-confidence printed words"] = GraphicDrawing(boxes, source="words")
        if self.parameters["diagnose_differences"]:
            report["review"] = {"status": "not_available", "spans": [], "word_boxes": []}
            review = report["review"]
            if text_matches:
                review["status"] = "match"
            elif reason["code"] == "label_text_mismatch":
                if max(len(printed), len(encoded)) > _DIFFERENCE_LIMIT:
                    review["status"] = "text_too_long"
                else:
                    spans = _comparison_spans(printed, encoded)
                    review.update(status="mismatch", spans=spans)
                    if "words" in inputs:
                        if matched_words is None:
                            matched_words = _matching_words(
                                inputs["words"], printed, mode, text_payload, words_payload,
                            )
                        boxes = _word_boxes(matched_words, spans, words_payload)
                        review["word_geometry_available"] = boxes is not None
                        if boxes is not None:
                            review["word_boxes"] = boxes
                            if self.generate_graphics and boxes:
                                drawings["Disagreeing printed words"] = GraphicDrawing(
                                    tuple(graphic_box(*row["bounds"], REJECTED) for row in boxes),
                                    source="words",
                                )
        return Result(
            {"report": report, "matched": passed},
            passed=passed,
            drawings=drawings,
            fail_reasons=[] if passed else [reason],
            message="Printed text matches the barcode" if passed else reason["message"],
        )
