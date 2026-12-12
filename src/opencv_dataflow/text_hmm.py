"""Pinned native Viterbi OCR over single-word inspection crops."""

import hashlib
import json
import math
import os
import re
import string
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .core import Port, Result
from .graphics_layers import GraphicDrawing, graphic_box, graphic_object
from .images import format_image, opencv_image
from .managed_process import ManagedProcess
from .ml_common import local_path
from .ocr import rectangular_ocr_crops
from .parameter_validation import NumericRange, ValidationError
from .processing import ImageTool, image_value
from .selection import selection_mask

ALPHABET = string.ascii_letters + string.digits
METHOD = "opencv_hmm_viterbi_knn"
POLARITIES = ("dark on light", "light on dark")
MAX_CROPS = 16
MAX_WORD_LENGTH = 24
MAX_SOURCE_PIXELS = 8_400_000
MAX_CROP_PIXELS = 524_288
MAX_TOTAL_PIXELS = 2_097_152
MAX_CLASSIFIER_BYTES = 8 * 1024**2
_WORKER = Path(__file__).with_name("text_hmm_worker.py").resolve()
_SHA256 = re.compile(r"[a-fA-F0-9]{64}")
_SCORE = re.compile(r"confidence: ([0-9.eE+-]+) text:([A-Za-z0-9]+)")
_RESULT_MARKER = "DATAFLOW_HMM_READ="


def transition_table(lexicon, smoothing):
    """Keep the classifier's fixed class order and smooth unseen transitions."""
    factory = getattr(getattr(cv2, "text", None), "createOCRHMMTransitionsTable", None)
    if factory is None:
        raise ValidationError("HMM recognition requires OpenCV contrib text")
    uniform = np.full((len(ALPHABET), len(ALPHABET)), 1 / len(ALPHABET), dtype=np.float64)
    if not lexicon:
        return uniform
    table = factory(ALPHABET, lexicon)
    # The native helper divides unseen rows by zero.
    unseen = ~np.isfinite(table).all(axis=1) | (table.sum(axis=1) == 0)
    table[unseen] = uniform[unseen]
    return (1 - smoothing) * table + smoothing * uniform


def transition_digest(table):
    canonical = np.asarray(table, dtype="<f8", order="C").tobytes()
    return hashlib.sha256(ALPHABET.encode("ascii") + canonical).hexdigest()


def parse_worker_reads(output, expected):
    """Associate the native masked-run confidence lines with single-word calls."""
    reads, pending = [], []
    for line in output.splitlines():
        if line.startswith("confidence:"):
            parts = _SCORE.fullmatch(line)
            if parts is None:
                raise ValidationError("Native HMM emitted an invalid confidence record")
            score = float(parts[1])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValidationError("Native HMM confidence is outside [0, 1]")
            pending.append((parts[2], score))
        elif line.startswith(_RESULT_MARKER):
            record = json.loads(line[len(_RESULT_MARKER) :])
            decoded = record["text"]
            if (
                record["index"] != len(reads)
                or not isinstance(decoded, str)
                or decoded != "".join(word for word, score in pending if score > 0)
            ):
                raise ValidationError("Native HMM text and confidence records differ")
            reads.append((decoded, pending))
            pending = []
    if pending or len(reads) != expected:
        raise ValidationError("HMM worker did not return all crop results")
    return reads


def recognize_word_masks(masks, raw_model, table, timeout, cancelled):
    if cancelled():
        raise InterruptedError("HMM recognition cancelled")
    with TemporaryDirectory(prefix="dataflow-hmm-") as directory:
        work = Path(directory)
        model_name = "classifier.xml.gz" if raw_model.startswith(b"\x1f\x8b") else "classifier.xml"
        (work / model_name).write_bytes(raw_model)
        np.savez(work / "masks.npz", *masks)
        np.save(work / "transitions.npy", table, allow_pickle=False)
        worker = ManagedProcess(
            [sys.executable, "-I", str(_WORKER), model_name, ALPHABET],
            work,
            os.environ.copy(),
            memory_limit=1024**3,
        )
        try:
            status = worker.wait(timeout, cancelled)
            output = worker.tail()
            if status:
                lines = [
                    line
                    for line in output.splitlines()
                    if not line.startswith("DATAFLOW_CHILD_PID=")
                ]
                detail = f" {lines[-1][:500]}" if lines else ""
                raise ValidationError(f"HMM OCR worker failed (exit {status}).{detail}")
        except TimeoutError as exc:
            raise TimeoutError("HMM recognition timed out") from exc
        except InterruptedError as exc:
            raise InterruptedError("HMM recognition cancelled") from exc
        finally:
            worker.close()
    return parse_worker_reads(output, len(masks))


def word_mask(gray, selection, bounds, polarity, pad):
    x, y, width, height = bounds
    if width * height > MAX_CROP_PIXELS or max(width, height) > 2048:
        raise ValidationError("HMM OCR crop exceeds the size limit. Select one word per region.")
    image = gray[y : y + height, x : x + width]
    local_selection = None if selection is None else selection[y : y + height, x : x + width] != 0
    samples = image if local_selection is None else image[local_selection].reshape(-1, 1)
    if not samples.size or samples.min() == samples.max():
        return None, None
    flag = cv2.THRESH_BINARY_INV if polarity == POLARITIES[0] else cv2.THRESH_BINARY
    threshold, _ = cv2.threshold(samples, 0, 255, flag | cv2.THRESH_OTSU)
    _, mask = cv2.threshold(image, threshold, 255, flag)
    if local_selection is not None:
        mask[~local_selection] = 0
    left, top, width, height = cv2.boundingRect(mask)
    if min(width, height) < 2:
        return None, None
    tight = mask[top : top + height, left : left + width]
    contours, _ = cv2.findContours(tight, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 48:
        raise ValidationError("HMM OCR crop has too many components. Select one word per region.")
    mask = cv2.copyMakeBorder(tight, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    return mask, [x + left, y + top, width, height]


class RecognizeTextHMM(ImageTool):
    type_id, title = "cv.recognize_text_hmm", "Recognize text (native HMM)"
    category, block_type, subtype = "Inspection", "Inspection", "Text inspection"
    description = "Recognize a word per crop with a pinned OpenCV KNN classifier and Viterbi prior."
    inputs = (
        Port("image"),
        Port("regions", "data", required=False, required_when_connected=True),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image"),
        Port("text", "text"),
        Port("reads", "data"),
        Port("count", "number"),
        Port("report", "data"),
    )
    defaults = {
        "classifier_path": "",
        "classifier_sha256": "",
        "lexicon": [],
        "transition_smoothing": 0.4,
        "transition_sha256": "",
        "strict_lexicon": False,
        "polarity": POLARITIES[0],
        "padding": 8,
        "minimum_confidence": 0.0,
        "minimum_reads": 1,
        "timeout_seconds": 12.0,
    }
    parameter_choices = {"polarity": POLARITIES}
    parameter_ranges = {
        "transition_smoothing": NumericRange(0.0001, 1),
        "padding": NumericRange(0, 32, whole=True),
        "minimum_confidence": NumericRange(0, 1),
        "minimum_reads": NumericRange(0, MAX_CROPS, whole=True),
        "timeout_seconds": NumericRange(0.2, 60),
    }
    parameter_help = {
        "classifier_path": "OpenCV text HMM KNN classifier XML or XML.GZ.",
        "classifier_sha256": "Expected hash of the classifier file. Required for recognition.",
        "lexicon": "Case-sensitive expected words used to learn character-pair transitions.",
        "transition_smoothing": "Fraction of uniform prior mixed into observed transitions.",
        "transition_sha256": "Optional hash of the generated transitions and classifier alphabet.",
        "strict_lexicon": "Reject decoded words outside the configured lexicon.",
        "polarity": "Foreground contrast used to create the binary character mask.",
        "padding": "Background border added around the foreground before native recognition.",
        "minimum_confidence": "Inclusive minimum native Viterbi path score for accepted reads.",
        "minimum_reads": "Fewest accepted crops required to pass. Zero allows no accepted reads.",
        "timeout_seconds": "Time limit for loading and recognizing all the crops.",
    }
    input_help = {
        "regions": "Up to 16 OCR regions, with one word per source-grid crop.",
        "mask": "Exclude pixels during foreground binarization.",
        "region": "Restrict the word crop or intersect it with the mask.",
    }
    output_help = {
        "reads": "Read status, raw decoder score, and foreground bounds in each source crop.",
        "report": "Decoder and OpenCV version, alphabet, model hash and transition hash.",
    }
    payload_reference = "image"
    project_asset_parameters = (*ImageTool.project_asset_parameters, "classifier_path")
    preview_safe = parallel_safe = process_inputs_readonly = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if not isinstance(p["classifier_path"], str):
            raise ValidationError("Choose an OpenCV HMM classifier file", "classifier_path")
        for key in ("classifier_sha256", "transition_sha256"):
            if not isinstance(p[key], str) or (p[key] and not _SHA256.fullmatch(p[key])):
                raise ValidationError("Expected a SHA-256 hash with 64 hex digits", key)
        lexicon = p["lexicon"]
        if (
            not isinstance(lexicon, list)
            or len(lexicon) > 1024
            or any(
                not isinstance(word, str)
                or not 1 <= len(word) <= MAX_WORD_LENGTH
                or not all(char in ALPHABET for char in word)
                for word in lexicon
            )
            or len(set(lexicon)) != len(lexicon)
        ):
            raise ValidationError(
                "Use up to 1,024 distinct alphanumeric words of 1–24 characters", "lexicon"
            )
        if type(p["strict_lexicon"]) is not bool or (p["strict_lexicon"] and not lexicon):
            raise ValidationError(
                "Strict lexicon requires at least one expected word", "lexicon", "strict_lexicon"
            )

    def process(self, inputs):
        source = inputs["image"]
        image = image_value(source, (np.uint8, np.uint16, np.float32))
        if not image.size or image.shape[0] * image.shape[1] > MAX_SOURCE_PIXELS:
            raise ValidationError(
                "HMM OCR needs a nonempty image of at most 8.4 million pixels", "image"
            )
        if image.dtype == np.float32 and (image.min() < 0 or image.max() > 1):
            raise ValidationError("Float OCR images must use intensity values in [0, 1]", "image")
        p = self.parameters
        model = self.classifier_bytes()
        table = transition_table(p["lexicon"], float(p["transition_smoothing"]))
        transitions = transition_digest(table)
        if p["transition_sha256"] and p["transition_sha256"].lower() != transitions:
            raise ValidationError(
                "Generated transitions differ from the pinned SHA-256", "transition_sha256"
            )
        selection = selection_mask(inputs, source)
        crops = rectangular_ocr_crops(inputs, selection, self.input_payloads, MAX_CROPS)
        gray = format_image(opencv_image(source), "gray", "uint8")
        masks, reads, queued = [], [], []
        total_pixels = 0
        for index, (crop, region_id) in enumerate(crops):
            mask, bounds = word_mask(gray, selection, crop, p["polarity"], int(p["padding"]))
            read = {
                "region_id": region_id,
                "crop_index": index,
                "crop": list(crop),
                "bounds": bounds,
                "text": "",
                "confidence": None,
                "status": "no_foreground",
                "accepted": False,
            }
            reads.append(read)
            if mask is not None:
                total_pixels += mask.size
                if total_pixels > MAX_TOTAL_PIXELS:
                    raise ValidationError("HMM OCR crops exceed the total pixel limit")
                masks.append(mask)
                queued.append(read)
        if masks:
            native = recognize_word_masks(
                masks, model, table, float(p["timeout_seconds"]), self._cancelled
            )
            for read, (decoded, scores) in zip(queued, native, strict=True):
                self.rate_read(read, decoded, scores)
        return self.publish(source, reads, transitions)

    def classifier_bytes(self):
        p = self.parameters
        if not p["classifier_path"].strip() or not p["classifier_sha256"]:
            raise ValidationError(
                "Configure the HMM classifier file and SHA-256",
                "classifier_path",
                "classifier_sha256",
            )
        path = local_path(self, p["classifier_path"])
        if not path.name.lower().endswith((".xml", ".xml.gz")) or not path.is_file():
            raise ValidationError(
                "Choose an existing OpenCV classifier XML or XML.GZ file", "classifier_path"
            )
        with path.open("rb") as stream:
            raw = stream.read(MAX_CLASSIFIER_BYTES + 1)
        if not raw or len(raw) > MAX_CLASSIFIER_BYTES:
            raise ValidationError("HMM classifier must contain up to 8 MiB", "classifier_path")
        if hashlib.sha256(raw).hexdigest() != p["classifier_sha256"].lower():
            raise ValidationError("HMM classifier SHA-256 differs", "classifier_sha256")
        return raw

    def rate_read(self, read, decoded, scores):
        p = self.parameters
        read["text"] = decoded
        if len(scores) > 1:
            read["status"] = "multiple_words"
        elif not decoded:
            read["status"] = "no_read"
        else:
            read["confidence"] = score = scores[0][1]
            if p["strict_lexicon"] and decoded not in p["lexicon"]:
                read["status"] = "outside_lexicon"
            elif score < float(p["minimum_confidence"]):
                read["status"] = "below_confidence"
            else:
                read.update(status="accepted", accepted=True)

    def publish(self, source, reads, transitions):
        p = self.parameters
        accepted = [entry["text"] for entry in reads if entry["accepted"]]
        passed = len(accepted) >= p["minimum_reads"]
        drawings = {}
        if self.generate_graphics:
            objects = []
            for entry in reads:
                if entry["bounds"] is None:
                    continue
                x, y, w, h = entry["bounds"]
                color = (70, 220, 140) if entry["accepted"] else (60, 80, 240)
                objects.append(graphic_box(x, y, w, h, color))
                if entry["text"]:
                    objects.append(
                        graphic_object("text", [(x, max(0, y - 4))], color, text=entry["text"])
                    )
            if objects:
                drawings["HMM text reads"] = GraphicDrawing(tuple(objects))
        report = {
            "method": METHOD,
            "opencv": cv2.__version__,
            "classifier_sha256": p["classifier_sha256"].lower(),
            "alphabet": ALPHABET,
            "transition_sha256": transitions,
            "confidence_kind": "native_viterbi_path_score",
            "bounds_kind": "foreground_in_source_crop",
            "crop_count": len(reads),
            "accepted_count": len(accepted),
        }
        return Result(
            {
                "image": source,
                "text": "\n".join(accepted),
                "reads": reads,
                "count": len(accepted),
                "report": report,
            },
            passed=passed,
            fail_reasons=[]
            if passed
            else [
                {
                    "code": "text_hmm.count",
                    "message": "Fewer accepted words than requested",
                }
            ],
            drawings=drawings,
            message=f"Read {len(accepted)} of {len(reads)} word crops",
        )
