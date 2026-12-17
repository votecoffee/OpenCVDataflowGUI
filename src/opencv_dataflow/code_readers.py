"""Decode 2D and linear codes with OpenCV and retain their image-space geometry."""

import copy
import uuid

import cv2
import numpy as np

from .core import Block, Port, Result
from .features import overlay_image
from .graphics_layers import GraphicDrawing, draw_object, graphic_object
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, frame, image_with_payload
from .processing import finite, gray_image
from .qr_detector import DEFAULTS, HELP, RANGES, REFINEMENT, make_detector, validate_qr
from .result_graphics import ACCEPTED
from .selection import SELECTION_INPUTS, selection_mask

QR_DEFAULTS = {
    **DEFAULTS,
    "mode": "multi",
    "eps_x": 0.2,
    "eps_y": 0.1,
    "use_alignment_markers": True,
}
QR_CHOICES = {
    "backend": ("standard", "aruco"),
    "aruco_corner_refinement": tuple(REFINEMENT),
}
QR_RANGES = {
    **RANGES,
    "eps_x": NumericRange(0),
    "eps_y": NumericRange(0),
}
QR_HELP = {
    **HELP,
    "eps_x": "Standard backend only: horizontal finder-pattern scan tolerance.",
    "eps_y": "Standard backend only: vertical finder-pattern scan tolerance.",
    "use_alignment_markers": "Standard only: refine QR geometry using alignment markers.",
}


def barcode_image(inputs):
    gray = gray_image(inputs["image"], (np.uint8,))
    mask = selection_mask(inputs, gray)
    if mask is None:
        return gray, None
    return (np.where(mask, gray, np.uint8(255)) if mask.any() else None), mask


def qr_search_image(inputs, parameters):
    source = inputs["image"]
    if source.shape[0] * source.shape[1] > parameters["maximum_pixels"]:
        raise ValidationError("Image exceeds the configured QR pixel limit", "maximum_pixels")
    image, _ = barcode_image(inputs)
    return image


def code_geometry(symbology, corners):
    corners = np.asarray(corners)
    return {
        "symbology": symbology,
        "corners": corners.tolist(),
        "center": corners.mean(axis=0).tolist(),
    }


def code_record(value, symbology, corners):
    return {"text": value, **code_geometry(symbology, corners)}


def code_graphics(code, corner_order, *, default_label="", color=ACCEPTED):
    corners = np.asarray(code["corners"], dtype=float)
    top_left, top_right, bottom_right, bottom_left = corners[list(corner_order)]
    origin = np.asarray(code["center"])
    axis_x = (top_right - top_left + bottom_right - bottom_left) / 2
    axis_y = (bottom_left - top_left + bottom_right - top_right) / 2
    return (
        graphic_object("polyline", corners, color, closed=True),
        graphic_object("arrow", (origin, origin + 0.35 * axis_x), (40, 40, 240)),
        graphic_object("arrow", (origin, origin + 0.35 * axis_y), (40, 220, 40)),
        graphic_object(
            "label", (corners.min(axis=0),), color, text=code.get("text", default_label),
        ),
    )


def annotated_codes(
    block, source, codes, corner_order, layer_name, *, default_label="", layer_style=None,
):
    overlay = overlay_image(source) if block.parameters["draw_overlay"] else None
    if overlay is None and not block.generate_graphics:
        return None, {}
    layers = {}
    for code in codes:
        name, color = layer_style(code) if layer_style else (layer_name, ACCEPTED)
        layers.setdefault(name, []).extend(
            code_graphics(code, corner_order, default_label=default_label, color=color)
        )
    if overlay is not None and layers:
        transform = np.eye(3)
        for objects in layers.values():
            for graphic in objects:
                draw_object(overlay, graphic, transform)
    drawings = (
        {name: GraphicDrawing(tuple(objects)) for name, objects in layers.items()}
        if block.generate_graphics else {}
    )
    return overlay, drawings


class CodeReader(Block):
    pose_corner_order = (0, 1, 2, 3)
    composes_result_image = True
    category, block_type, subtype = "Inspection", "Inspection", "Code reading"
    inputs = SELECTION_INPUTS
    outputs = (Port("codes", "data"), Port("count", "number"), Port("overlay", required=False))
    defaults = {"minimum_reads": 1, "draw_overlay": True}
    parameter_ranges = {"minimum_reads": NumericRange(0, 4095, whole=True)}

    def process(self, inputs):
        search, _ = barcode_image(inputs)
        codes = []
        if search is not None:
            decoded, symbologies, points = self.decode(search)
            if points is not None:
                for value, symbology, corners in zip(
                    decoded, symbologies, np.asarray(points).reshape(-1, 4, 2), strict=True
                ):
                    if value:
                        codes.append(code_record(value, symbology, corners))
        return self.code_result(inputs["image"], codes)

    def code_result(self, source, codes, *, layer_style=None, **extra):
        minimum = int(self.parameters["minimum_reads"])
        overlay, drawings = annotated_codes(
            self, source, codes, self.pose_corner_order, "decoded codes", layer_style=layer_style
        )
        count = len(codes)
        outputs = {
            "codes": codes,
            "count": count,
            "overlay": (
                image_with_payload(overlay, self.input_payloads.get("image", {}))
                if overlay is not None
                else NO_VALUE
            ),
            **extra,
        }
        payloads = {name: self.input_payloads.get("image", {}) for name in outputs}
        return Result(
            outputs,
            graphics={"decoded codes": overlay} if overlay is not None else {},
            drawings=drawings,
            passed=count >= minimum,
            message=f"Decoded {count} codes (minimum {minimum})",
            payloads=payloads,
            fail_reasons=[] if count >= minimum else ["code_read_count_below_minimum"],
        )


class ReadQRCode(CodeReader):
    type_id, title = "inspect.read_qr", "Read QR codes"
    preview_safe = parallel_safe = process_inputs_readonly = True
    outputs = (*CodeReader.outputs, Port("rectified", required=False), Port("info", "data", False))
    defaults = {**CodeReader.defaults, **QR_DEFAULTS}
    parameter_choices = {**QR_CHOICES, "mode": ("multi", "single", "curved")}
    parameter_ranges = {**CodeReader.parameter_ranges, **QR_RANGES}
    parameter_help = {
        **QR_HELP,
        "mode": (
            "Multi reads all decoded symbols; single chooses one. Curved requires standard. "
            "Its native quadrilateral is approximate, not the curved surface boundary."
        ),
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        validate_qr(self.parameters if parameters is None else parameters)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_outputs.remove("info")

    def process(self, inputs):
        source = inputs["image"]
        image = qr_search_image(inputs, self.parameters)
        if image is None:
            return self.qr_result(source, [], None)
        detector = make_detector(self.parameters)
        mode = self.parameters["mode"]
        if mode == "multi":
            _, texts, points, rectified_images = detector.detectAndDecodeMulti(image)
        else:
            decode = (
                detector.detectAndDecodeCurved if mode == "curved" else detector.detectAndDecode
            )
            value, points, rectified = decode(image)
            texts, rectified_images = (value,), (rectified,)
        codes = (
            [
                code_record(text, "QR_CODE", corners)
                for text, corners in zip(texts, np.asarray(points).reshape(-1, 4, 2), strict=True)
                if text
            ]
            if points is not None
            else []
        )
        rectified = rectified_images[0] if len(codes) == len(rectified_images) == 1 else None
        return self.qr_result(source, codes, rectified)

    def qr_result(self, source, codes, rectified):
        backend, mode = self.parameters["backend"], self.parameters["mode"]
        available = rectified is not None and bool(rectified.size)
        for code in codes:
            code.update(backend=backend, mode=mode, corner_model="native_detection_quadrilateral")
        info = {
            "model": "qr_read_v1",
            "backend": backend,
            "mode": mode,
            "decoded_count": len(codes),
            "corner_model": "native_detection_quadrilateral",
            "rectification": {
                "available": available,
                "coordinates": "independent_module_grid",
                "geometry": "native_curved" if mode == "curved" else "native_flat",
                "mapping_to_source": None,
                "values": "native_sampled_modules",
            },
        }
        result = self.code_result(
            source, codes, rectified=rectified if available else NO_VALUE, info=info
        )
        if available:
            context = self.input_payloads.get("image", {})
            # A nonlinear surface decoder supplies no invertible image-space map. A fresh
            # observation grid also prevents unrelated labels from sharing module graphics.
            result.payloads["rectified"] = {
                "spatial": frame(
                    rectified.shape[1::-1], f"{self.id}:qr_modules:{uuid.uuid4().hex}"
                ),
                "qr_observation": {
                    "backend": backend,
                    "mode": mode,
                    "text": codes[0]["text"],
                    "source_corners": copy.deepcopy(codes[0]["corners"]),
                    "source_spatial": copy.deepcopy(context.get("spatial")),
                    "source_pyramid": copy.deepcopy(context.get("pyramid")),
                    "mapping_to_source": None,
                },
            }
        result.event_data.update(qr_backend=backend, qr_mode=mode)
        result.message += f" ({backend} / {mode} QR)"
        return result


class DetectQRCode(Block):
    """Locate flat QR symbols without attempting to decode their payloads."""

    type_id, title = "inspect.detect_qr", "Locate QR symbols"
    category, block_type, subtype = CodeReader.category, CodeReader.block_type, CodeReader.subtype
    inputs = SELECTION_INPUTS
    outputs = (Port("detections", "data"), Port("count", "number"), Port("overlay", required=False))
    preview_safe = parallel_safe = process_inputs_readonly = composes_result_image = True
    defaults = {**QR_DEFAULTS, "minimum_detections": 1, "draw_overlay": True}
    parameter_choices = {**QR_CHOICES, "mode": ("multi", "single")}
    parameter_ranges = {**QR_RANGES, "minimum_detections": NumericRange(0, 4095, whole=True)}
    parameter_help = {
        **QR_HELP,
        "mode": "Locate one flat symbol or all detectable flat symbols. No payload is read.",
        "minimum_detections": "Minimum number of located symbols needed to pass.",
    }
    output_help = {
        "detections": "QR quadrilaterals and centers on the input image grid.",
        "count": "Number of located symbols. The block does not attempt payload decoding.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        validate_qr(self.parameters if parameters is None else parameters)

    def process(self, inputs):
        source, p = inputs["image"], self.parameters
        search = qr_search_image(inputs, p)
        detections = []
        if search is not None:
            detector = make_detector(p)
            locate = detector.detectMulti if p["mode"] == "multi" else detector.detect
            found, points = locate(search)
            if found and points is not None:
                if not np.isfinite(points).all():
                    raise ValidationError("OpenCV returned nonfinite QR corners")
                detections = [
                    {
                        **code_geometry("QR_CODE", corners),
                        "backend": p["backend"],
                        "mode": p["mode"],
                        "corner_model": "native_detection_quadrilateral",
                    }
                    for corners in np.asarray(points).reshape(-1, 4, 2)
                ]
        overlay, drawings = annotated_codes(
            self, source, detections, (0, 1, 2, 3), "located QR symbols", default_label="QR symbol"
        )
        count = len(detections)
        minimum = p["minimum_detections"]
        passed = count >= minimum
        return Result(
            {
                "detections": detections,
                "count": count,
                "overlay": (
                    image_with_payload(overlay, self.input_payloads["image"])
                    if overlay is not None else NO_VALUE
                ),
            },
            payloads={
                name: self.input_payloads["image"] for name in ("detections", "count", "overlay")
            },
            graphics={"located QR symbols": overlay} if overlay is not None else {},
            drawings=drawings,
            passed=passed,
            message=f"Located {count} QR symbols (minimum {minimum})",
            fail_reasons=[] if passed else ["qr_detection_count_below_minimum"],
        )


class ReadLinearBarcode(CodeReader):
    type_id, title = "inspect.read_barcode", "Read linear barcodes"
    pose_corner_order = (1, 2, 3, 0)  # OpenCV linear corners start at bottom left.
    defaults = {
        **CodeReader.defaults,
        "detector_scales": [0.01, 0.03, 0.06, 0.08],
        "downsampling_threshold": 512.0,
        "gradient_threshold": 64.0,
        "super_resolution_model": "",
        "super_resolution_weights": "",
    }

    def decode(self, image):
        model = self.parameters["super_resolution_model"]
        weights = self.parameters["super_resolution_weights"]
        if bool(model) != bool(weights):
            raise ValueError("Provide both barcode super-resolution model files")
        detector = (
            cv2.barcode.BarcodeDetector(model, weights)
            if model
            else (cv2.barcode.BarcodeDetector())
        )
        scales = [
            finite(value, "Detector scale", 0.000001)
            for value in self.parameters["detector_scales"]
        ]
        if not scales or any(value > 1 for value in scales):
            raise ValueError("Detector scales must be a nonempty list of fractions in (0, 1]")
        detector.setDetectorScales(scales)
        detector.setDownsamplingThreshold(
            finite(self.parameters["downsampling_threshold"], "Downsampling threshold", 1)
        )
        detector.setGradientThreshold(
            finite(self.parameters["gradient_threshold"], "Gradient threshold", 0)
        )
        _, texts, symbologies, points = detector.detectAndDecodeWithType(image)
        return texts, symbologies, points


CODE_READER_BLOCKS = (ReadQRCode, DetectQRCode, ReadLinearBarcode)
