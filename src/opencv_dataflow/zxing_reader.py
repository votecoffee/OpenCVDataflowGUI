"""Optional multi-format barcode decoding with ZXing-C++."""

from collections import defaultdict

import cv2
import numpy as np

from .code_readers import CodeReader, barcode_image, code_record
from .core import Port, Result
from .parameter_validation import NumericRange
from .payloads import NO_VALUE
from .selection import contains

FORMATS = (
    "AllReadable",
    "AllLinear",
    "AllMatrix",
    "AllIndustrial",
    "AllRetail",
    "AllGS1",
    "DataMatrix",
    "Code128",
    "Code39",
    "Code93",
    "ITF",
    "ITF14",
    "Codabar",
    "EANUPC",
    "EAN13",
    "EAN8",
    "UPCA",
    "UPCE",
    "DataBar",
    "QRCode",
    "MicroQRCode",
    "RMQRCode",
    "PDF417",
    "MicroPDF417",
    "Aztec",
    "MaxiCode",
)


def search_windows(shape, rows, columns, margin):
    height, width = shape
    whole = (0, 0, width, height)
    yield whole
    rows, columns = min(rows, height), min(columns, width)
    seen = {whole}
    for row in range(rows):
        top = max(0, height * row // rows - margin)
        bottom = min(height, height * (row + 1) // rows + margin)
        for column in range(columns):
            left = max(0, width * column // columns - margin)
            right = min(width, width * (column + 1) // columns + margin)
            window = (left, top, right, bottom)
            if window not in seen:
                seen.add(window)
                yield window


def same_symbol(corners, previous):
    if corners == previous:
        return True
    first = cv2.convexHull(np.asarray(corners, np.float32))
    second = cv2.convexHull(np.asarray(previous, np.float32))
    total = cv2.contourArea(first) + cv2.contourArea(second)
    if min(len(first), len(second)) < 3:
        return False
    intersection = cv2.intersectConvexConvex(first, second)[0]
    return intersection > 0 and intersection >= 0.5 * (total - intersection)


class ReadZXingBarcode(CodeReader):
    type_id, title = "inspect.read_zxing", "Read barcodes (ZXing)"
    outputs = (*CodeReader.outputs, Port("errors", "data"))
    defaults = {
        **CodeReader.defaults,
        "format": "DataMatrix",
        "try_rotate": True,
        "try_downscale": True,
        "try_invert": True,
        "text_mode": "HRI",
        "binarizer": "LocalAverage",
        "is_pure": False,
        "ean_add_on": "Ignore",
        "report_decode_errors": False,
        "tile_rows": 1,
        "tile_columns": 1,
        "tile_margin": 64,
    }
    parameter_choices = {
        "format": FORMATS,
        "text_mode": ("HRI", "Plain", "ECI", "Escaped", "Hex", "HexECI"),
        "binarizer": ("LocalAverage", "GlobalHistogram", "FixedThreshold", "BoolCast"),
        "ean_add_on": ("Ignore", "Read", "Require"),
    }
    parameter_ranges = {
        **CodeReader.parameter_ranges,
        "tile_rows": NumericRange(1, 8, whole=True),
        "tile_columns": NumericRange(1, 8, whole=True),
        "tile_margin": NumericRange(0, 512, whole=True),
    }
    parameter_help = {
        "format": "Limit decoding to a specific symbology or a group of formats.",
        "try_downscale": "Also search at reduced image resolutions.",
        "text_mode": "Choose how decoded bytes are formatted as text. HRI formats GS1 data.",
        "is_pure": "Use only for an aligned image containing one isolated barcode.",
        "ean_add_on": "Control reading EAN/UPC supplementary codes.",
        "report_decode_errors": "Emit invalid detections from the whole-frame pass.",
        "tile_rows": "Additional search grid rows. One row and one column search only once.",
        "tile_columns": "Additional search grid columns. Whole-frame reads are retained first.",
        "tile_margin": "Pixels added on each side of each grid cell, clipped to the image.",
    }

    def process(self, inputs):
        try:
            import zxingcpp
        except ImportError as exc:
            raise RuntimeError(
                "ZXing barcode reading needs the barcodes extra (pip install .[barcodes])"
            ) from exc
        search, mask = barcode_image(inputs)
        codes, errors = [], []
        if search is None:
            return self.code_result(inputs["image"], codes, errors=errors)
        p = self.parameters
        options = {
            "formats": getattr(zxingcpp.BarcodeFormat, p["format"]),
            "try_rotate": p["try_rotate"],
            "try_downscale": p["try_downscale"],
            "try_invert": p["try_invert"],
            "text_mode": getattr(zxingcpp.TextMode, p["text_mode"]),
            "binarizer": getattr(zxingcpp.Binarizer, p["binarizer"]),
            "is_pure": p["is_pure"],
            "ean_add_on_symbol": getattr(zxingcpp.EanAddOnSymbol, p["ean_add_on"]),
        }
        positions = defaultdict(list)
        windows = search_windows(
            search.shape, int(p["tile_rows"]), int(p["tile_columns"]), int(p["tile_margin"]),
        )
        for index, (left, top, right, bottom) in enumerate(windows):
            if self._cancelled():
                return Result(
                    {port.name: NO_VALUE for port in self.outputs},
                    passed=False, message="Barcode search cancelled",
                )
            barcodes = zxingcpp.read_barcodes(
                np.ascontiguousarray(search[top:bottom, left:right]),
                return_errors=index == 0 and p["report_decode_errors"],
                **options,
            )
            for barcode in barcodes:
                position = barcode.position
                corners = [
                    (point.x + left, point.y + top)
                    for point in (
                        position.top_left,
                        position.top_right,
                        position.bottom_right,
                        position.bottom_left,
                    )
                ]
                symbology, payload = barcode.format.name, barcode.bytes.hex()
                record = code_record(barcode.text, symbology, corners)
                if not contains(mask, record["center"]):
                    continue
                record.update(
                    symbology_identifier=barcode.symbology_identifier,
                    orientation_degrees=barcode.orientation,
                    content_type=barcode.content_type.name,
                    bytes_hex=payload,
                )
                if not barcode.valid:
                    errors.append({**record, "error": str(barcode.error)})
                    continue
                prior = positions[symbology, payload]
                if index and any(same_symbol(record["corners"], earlier) for earlier in prior):
                    continue
                prior.append(record["corners"])
                codes.append(record)
        return self.code_result(inputs["image"], codes, errors=errors)
