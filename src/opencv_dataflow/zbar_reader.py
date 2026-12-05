"""Optional ZBar decoder using the shared barcode result contract."""

from importlib.metadata import version

import cv2
import numpy as np

from .code_readers import CodeReader, barcode_image, code_record
from .core import Port
from .parameter_validation import ValidationError
from .selection import contains

_FORMATS = (
    "AllReadable",
    "QRCODE",
    "CODE128",
    "CODE39",
    "CODE93",
    "CODABAR",
    "I25",
    "EAN13",
    "EAN8",
    "UPCA",
    "UPCE",
    "ISBN10",
    "ISBN13",
    "DATABAR",
    "DATABAR_EXP",
)
_EAN13_DERIVATIVES = {"UPCA", "ISBN10", "ISBN13"}
_ORIENTATION = {
    "UP": (0, (1, 0)),
    "RIGHT": (90, (0, 1)),
    "DOWN": (180, (-1, 0)),
    "LEFT": (270, (0, -1)),
}
_MAX_PIXELS = 8_400_000
_MAX_READS = 4095


def _backend():
    try:
        from pyzbar import pyzbar
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            'Install the ZBar extra with pip install ".[zbar]" and make its native '
            "library and dependencies available"
        ) from exc
    return pyzbar


def _ordered_corners(polygon, orientation):
    corners = (polygon if len(polygon) == 4 else cv2.boxPoints(cv2.minAreaRect(polygon))).astype(
        np.float64
    )
    delta = corners - corners.mean(axis=0)
    corners = corners[np.argsort(np.arctan2(delta[:, 1], delta[:, 0]))]
    if orientation in _ORIENTATION and len(polygon) >= 3:
        edges = np.roll(corners, -1, axis=0) - corners
        axes = (edges - np.roll(edges, 2, axis=0)) / 2
        lengths = np.maximum(np.linalg.norm(axes, axis=1), 1e-12)
        first = np.argmax((axes @ _ORIENTATION[orientation][1]) / lengths)
    else:
        first = np.argmin(corners.sum(axis=1))
    return np.roll(corners, -int(first), axis=0)


def _record(decoded):
    polygon = np.asarray(decoded.polygon, dtype=np.float32).reshape(-1, 2)
    if not len(polygon):
        raise ValidationError("ZBar returned a code without located points")
    orientation = decoded.orientation
    pose_available = len(polygon) >= 3
    code = code_record(
        decoded.data.decode("utf-8", errors="backslashreplace"),
        decoded.type,
        _ordered_corners(polygon, orientation),
    )
    code.update(
        bytes_hex=decoded.data.hex(),
        polygon=[list(point) for point in decoded.polygon],
        orientation=orientation,
        orientation_degrees=_ORIENTATION[orientation][0] if orientation in _ORIENTATION else None,
        quality=int(decoded.quality),
        pose_available=pose_available,
    )
    return code


class ReadZBarBarcode(CodeReader):
    type_id, title = "inspect.read_zbar", "Read barcodes (ZBar)"
    description = "Decode QR and linear symbols with ZBar and preserve their image-space locations."
    outputs = (*CodeReader.outputs, Port("report", "data"))
    defaults = {**CodeReader.defaults, "format": "AllReadable"}
    parameter_choices = {"format": _FORMATS}
    parameter_help = {
        "format": "Use ZBar's default formats or restrict the output to one symbol type.",
    }
    output_help = {
        "codes": "Decoded text, native bytes and type, support polygons, orientation, and quality.",
        "report": "Backend version, orientation availability, and selected format.",
    }
    preview_safe = parallel_safe = process_inputs_readonly = True

    def process(self, inputs):
        source = inputs["image"]
        if source.shape[0] * source.shape[1] > _MAX_PIXELS:
            raise ValidationError("ZBar decoding accepts up to 8,400,000 pixels")
        zbar = _backend()
        search, mask = barcode_image(inputs)
        selected = self.parameters["format"]
        symbols = None
        if selected != "AllReadable":
            names = (selected, "EAN13") if selected in _EAN13_DERIVATIVES else (selected,)
            symbols = [getattr(zbar.ZBarSymbol, name) for name in names]

        codes = []
        if search is not None:
            decoded = zbar.decode(np.ascontiguousarray(search), symbols=symbols)
            if len(decoded) > _MAX_READS:
                raise ValidationError(
                    "ZBar returned more than 4,095 detections; narrow the selection"
                )
            for item in decoded:
                if selected == "AllReadable" or item.type == selected:
                    record = _record(item)
                    if contains(mask, record["center"]):
                        codes.append(record)
        codes.sort(key=lambda item: (item["center"][1], item["center"][0], item["symbology"]))
        return self.code_result(
            source,
            codes,
            report={
                "backend": "pyzbar",
                "pyzbar_version": version("pyzbar"),
                "orientation_available": bool(zbar.ORIENTATION_AVAILABLE),
                "format": selected,
            },
        )
