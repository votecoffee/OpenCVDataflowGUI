"""Ticketed Matrox Iris GTX acquisition through a local one-shot bridge."""

import hashlib
import io
import json
import math
import os
import re
import struct
import uuid
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from PIL import Image

from .core import Block, Port, Result
from .managed_process import ManagedProcess
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, frame
from .visual_style import INDUSTRIAL

_PREFIX = "OPENCV_DATAFLOW_MATROX_GTX_"
_MAX_ARCHIVE_BYTES = 20_000_000
_MAX_PIXELS = 16_000_000
_FILES = {"frame.png", "frame.txt", "frame.jpg", "frame.bmp"}
_AXES = ("x", "y", "z", "w", "p", "r")
_NUMERIC_FIELD = re.compile(
    r"Exposure Time|Gain|Focus|Total Execution Time|"
    r"Model Finder [0-9]+ (?:Score|Angle|X|Y|Scale|Execution Time)|"
    r"Intensity Check [0-9]+ (?:Avg|Min|Max|STD|Execution Time)"
)
_WORKER = """
import os
import sys
from pathlib import Path

bridge, capture = map(Path, sys.argv[1:])
sys.path.insert(0, str(bridge.parent))
from gtx import shot

password = os.environ.pop("OPENCV_DATAFLOW_MATROX_GTX_PASSWORD")
shot(capture, password)
"""


class CaptureError(ValueError):
    """An acquisition or correlation failure with a safe public message."""


def _bounded_read(path, limit):
    try:
        if not path.is_file() or path.stat().st_size > limit:
            raise CaptureError("Capture file is missing or exceeds its size limit")
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
    except OSError as exc:
        raise CaptureError("Capture file could not be read") from exc
    if not 0 < len(data) <= limit:
        raise CaptureError("Capture file is empty or exceeds its size limit")
    return data


def _archive_index(items):
    if not isinstance(items, list) or not 2 <= len(items) <= len(_FILES):
        raise CaptureError("Receipt does not describe one archive group")
    entries, groups = {}, set()
    for item in items:
        if not isinstance(item, dict):
            raise CaptureError("Malformed archive entry")
        name, remote, digest = (item.get(key, "") for key in ("name", "remote", "sha256"))
        if (
            not all(isinstance(value, str) for value in (name, remote, digest))
            or name not in _FILES
            or name in entries
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or not remote
            or len(remote) > 512
            or "\\" in remote
        ):
            raise CaptureError("Invalid or duplicate capture file in receipt")
        path = PurePosixPath(remote)
        if path.is_absolute() or ".." in path.parts or path.suffix.lower() != Path(name).suffix:
            raise CaptureError("Archive name or image extension does not match receipt")
        groups.add(path.with_suffix(""))
        entries[name] = item
    if len(groups) != 1 or not {"frame.png", "frame.txt"} <= entries.keys():
        raise CaptureError("Receipt requires a raw PNG and report from a single archive group")
    return entries, next(iter(groups)).name


def _verified_bytes(directory, entry, limit):
    path = directory / entry["name"]
    if path.resolve() != path:
        raise CaptureError("Capture artifacts must be siblings of the receipt")
    data = _bounded_read(path, limit)
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise CaptureError(f"Capture checksum mismatch for {entry['name']}")
    return data


def _decode(directory, entry, raw):
    data = _verified_bytes(directory, entry, _MAX_ARCHIVE_BYTES)
    try:
        with Image.open(io.BytesIO(data), formats=("PNG",) if raw else ("JPEG",)) as header:
            width, height = header.size
            if width * height > _MAX_PIXELS or (
                raw and header.mode not in {"L", "I;16", "I;16B"}
            ):
                raise CaptureError("Expected a bounded native monochrome PNG or annotation JPEG")
        flags = cv2.IMREAD_UNCHANGED if raw else cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags)
    except (OSError, ValueError, cv2.error, Image.DecompressionBombError) as exc:
        if isinstance(exc, CaptureError):
            raise
        raise CaptureError("Capture image could not be decoded") from exc
    if (
        image is None
        or image.shape[:2] != (height, width)
        or list(image.shape) != entry.get("shape")
        or (raw and (image.ndim != 2 or image.dtype not in (np.uint8, np.uint16)))
    ):
        raise CaptureError("Decoded image does not match the receipt shape or pixel type")
    return image


def _read_report(data, recipe_id, inspection_passed):
    try:
        lines = data.decode("utf-8-sig").splitlines()
    except UnicodeError as exc:
        raise CaptureError("Capture report must be UTF-8 text") from exc
    fields = {}
    for line in lines:
        key, separator, value = line.partition(":")
        key = key.strip()
        if not separator or not key:
            continue
        if key in fields:
            raise CaptureError("Capture report contains a duplicate field")
        fields[key] = value.strip()
    expected = "pass" if inspection_passed else "fail"
    if (
        fields.get("PLC Trigger", "").lower() != "true"
        or fields.get("Recipe ID", "") != str(recipe_id)
        or fields.get("Overall Pass or Fail", "").lower() != expected
    ):
        raise CaptureError("Camera report trigger, recipe or inspection disagrees with receipt")
    return fields


def _controller_result(receipt):
    word_bytes = receipt.get("result_hex")
    if not isinstance(word_bytes, str) or not re.fullmatch(r"[0-9a-fA-F]{128}", word_bytes):
        raise CaptureError("Expected one complete 64-byte Assembly 110 result")
    raw = bytes.fromhex(word_bytes)
    passed, failed = bool(raw[0] & 4), bool(raw[0] & 8)
    flags = raw[33]
    recipe_id, *magnitudes, area = struct.unpack_from("<8H", raw, 34)
    if (
        passed == failed
        or receipt.get("overall_pass") is not passed
        or receipt.get("overall_fail") is not failed
        or receipt.get("flags33") != flags
        or receipt.get("recipe_before") != recipe_id
        or receipt.get("words_34_48") != [recipe_id, *magnitudes, area]
    ):
        raise CaptureError("Assembly 110 values disagree with the receipt")
    positive = {axis: bool(flags & (1 << index)) for index, axis in enumerate(_AXES)}
    measurements = {
        "recipe_id": recipe_id,
        "axis_words": dict(zip(_AXES, magnitudes, strict=True)),
        "axis_positive": positive,
        "percent_area_word": area,
        "offset_pass": bool(flags & 64),
        "calibration_mismatch": bool(flags & 128),
    }
    return passed, measurements


def read_matrox_capture(receipt_path, include_annotated=False):
    """Verify the committed shot and decode images from one correlated archive group."""
    path = Path(receipt_path).resolve()
    data = _bounded_read(path, 128_000)
    try:
        receipt = json.loads(data.decode("utf-8-sig"))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise CaptureError("Capture receipt is not valid UTF-8 JSON") from exc
    if (
        not isinstance(receipt, dict)
        or receipt.get("ok") is not True
        or receipt.get("close_confirmed") is not True
        or receipt.get("outputs_released") is not True
        or type(receipt.get("exit")) is not int
        or receipt["exit"] != 0
        or receipt.get("image") != "frame.png"
    ):
        raise CaptureError("Capture receipt does not confirm a completed and released shot")
    passed, measurements = _controller_result(receipt)
    entries, basename = _archive_index(receipt.get("files"))
    report_data = _verified_bytes(path.parent, entries["frame.txt"], 128_000)
    fields = _read_report(report_data, measurements["recipe_id"], passed)
    numeric = {}
    for key, value in fields.items():
        if _NUMERIC_FIELD.fullmatch(key):
            try:
                number = float(value)
            except ValueError:
                continue
            if math.isfinite(number):
                numeric[key] = number
    measurements["report_values"] = numeric
    image = _decode(path.parent, entries["frame.png"], raw=True)
    annotated = (
        _decode(path.parent, entries["frame.jpg"], raw=False)
        if include_annotated and "frame.jpg" in entries
        else NO_VALUE
    )
    info = {
        "capture_id": hashlib.sha256(data).hexdigest(),
        "archive_basename": basename,
        "raw_sha256": entries["frame.png"]["sha256"],
        "report_sha256": entries["frame.txt"]["sha256"],
        "host_request_utc": receipt.get("request_utc", "")
        if isinstance(receipt.get("request_utc"), str) else "",
        "camera_archive_time": fields.get("Image Time Stamp", ""),
        "association": "unique_archive_group+trigger+recipe+inspection",
        "recipe_name": fields.get("Recipe", ""),
        "recipe_id": measurements["recipe_id"],
        "inspection_passed": passed,
        "capture_ok": True,
    }
    return image, annotated, passed, measurements, info


def acquire_matrox_capture(timeout, cancelled, include_annotated):
    """Invoke the host-approved bridge once and latch uncertain outcomes on disk."""
    python, bridge, root = (Path(os.environ.get(_PREFIX + key, "")) for key in (
        "PYTHON", "BRIDGE", "CAPTURE_ROOT"
    ))
    if (
        not all(path.is_absolute() for path in (python, bridge, root))
        or not python.is_file()
        or not bridge.is_file()
        or bridge.name != "gtx.py"
        or not root.is_dir()
        or not os.environ.get(_PREFIX + "PASSWORD")
    ):
        raise CaptureError("Configure the local Matrox bridge environment before live capture")
    root = root.resolve()
    attempt = uuid.uuid4().hex
    guard = root / "acquisition.hold"
    if cancelled():
        raise InterruptedError
    try:
        with guard.open("x", encoding="utf-8") as stream:
            stream.write(attempt + "\n")
    except FileExistsError as exc:
        raise CaptureError("Matrox acquisition is active or held pending operator review") from exc
    capture = root / attempt
    worker = None
    try:
        try:
            worker = ManagedProcess(
                [str(python), "-I", "-c", _WORKER, str(bridge), str(capture)],
                bridge.parent, dict(os.environ),
            )
            if worker.wait(timeout, cancelled):
                raise CaptureError("The local bridge did not finish successfully")
        finally:
            if worker is not None:
                worker.close()
        if cancelled():
            raise InterruptedError
        result = read_matrox_capture(capture / "shot.json", include_annotated)
        guard.unlink()
        return result
    except Exception as exc:
        raise CaptureError(
            "Live Matrox acquisition held. Review the private capture folder and verify "
            "camera and output state before clearing acquisition.hold"
        ) from exc


class MatroxGtxCapture(Block):
    type_id, title = "input.matrox_gtx", "Matrox Iris GTX capture"
    category = block_type = INDUSTRIAL
    subtype = "Matrox"
    preview_safe = False
    requires_serial_execution = True
    defaults = {
        "mode": "replay",
        "receipt_path": "",
        "include_annotated": False,
        "live_enabled": False,
        "timeout_seconds": 85.0,
    }
    parameter_choices = {"mode": ("replay", "live")}
    parameter_ranges = {"timeout_seconds": NumericRange(1, 180)}
    project_path_parameters = ("receipt_path",)
    parameter_help = {
        "mode": "Replay a saved receipt or invoke the local approved one-shot bridge.",
        "receipt_path": "Replay receipt with its raw PNG and camera report in the same folder.",
        "include_annotated": "Decode the optional archived JPG for display.",
        "live_enabled": "Permit live mode when the local bridge, Enable and rising Trigger agree.",
        "timeout_seconds": "Maximum time waiting for a live bridge response.",
    }
    inputs = (
        Port("enable", "boolean", required=False),
        Port("trigger", "boolean", required=False, required_when_connected=True),
    )
    input_help = {
        "enable": "A true level is required at a live trigger edge.",
        "trigger": "Live capture uses a rising edge. A replay runs on each activation.",
    }
    outputs = (
        Port("image", "image", required=False),
        Port("capture_ok", "boolean", required=False),
        Port("inspection_passed", "boolean", required=False),
        Port("measurements", "data", required=False),
        Port("info", "data", required=False),
        Port("annotated", "image", required=False),
    )
    output_help = {
        "image": "Native monochrome PNG pixels for external inspection.",
        "capture_ok": "True when the receipt, result, report and raw image agree.",
        "inspection_passed": "The camera program's independent pass/fail judgment.",
        "measurements": "Raw assembly words, axis signs and selected numeric report fields.",
        "info": "Capture digest, image evidence, archive name and independent clock readings.",
        "annotated": "Optional camera-rendered JPEG for display.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exposed_outputs.remove("annotated")
        self._trigger_high = False
        self._attempted = False
        self.description = "Replay or acquire one verified, ticketed Matrox Iris GTX capture."
        self.documentation = (
            "<p>Replay a completed shot from the local bridge. Native image pixels go to the "
            "next inspection even if the camera inspection fails. Live mode needs local "
            "setup, Enable and a rising Trigger. See docs/matrox-gtx.md.</p>"
        )

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if any(type(p[name]) is not bool for name in ("include_annotated", "live_enabled")):
            raise ValidationError("Use booleans for the annotation and live controls")
        if not isinstance(p["receipt_path"], str):
            raise ValidationError("Choose a receipt path", "receipt_path")
        if self.recipe_bindings:
            raise ValidationError("Matrox acquisition settings cannot be recipe-bound")

    def copy_runtime_from(self, other):
        self._trigger_high = other._trigger_high

    def issue_source_ticket(self):
        live = self.parameters["mode"] == "live"
        high = bool(self.last_inputs.get("trigger", False))
        rising = high and not self._trigger_high
        self._trigger_high = high
        self._attempted = not self._cancelled() and (
            not live or (
                self.parameters["live_enabled"] and self.last_inputs.get("enable", False) and rising
            )
        )
        return super().issue_source_ticket() if self._attempted else None

    def process(self, inputs):
        outputs = {port.name: NO_VALUE for port in self.outputs}
        if not self._attempted:
            return Result(outputs, message="Matrox capture is waiting for activation")
        p = self.parameters
        try:
            if p["mode"] == "live":
                image, annotated, passed, measurements, info = acquire_matrox_capture(
                    p["timeout_seconds"], self._cancelled, p["include_annotated"],
                )
            else:
                if not p["receipt_path"]:
                    raise CaptureError("Choose a saved shot.json to replay")
                receipt = (self.project_dir or Path.cwd()) / p["receipt_path"]
                image, annotated, passed, measurements, info = read_matrox_capture(
                    receipt, p["include_annotated"],
                )
        except (CaptureError, OSError, InterruptedError) as exc:
            message = (
                str(exc) if isinstance(exc, CaptureError) else "Matrox acquisition interrupted"
            )
            outputs.update(capture_ok=False, info={"capture_ok": False, "mode": p["mode"]})
            return Result(
                outputs,
                passed=False,
                message=message,
                fail_reasons=[{"code": "matrox.capture_failed", "message": message}],
                event_data={"capture_ok": False},
            )
        info["mode"] = p["mode"]
        outputs.update(
            image=image, annotated=annotated, capture_ok=True, inspection_passed=passed,
            measurements=measurements, info=info,
        )
        spatial = frame([image.shape[1], image.shape[0]], f"{self.id}:{info['capture_id']}")
        return Result(
            outputs,
            payloads={"image": {"spatial": spatial, "matrox_capture": info}},
            message="Matrox capture verified",
            event_data={
                "capture_ok": True, "inspection_passed": passed, "capture_id": info["capture_id"],
            },
        )
