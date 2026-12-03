"""OpenEXR file and buffer compatibility for builds without the OpenCV codec."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .parameter_validation import ValidationError

EXR_MAGIC = b"\x76\x2f\x31\x01"
MAX_EXR_BYTES = 128 * 1024**2
MAX_EXR_PIXELS = 16_777_216
BGR = ("B", "G", "R")


def native_exr_available():
    try:
        return bool(cv2.haveImageWriter(".exr"))
    except cv2.error:
        return False


def require_openexr():
    try:
        import OpenEXR
    except ImportError as exc:
        raise ValidationError(
            "Image codec .exr is unavailable in this OpenCV build. Install the 'exr' extra "
            "or use an OpenCV build with OpenEXR enabled."
        ) from exc
    return OpenEXR


def encode_exr(image, parameters):
    library = require_openexr()
    storage = np.float16 if parameters["exr_storage"] == "float16" else np.float32
    pixels = image.astype(storage, copy=False)
    names = (*BGR, "A") if pixels.ndim == 3 and pixels.shape[2] == 4 else BGR
    channels = (
        {"Y": pixels}
        if pixels.ndim == 2
        else {name: np.ascontiguousarray(pixels[..., i]) for i, name in enumerate(names)}
    )
    compression = parameters["exr_compression"].upper()
    header = {
        "compression": getattr(library.Compression, f"{compression}_COMPRESSION"),
        "type": library.scanlineimage,
    }
    if compression in ("DWAA", "DWAB"):
        header["dwaCompressionLevel"] = float(parameters["exr_dwa_level"])
    try:
        with TemporaryDirectory(prefix="ocvdf-exr-") as folder:
            path = Path(folder) / "encoded.exr"
            with library.File(header, channels) as output:
                output.write(str(path))
            with path.open("rb") as file:
                data = file.read(MAX_EXR_BYTES + 1)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValidationError(f"OpenEXR could not encode the image: {exc}") from exc
    if not data.startswith(EXR_MAGIC) or len(data) > MAX_EXR_BYTES:
        raise ValidationError("OpenEXR output is invalid or exceeds the 128 MiB codec limit")
    return np.frombuffer(data, np.uint8)


def _raster_layout(exr, library, expected_size):
    if len(exr.parts) != 1 or exr.header().get("type") != library.scanlineimage:
        raise ValidationError("OpenEXR input must be one flat scanline part")
    header = exr.header()
    start, end = header["dataWindow"]
    width, height = (int(hi) - int(lo) + 1 for lo, hi in zip(start, end, strict=True))
    if width < 1 or height < 1 or width * height > MAX_EXR_PIXELS:
        raise ValidationError("OpenEXR data window exceeds the image pixel limit")
    if expected_size is not None and (width, height) != expected_size:
        raise ValidationError("Decoded image size differs from the packet")
    channels = header["channels"]
    names = {channel.name for channel in channels}
    if any(channel.xSampling != 1 or channel.ySampling != 1 for channel in channels):
        raise ValidationError("OpenEXR input needs full-resolution channels")
    for order in (("Y",), BGR, (*BGR, "A")):
        if names == set(order):
            return (height, width), order
    raise ValidationError("OpenEXR input needs Y, RGB or RGBA channels")


def decode_exr(buffer, expected_size=None):
    library = require_openexr()
    if len(buffer) > MAX_EXR_BYTES:
        raise ValidationError("OpenEXR exceeds the 128 MiB codec limit")
    try:
        with TemporaryDirectory(prefix="ocvdf-exr-") as folder:
            path = Path(folder) / "input.exr"
            path.write_bytes(buffer)
            with library.File(str(path), separate_channels=True, header_only=True) as header:
                shape, order = _raster_layout(header, library, expected_size)
            with library.File(str(path), separate_channels=True) as image:
                planes = tuple(image.channels()[name].pixels for name in order)
                if any(
                    plane.dtype not in (np.float16, np.float32) or plane.shape != shape
                    for plane in planes
                ):
                    raise ValidationError("OpenEXR channels must contain half or float samples")
                if len(planes) == 1:
                    return planes[0].astype(np.float32, copy=False)
                return np.stack(planes, axis=-1, dtype=np.float32)
    except ValidationError:
        raise
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        raise ValidationError(f"OpenEXR could not decode the image: {exc}") from exc
