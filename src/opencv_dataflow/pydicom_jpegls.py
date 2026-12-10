"""Bound and qualify monochrome JPEG-LS codestreams before GDCM."""

import struct
from io import BytesIO

from .parameter_validation import ValidationError
from .pydicom_encapsulation import indexed_frame_ranges, read_encoded_frame

_CODEC = "JPEG-LS"


def _check_entropy_end(encoded, start):
    position = start
    while (marker := encoded.find(b"\xff", position)) != -1 and marker + 1 < len(encoded):
        code = encoded[marker + 1]
        if code == 0xFF:
            position = marker + 1  # Marker fill byte.
        elif code < 0x80 or 0xD0 <= code <= 0xD7:
            position = marker + 2  # JPEG-LS bit stuffing or a restart marker.
        elif code == 0xD9:
            end = marker + 2
            if end == len(encoded) or (end == len(encoded) - 1 and encoded[end] == 0):
                return
            break
        else:
            break
    raise ValidationError("DICOM JPEG-LS needs one complete scan and end marker", "path")


def _check_near_preset(segment, near, precision):
    maximum = (1 << precision) - 1
    if near > min(255, maximum // 2):
        raise ValidationError("JPEG-LS NEAR exceeds its sample-range limit", "path")
    if segment is None:
        return
    declared, t1, t2, t3, reset = struct.unpack_from(">5H", segment, 1)
    if declared not in (0, maximum):
        raise ValidationError("JPEG-LS Near-Lossless requires full-range MAXVAL", "path")
    if (t1, t2, t3) != (0, 0, 0) and not near < t1 <= t2 <= t3 <= maximum:
        raise ValidationError("Invalid JPEG-LS Near-Lossless preset thresholds", "path")
    if reset != 0 and not 3 <= reset <= max(255, maximum):
        raise ValidationError("Invalid JPEG-LS Near-Lossless preset reset value", "path")


def _check_codestream(encoded, options, *, near_lossless=False):
    expected = (
        options["bits_stored"], options["rows"], options["columns"], 1,
    )
    if not encoded.startswith(b"\xff\xd8"):
        raise ValidationError("DICOM JPEG-LS frame needs a start-of-image marker", "path")
    position = 2
    component = None
    preset = None
    while position + 4 <= len(encoded):
        if encoded[position:position + 2] == b"\xff\xff":
            position += 1
            continue
        if encoded[position] != 0xFF:
            break
        marker = encoded[position + 1]
        length, = struct.unpack_from(">H", encoded, position + 2)
        end = position + 2 + length
        if length < 2 or end > len(encoded):
            break
        segment = memoryview(encoded)[position + 4:end]
        if marker == 0xF7:
            if component is not None or len(segment) != 9:
                raise ValidationError("DICOM JPEG-LS needs one monochrome frame header", "path")
            if struct.unpack_from(">BHHB", segment) != expected or bytes(segment[7:]) != b"\x11\0":
                raise ValidationError("JPEG-LS codestream dimensions or precision differ from DICOM", "path")
            component = segment[6]
        elif marker == 0xDA:
            prefix = bytes((1, component, 0)) if component is not None else None
            if prefix is None or len(segment) != 6 or segment[:3] != prefix or segment[4:] != b"\0\0":
                raise ValidationError("DICOM JPEG-LS needs one monochrome scan without a mapping or point transform", "path")
            near = segment[3]
            if near_lossless:
                _check_near_preset(preset, near, options["bits_stored"])
            elif near != 0:
                raise ValidationError("DICOM JPEG-LS needs one lossless monochrome scan", "path")
            _check_entropy_end(encoded, end)
            return
        elif marker == 0xF8:
            if len(segment) != 11 or segment[0] != 1:
                raise ValidationError("Unsupported JPEG-LS preset or mapping table", "path")
            if near_lossless:
                if preset is not None:
                    raise ValidationError("Duplicate JPEG-LS Near-Lossless preset", "path")
                preset = segment
        elif marker not in (0xDD, 0xFE) and not 0xE0 <= marker <= 0xEF:
            raise ValidationError("Unsupported JPEG-LS frame marker", "path")
        position = end
    raise ValidationError("DICOM JPEG-LS header is truncated or has no scan", "path")


def _decoder(near_lossless):
    from pydicom.pixels.decoders import JPEGLSLosslessDecoder, JPEGLSNearLosslessDecoder

    return JPEGLSNearLosslessDecoder if near_lossless else JPEGLSLosslessDecoder


def index_jpegls_frames(stream, frame_count, options, *, near_lossless=False):
    bits, stored = options["bits_allocated"], options["bits_stored"]
    if not (bits == stored == 8 or bits == 16 and 9 <= stored <= 16):
        raise ValidationError("JPEG-LS needs 8-bit or 9–16-bit monochrome precision", "path")
    if "gdcm" not in _decoder(near_lossless).available_plugins:
        raise RuntimeError('Install the JPEG-LS codec in the app environment: pip install ".[dicom-jpegls]"')
    return indexed_frame_ranges(stream, frame_count, _CODEC)


def read_jpegls_frame(stream, items, options, *, near_lossless=False):
    from pydicom.encaps import encapsulate_buffer

    encoded = read_encoded_frame(stream, items, _CODEC)
    _check_codestream(encoded, options, near_lossless=near_lossless)
    with BytesIO(encoded) as frame:
        with encapsulate_buffer([frame]) as pixel_data:
            pixels, _ = _decoder(near_lossless).as_array(
                pixel_data, index=0, number_of_frames=1, pixel_vr="OB",
                decoding_plugin="gdcm", **options,
            )
    return pixels


def decode_jpegls_frame(stream, frame_number, frame_count, options, maximum_bytes, *, near_lossless=False):
    items = index_jpegls_frames(stream, frame_count, options, near_lossless=near_lossless)[frame_number - 1]
    if sum(size for _, size in items) > maximum_bytes:
        raise ValidationError(
            "DICOM JPEG-LS frame exceeds Maximum encoded MiB", "maximum_encoded_mib"
        )
    return read_jpegls_frame(stream, items, options, near_lossless=near_lossless)
