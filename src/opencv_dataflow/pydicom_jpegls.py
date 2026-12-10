"""Bound and qualify a monochrome JPEG-LS Lossless codestream before GDCM."""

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


def _check_codestream(encoded, options):
    expected = (
        options["bits_stored"], options["rows"], options["columns"], 1,
    )
    if not encoded.startswith(b"\xff\xd8"):
        raise ValidationError("DICOM JPEG-LS frame needs a start-of-image marker", "path")
    position = 2
    component = None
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
            if component is None or bytes(segment) != bytes((1, component, 0, 0, 0, 0)):
                raise ValidationError("DICOM JPEG-LS needs one lossless monochrome scan", "path")
            _check_entropy_end(encoded, end)
            return
        elif marker == 0xF8:
            if len(segment) != 11 or segment[0] != 1:
                raise ValidationError("Unsupported JPEG-LS preset or mapping table", "path")
        elif marker not in (0xDD, 0xFE) and not 0xE0 <= marker <= 0xEF:
            raise ValidationError("Unsupported JPEG-LS frame marker", "path")
        position = end
    raise ValidationError("DICOM JPEG-LS header is truncated or has no scan", "path")


def check_jpegls_options(options):
    from pydicom.pixels.decoders import JPEGLSLosslessDecoder

    bits, stored = options["bits_allocated"], options["bits_stored"]
    if not (bits == stored == 8 or bits == 16 and 9 <= stored <= 16):
        raise ValidationError("JPEG-LS needs 8-bit or 9–16-bit monochrome precision", "path")
    if "gdcm" not in JPEGLSLosslessDecoder.available_plugins:
        raise RuntimeError('Install the JPEG-LS codec in the app environment: pip install ".[dicom-jpegls]"')


def read_jpegls_frame(stream, items, options):
    from pydicom.encaps import encapsulate_buffer
    from pydicom.pixels.decoders import JPEGLSLosslessDecoder
    encoded = read_encoded_frame(stream, items, _CODEC)
    _check_codestream(encoded, options)
    with BytesIO(encoded) as frame:
        with encapsulate_buffer([frame]) as pixel_data:
            pixels, _ = JPEGLSLosslessDecoder.as_array(
                pixel_data, index=0, number_of_frames=1, pixel_vr="OB",
                decoding_plugin="gdcm", **options,
            )
    return pixels


def decode_jpegls_frame(stream, frame_number, frame_count, options, maximum_bytes):
    check_jpegls_options(options)
    items = indexed_frame_ranges(stream, frame_count, _CODEC)[frame_number - 1]
    if sum(size for _, size in items) > maximum_bytes:
        raise ValidationError(
            "DICOM JPEG-LS frame exceeds Maximum encoded MiB", "maximum_encoded_mib"
        )
    return read_jpegls_frame(stream, items, options)
