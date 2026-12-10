"""Validate and decode unsigned monochrome DICOM JPEG Baseline frames."""

import struct
from io import BytesIO

from .parameter_validation import ValidationError
from .pydicom_encapsulation import indexed_frame_ranges, read_encoded_frame

_CODEC = "JPEG Baseline"


def index_jpeg_frames(stream, frame_count, options):
    from pydicom.pixels.decoders import JPEGBaseline8BitDecoder

    if (options["bits_allocated"], options["bits_stored"], options["pixel_representation"]) != (8, 8, 0):
        raise ValidationError("DICOM JPEG Baseline requires unsigned 8-bit monochrome samples", "path")
    if "pillow" not in JPEGBaseline8BitDecoder.available_plugins:
        raise RuntimeError("Install Pillow with JPEG support in the app environment")
    return indexed_frame_ranges(stream, frame_count, _CODEC)


def _quantization_ids(segment):
    if not segment or len(segment) % 65:
        raise ValidationError("JPEG Baseline needs complete 8-bit quantization tables", "path")
    for start in range(0, len(segment), 65):
        table = segment[start]
        if table > 3 or 0 in segment[start + 1:start + 65]:
            raise ValidationError("Invalid JPEG Baseline quantization table", "path")
        yield table


def _huffman_ids(segment):
    position = 0
    while position + 17 <= len(segment):
        selector = segment[position]
        kind, table = selector >> 4, selector & 0x0F
        counts = segment[position + 1:position + 17]
        symbols = sum(counts)
        end = position + 17 + symbols
        if kind > 1 or table > 3 or not 1 <= symbols <= 256 or end > len(segment):
            break
        # At each length, a code can only use an unused prefix.
        remaining = 1
        for count in counts:
            remaining = 2 * remaining - count
            if remaining <= 0:
                raise ValidationError("Invalid JPEG Baseline Huffman code lengths", "path")
        yield kind, table
        position = end
    if position != len(segment) or not segment:
        raise ValidationError("Invalid JPEG Baseline Huffman table length or selector", "path")


def _check_entropy(encoded, start, restart_interval):
    position = start
    next_restart = 0
    while (marker := encoded.find(b"\xff", position)) != -1 and marker + 1 < len(encoded):
        code = encoded[marker + 1]
        if code == 0xFF:
            position = marker + 1
        elif code == 0:
            position = marker + 2  # Stuffed 0xFF in entropy data.
        elif restart_interval and code == 0xD0 + next_restart:
            next_restart = (next_restart + 1) % 8
            position = marker + 2
        elif code == 0xD9 and marker > start:
            end = marker + 2
            if end == len(encoded) or (end == len(encoded) - 1 and encoded[end] == 0):
                return
            break
        else:
            break
    raise ValidationError("JPEG Baseline needs one complete scan and end marker", "path")


def _check_baseline_frame(encoded, options):
    if not encoded.startswith(b"\xff\xd8"):
        raise ValidationError("JPEG Baseline frame needs a start-of-image marker", "path")
    position = 2
    component = quantizer = None
    quantizers, huffman = set(), set()
    restart_interval = 0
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
        if marker == 0xC0:
            if component is not None or len(segment) != 9:
                raise ValidationError("JPEG Baseline requires one monochrome SOF0 frame header", "path")
            precision, rows, cols, count, component, sampling, quantizer = struct.unpack(">BHHBBBB", segment)
            if (precision, rows, cols, count) != (8, options["rows"], options["columns"], 1):
                raise ValidationError("JPEG Baseline codestream dimensions or precision differ from DICOM", "path")
            if sampling != 0x11 or quantizer > 3:
                raise ValidationError("JPEG Baseline requires 1×1 monochrome component sampling", "path")
        elif marker == 0xDB:
            quantizers.update(_quantization_ids(segment))
        elif marker == 0xC4:
            huffman.update(_huffman_ids(segment))
        elif marker == 0xDD and len(segment) == 2:
            restart_interval, = struct.unpack(">H", segment)
        elif marker == 0xDA:
            if (
                component is None or len(segment) != 6
                or segment[:2] != bytes((1, component)) or segment[3:] != b"\0\x3f\0"
            ):
                raise ValidationError("JPEG Baseline needs one sequential monochrome scan", "path")
            dc, ac = segment[2] >> 4, segment[2] & 0x0F
            if quantizer not in quantizers or (0, dc) not in huffman or (1, ac) not in huffman:
                raise ValidationError("JPEG Baseline scan references missing coding tables", "path")
            _check_entropy(encoded, end, restart_interval)
            return
        elif marker != 0xFE and not 0xE0 <= marker <= 0xEF:
            raise ValidationError("JPEG Baseline header contains an unsupported marker", "path")
        position = end
    raise ValidationError("JPEG Baseline header is truncated or has no scan", "path")


def read_jpeg_frame(stream, items, options):
    from pydicom.encaps import encapsulate_buffer
    from pydicom.pixels.decoders import JPEGBaseline8BitDecoder

    encoded = read_encoded_frame(stream, items, _CODEC)
    _check_baseline_frame(encoded, options)
    with BytesIO(encoded) as frame:
        with encapsulate_buffer([frame]) as pixel_data:
            pixels, _ = JPEGBaseline8BitDecoder.as_array(
                pixel_data, index=0, number_of_frames=1, pixel_vr="OB",
                decoding_plugin="pillow", **options,
            )
    return pixels


def decode_jpeg_frame(stream, frame_number, frame_count, options, maximum_bytes):
    items = index_jpeg_frames(stream, frame_count, options)[frame_number - 1]
    if sum(size for _, size in items) > maximum_bytes:
        raise ValidationError("DICOM JPEG Baseline frame exceeds Maximum encoded MiB", "maximum_encoded_mib")
    return read_jpeg_frame(stream, items, options)
