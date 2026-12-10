"""Validate and decode bounded DICOM JPEG Baseline and Lossless frames."""

import struct
from io import BytesIO

from .parameter_validation import ValidationError
from .pydicom_encapsulation import indexed_frame_ranges, read_encoded_frame

_CODEC = "JPEG Baseline"
_LOSSLESS = "JPEG Lossless"


def is_jpeg_syntax(syntax):
    from pydicom.uid import JPEGBaseline8Bit, JPEGLossless, JPEGLosslessSV1

    return syntax in (JPEGBaseline8Bit, JPEGLossless, JPEGLosslessSV1)


def _profile(syntax):
    from pydicom.pixels.decoders import (
        JPEGBaseline8BitDecoder,
        JPEGLosslessDecoder,
        JPEGLosslessSV1Decoder,
    )
    from pydicom.uid import JPEGBaseline8Bit, JPEGLossless, JPEGLosslessSV1

    if syntax == JPEGBaseline8Bit:
        return _CODEC, JPEGBaseline8BitDecoder, "pillow", ()
    if syntax == JPEGLosslessSV1:
        return "JPEG Lossless SV1", JPEGLosslessSV1Decoder, "gdcm", (1,)
    if syntax == JPEGLossless:
        return _LOSSLESS, JPEGLosslessDecoder, "gdcm", range(1, 8)
    raise ValidationError("Unsupported DICOM JPEG transfer syntax", "path")


def index_jpeg_frames(stream, frame_count, options, *, syntax):
    codec, decoder, plugin, predictors = _profile(syntax)
    bits = options["bits_allocated"]
    stored = options["bits_stored"]
    if predictors:
        mono = options["samples_per_pixel"] == 1 and (
            (bits, stored) == (8, 8) or (bits == 16 and 9 <= stored <= 16)
        )
        rgb = (
            options["samples_per_pixel"] == 3
            and options["photometric_interpretation"] == "RGB"
            and options.get("planar_configuration") == 0
            and (bits, stored, options["pixel_representation"]) == (8, 8, 0)
        )
        if not (mono or rgb):
            raise ValidationError(
                f"DICOM {codec} needs 8- or 9–16-bit monochrome or unsigned interleaved 8-bit RGB",
                "path",
            )
    elif (bits, stored, options["pixel_representation"]) != (8, 8, 0):
        raise ValidationError("DICOM JPEG Baseline requires unsigned 8-bit samples", "path")
    if plugin not in decoder.available_plugins:
        if predictors:
            raise RuntimeError(f"Install the dicom-compression extra for {codec} (GDCM)")
        raise RuntimeError("Install Pillow with JPEG support in the app environment")
    return indexed_frame_ranges(stream, frame_count, codec)


def _quantization_ids(segment):
    if not segment or len(segment) % 65:
        raise ValidationError("JPEG Baseline needs complete 8-bit quantization tables", "path")
    for start in range(0, len(segment), 65):
        table = segment[start]
        if table > 3 or 0 in segment[start + 1:start + 65]:
            raise ValidationError("Invalid JPEG Baseline quantization table", "path")
        yield table


def _huffman_ids(segment, codec, *, lossless=False):
    position = 0
    while position + 17 <= len(segment):
        selector = segment[position]
        kind, table = selector >> 4, selector & 0x0F
        counts = segment[position + 1:position + 17]
        symbols = sum(counts)
        end = position + 17 + symbols
        if kind > 1 or table > 3 or not 1 <= symbols <= 256 or end > len(segment):
            break
        if lossless:
            categories = segment[position + 17:end]
            if kind != 0 or len(set(categories)) != symbols or max(categories) > 16:
                raise ValidationError(f"Invalid {codec} difference categories", "path")
        # At each length, a code can only use an unused prefix.
        remaining = 1
        for count in counts:
            remaining = 2 * remaining - count
            if remaining <= 0:
                raise ValidationError(f"Invalid {codec} Huffman code lengths", "path")
        yield kind, table
        position = end
    if position != len(segment) or not segment:
        raise ValidationError(f"Invalid {codec} Huffman table length or selector", "path")


def _check_entropy(encoded, start, restart_interval, codec, *, expected_restarts=None):
    position = start
    restart_count = 0
    has_data = False
    while (marker := encoded.find(b"\xff", position)) != -1 and marker + 1 < len(encoded):
        has_data = has_data or marker > position
        code = encoded[marker + 1]
        if code == 0xFF:
            position = marker + 1
        elif code == 0:
            has_data = True
            position = marker + 2  # Stuffed 0xFF in entropy data.
        elif 0xD0 <= code <= 0xD7:
            if not restart_interval or code != 0xD0 + restart_count % 8:
                raise ValidationError(f"{codec} has an unexpected restart marker", "path")
            if expected_restarts is not None and (
                not has_data or restart_count >= expected_restarts
            ):
                raise ValidationError(f"{codec} has an empty or extra restart interval", "path")
            restart_count += 1
            has_data = False
            position = marker + 2
        elif code == 0xD9 and marker > start:
            end = marker + 2
            if end == len(encoded) or (end == len(encoded) - 1 and encoded[end] == 0):
                if expected_restarts is not None and (
                    not has_data or restart_count != expected_restarts
                ):
                    raise ValidationError(
                        f"{codec} restart marker count or final interval is invalid", "path"
                    )
                return
            break
        else:
            break
    raise ValidationError(f"{codec} needs one complete scan and end marker", "path")


def _frame_components(segment, options):
    count = options["samples_per_pixel"]
    if len(segment) != 6 + 3 * count:
        raise ValidationError(
            "JPEG Baseline frame header does not match the DICOM component count", "path"
        )
    precision, rows, cols, declared_count = struct.unpack_from(">BHHB", segment)
    if (precision, rows, cols, declared_count) != (8, options["rows"], options["columns"], count):
        raise ValidationError(
            "JPEG Baseline codestream dimensions or precision differ from DICOM", "path"
        )
    ids, sampling, tables = bytes(segment[6::3]), tuple(segment[7::3]), tuple(segment[8::3])
    if len(set(ids)) != count or max(tables) > 3:
        raise ValidationError("Invalid JPEG Baseline component identifiers or quantizers", "path")
    full = (0x11,) * count
    if options["photometric_interpretation"] == "YBR_FULL_422":
        if sampling not in (full, (0x21, 0x11, 0x11), (0x22, 0x11, 0x11)):
            raise ValidationError(
                "JPEG Baseline needs 4:4:4, 4:2:2 or 4:2:0 YCbCr sampling", "path"
            )
    elif sampling != full:
        raise ValidationError("JPEG Baseline requires 1×1 sampling for monochrome or RGB", "path")
    return ids, tables


def _check_color_encoding(photometric, ids, jfif, adobe):
    if photometric == "RGB":
        matches = not jfif and adobe in (None, 0) and (
            ids == b"RGB" or (ids == b"\x01\x02\x03" and adobe == 0)
        )
    else:
        matches = ids == b"\x01\x02\x03" and adobe in (None, 1)
    if not matches:
        raise ValidationError(
            "JPEG Baseline color markers or component identifiers disagree with DICOM", "path"
        )


def _header_segments(encoded, codec):
    if not encoded.startswith(b"\xff\xd8"):
        raise ValidationError(f"{codec} frame needs a start-of-image marker", "path")
    position = 2
    header = memoryview(encoded)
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
        yield marker, header[position + 4:end], end
        position = end
    raise ValidationError(f"{codec} header is truncated or has no scan", "path")


def _check_baseline_frame(encoded, options):
    components = None
    quantizers, huffman = set(), set()
    restart_interval = 0
    jfif = False
    adobe = None
    count = options["samples_per_pixel"]
    for marker, segment, end in _header_segments(encoded, _CODEC):
        if marker == 0xC0:
            if components is not None:
                raise ValidationError("JPEG Baseline requires one SOF0 frame header", "path")
            components = _frame_components(segment, options)
        elif marker == 0xDB:
            quantizers.update(_quantization_ids(segment))
        elif marker == 0xC4:
            huffman.update(_huffman_ids(segment, _CODEC))
        elif marker == 0xDD and len(segment) == 2:
            restart_interval, = struct.unpack(">H", segment)
        elif count == 3 and marker == 0xE0 and segment[:5] == b"JFIF\0":
            jfif = True
        elif count == 3 and marker == 0xEE and segment[:5] == b"Adobe":
            if len(segment) < 12 or adobe is not None:
                raise ValidationError("Invalid or repeated JPEG Baseline Adobe marker", "path")
            adobe = segment[11]
        elif marker == 0xDA:
            if (
                components is None or len(segment) != 4 + 2 * count or segment[0] != count
                or segment[-3:] != b"\0\x3f\0"
                or segment[1:-3:2] != components[0]
            ):
                raise ValidationError("JPEG Baseline needs one sequential scan", "path")
            selectors = segment[2:-3:2]
            if not quantizers.issuperset(components[1]) or any(
                (0, selector >> 4) not in huffman or (1, selector & 0x0F) not in huffman
                for selector in selectors
            ):
                raise ValidationError("JPEG Baseline scan references missing coding tables", "path")
            if count == 3:
                _check_color_encoding(
                    options["photometric_interpretation"], components[0], jfif, adobe
                )
            _check_entropy(encoded, end, restart_interval, _CODEC)
            return
        elif marker != 0xFE and not 0xE0 <= marker <= 0xEF:
            raise ValidationError("JPEG Baseline header contains an unsupported marker", "path")


def _check_lossless_frame(encoded, options, codec, predictors):
    count = options["samples_per_pixel"]
    components = None
    restart_interval = 0
    huffman = set()
    for marker, segment, end in _header_segments(encoded, codec):
        if marker == 0xC3:
            if components is not None or len(segment) != 6 + 3 * count:
                raise ValidationError(f"{codec} needs one SOF3 header matching the component count", "path")
            precision, rows, cols, declared_count = struct.unpack_from(">BHHB", segment)
            if (
                precision not in (options["bits_stored"], options["bits_allocated"])
                or (rows, cols, declared_count) != (options["rows"], options["columns"], count)
            ):
                raise ValidationError(f"{codec} dimensions or precision differ from DICOM", "path")
            components = bytes(segment[6::3])
            if any(sampling != 0x11 for sampling in segment[7::3]) or any(segment[8::3]):
                raise ValidationError(f"{codec} needs 1×1 sampling and no quantizer", "path")
            if count == 3 and components not in (b"RGB", b"rgb", b"\x01\x02\x03"):
                raise ValidationError(f"{codec} needs RGB components in channel order", "path")
        elif marker == 0xC4:
            huffman.update(_huffman_ids(segment, codec, lossless=True))
        elif marker == 0xDD:
            if len(segment) != 2:
                raise ValidationError(f"{codec} needs a two-byte restart interval", "path")
            restart_interval, = struct.unpack(">H", segment)
            if restart_interval % options["columns"]:
                raise ValidationError(f"{codec} restart interval must span whole scan rows", "path")
        elif marker == 0xDA:
            if (
                components is None or len(segment) != 4 + 2 * count or segment[0] != count
                or segment[1:-3:2] != components or segment[-3] not in predictors
                or segment[-2:] != b"\0\0"
            ):
                supported = "1" if len(predictors) == 1 else "1–7"
                raise ValidationError(
                    f"{codec} needs one scan with predictor {supported} and zero point transform", "path"
                )
            if any(
                selector & 0x0F or (0, selector >> 4) not in huffman
                for selector in segment[2:-3:2]
            ):
                raise ValidationError(f"{codec} scan needs a defined DC table", "path")
            sample_count = options["rows"] * options["columns"]
            expected_restarts = (sample_count - 1) // restart_interval if restart_interval else 0
            _check_entropy(
                encoded, end, restart_interval, codec, expected_restarts=expected_restarts,
            )
            return
        elif count == 3 and 0xE0 <= marker <= 0xEF and (
            segment[:4] == b"JFIF"
            or (marker == 0xEE and segment[:5] == b"Adobe" and (len(segment) < 12 or segment[11]))
        ):
            raise ValidationError(f"{codec} color marker conflicts with RGB", "path")
        elif marker != 0xFE and not 0xE0 <= marker <= 0xEF:
            raise ValidationError(f"{codec} header contains an unsupported marker", "path")


def _read_rgb(encoded):
    import numpy as np
    from PIL import Image

    # libjpeg uses the validated component identifiers and APP markers to choose
    # RGB passthrough or YCbCr-to-RGB conversion, including chroma upsampling.
    with Image.open(BytesIO(encoded), formats=("JPEG",)) as image:
        if image.mode != "RGB":
            raise ValidationError("JPEG Baseline decoder did not produce RGB pixels", "path")
        return np.asarray(image)


def read_jpeg_frame(stream, items, options, *, syntax):
    from pydicom.encaps import encapsulate_buffer

    codec, decoder, plugin, predictors = _profile(syntax)
    encoded = read_encoded_frame(stream, items, codec)
    if predictors:
        _check_lossless_frame(encoded, options, codec, predictors)
    else:
        _check_baseline_frame(encoded, options)
        if options["samples_per_pixel"] == 3:
            return _read_rgb(encoded)
    with BytesIO(encoded) as frame:
        with encapsulate_buffer([frame]) as pixel_data:
            pixels, properties = decoder.as_array(
                pixel_data, index=0, number_of_frames=1, pixel_vr="OB",
                decoding_plugin=plugin, **options,
            )
    if options["samples_per_pixel"] == 3 and properties["photometric_interpretation"] != "RGB":
        raise ValidationError(f"{codec} decoder did not preserve RGB components", "path")
    return pixels


def decode_jpeg_frame(stream, frame_number, frame_count, options, maximum_bytes, *, syntax):
    items = index_jpeg_frames(stream, frame_count, options, syntax=syntax)[frame_number - 1]
    if sum(size for _, size in items) > maximum_bytes:
        codec, _, _, _ = _profile(syntax)
        raise ValidationError(f"DICOM {codec} frame exceeds Maximum encoded MiB", "maximum_encoded_mib")
    return read_jpeg_frame(stream, items, options, syntax=syntax)
