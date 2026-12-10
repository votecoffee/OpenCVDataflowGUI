"""Qualify a bounded, reversible monochrome JPEG 2000 Part 1 codestream."""

import struct
from io import BytesIO

from .parameter_validation import ValidationError
from .pydicom_encapsulation import indexed_frame_ranges, read_encoded_frame


_MAX_TILES = 4096
_MAX_PARTS_PER_TILE = 32
_MAX_QUALITY_LAYERS = 32
_MAX_CUSTOM_PRECINCT_PACKETS = 1_048_576


def check_jpeg2000_options(options):
    from pydicom.pixels.decoders import JPEG2000LosslessDecoder

    bits, stored = options["bits_allocated"], options["bits_stored"]
    if not (bits == stored == 8 or bits == 16 and 9 <= stored <= 16):
        raise ValidationError("JPEG 2000 needs 8-bit or 9–16-bit monochrome precision", "path")
    if "gdcm" not in JPEG2000LosslessDecoder.available_plugins:
        raise RuntimeError(
            'Install the JPEG 2000 codec in the app environment: pip install ".[dicom-compression]"'
        )


def _marker_segment(encoded, position, limit):
    if position + 4 > limit or encoded[position] != 0xFF:
        raise ValidationError("JPEG 2000 marker segment is truncated", "path")
    marker = encoded[position + 1]
    length, = struct.unpack_from(">H", encoded, position + 2)
    end = position + 2 + length
    if length < 2 or end > limit:
        raise ValidationError("JPEG 2000 marker length exceeds the codestream", "path")
    return marker, memoryview(encoded)[position + 4:end], end


def _check_size(segment, options):
    if len(segment) != 39:
        raise ValidationError("JPEG 2000 needs one baseline monochrome component", "path")
    profile, width, height, x, y, tile_width, tile_height, tile_x, tile_y, count, sample, dx, dy = (
        struct.unpack(">H8IHBBB", segment)
    )
    if profile not in (0, 1, 2) or count != 1 or dx != 1 or dy != 1:
        raise ValidationError("JPEG 2000 needs one baseline monochrome component", "path")
    if (width - x, height - y) != (options["columns"], options["rows"]):
        raise ValidationError("JPEG 2000 codestream dimensions differ from DICOM", "path")
    if any((x, y, tile_x, tile_y)):
        raise ValidationError("JPEG 2000 needs zero image and tile origins in the codestream", "path")
    if not (1 <= tile_width <= width and 1 <= tile_height <= height):
        raise ValidationError("Invalid JPEG 2000 tile dimensions", "path")
    tile_count = ((width + tile_width - 1) // tile_width) * ((height + tile_height - 1) // tile_height)
    if tile_count > _MAX_TILES:
        raise ValidationError(f"JPEG 2000 exceeds {_MAX_TILES} tiles per frame", "path")
    precision, signed = (sample & 0x7F) + 1, sample >> 7
    if (precision, signed) != (options["bits_stored"], options["pixel_representation"]):
        raise ValidationError("JPEG 2000 codestream precision or signedness differs from DICOM", "path")
    return (width, height), (tile_width, tile_height), tile_count


def _axis_precincts(length, tile_length, scale, step):
    count = 0
    for tile_start in range(0, length, tile_length):
        start = (tile_start + scale - 1) // scale
        end = (min(tile_start + tile_length, length) + scale - 1) // scale
        if start < end:
            count += (end + step - 1) // step - start // step
    return count


def _check_precincts(precincts, image_size, tile_size, layers):
    packets = 0
    width, height = image_size
    tile_width, tile_height = tile_size
    for resolution, spec in enumerate(precincts):
        x_exponent, y_exponent = spec & 0x0F, spec >> 4
        if resolution and (x_exponent == 0 or y_exponent == 0):
            raise ValidationError("Invalid JPEG 2000 precinct size above the coarsest resolution", "path")
        scale = 1 << (len(precincts) - 1 - resolution)
        x_count = _axis_precincts(width, tile_width, scale, 1 << x_exponent)
        y_count = _axis_precincts(height, tile_height, scale, 1 << y_exponent)
        # The rectangular tile grid contains every combination of the axis intervals.
        packets += x_count * y_count * layers
        if packets > _MAX_CUSTOM_PRECINCT_PACKETS:
            raise ValidationError(
                f"JPEG 2000 custom precincts exceed {_MAX_CUSTOM_PRECINCT_PACKETS:,} packets per frame",
                "path",
            )


def _check_coding(segment, image_size, tile_size):
    if len(segment) < 10:
        raise ValidationError("JPEG 2000 coding parameters are truncated", "path")
    flags, progression, layers, transform_components, levels, block_x, block_y, style, wavelet = (
        struct.unpack_from(">BBHBBBBBB", segment)
    )
    if transform_components != 0 or wavelet != 1:
        raise ValidationError("JPEG 2000 needs reversible monochrome coding", "path")
    if not 1 <= layers <= _MAX_QUALITY_LAYERS:
        raise ValidationError(f"JPEG 2000 needs 1–{_MAX_QUALITY_LAYERS} quality layers", "path")
    if flags & ~0x07 or progression > 4 or style & ~0x3F or block_x + block_y > 8:
        raise ValidationError("JPEG 2000 needs a baseline coding style", "path")
    if levels >= min(tile_size).bit_length():
        raise ValidationError("JPEG 2000 decomposition exceeds its tile dimensions", "path")
    precincts = segment[10:]
    if len(precincts) != (levels + 1 if flags & 1 else 0):
        raise ValidationError("JPEG 2000 precinct count does not match its coding parameters", "path")
    if precincts:
        _check_precincts(precincts, image_size, tile_size, layers)
    return levels


def _check_packets(encoded, position, end):
    while (marker := encoded.find(b"\xff", position, end)) != -1:
        if marker + 1 >= end:
            break
        code = encoded[marker + 1]
        if code < 0x90 or code == 0x92:
            position = marker + 2  # Stuffed packet data or end of packet header.
        elif code == 0x91 and marker + 6 <= end and encoded[marker + 2:marker + 4] == b"\0\x04":
            position = marker + 6  # Skip the SOP packet number as it may contain marker bytes.
        else:
            raise ValidationError("JPEG 2000 packet data contains an unexpected marker", "path")


def _tile_lengths(segments, tile_count):
    entries = []
    totals = [0] * tile_count
    implicit_indices = None
    for sequence in range(len(segments)):
        segment = segments.get(sequence)
        if segment is None:
            raise ValidationError("JPEG 2000 tile-length table segments must start at zero and be consecutive", "path")
        flags = segment[1]
        index_bytes = (flags >> 4) & 3
        if flags & ~0x70 or index_bytes == 3:
            raise ValidationError("Invalid JPEG 2000 tile-length table flags", "path")
        if implicit_indices is not None and implicit_indices != (index_bytes == 0):
            raise ValidationError("JPEG 2000 tile-length tables must consistently encode tile indices", "path")
        implicit_indices = index_bytes == 0
        layout = struct.Struct(">" + ("", "B", "H")[index_bytes] + ("I" if flags & 0x40 else "H"))
        if (len(segment) - 2) % layout.size:
            raise ValidationError("JPEG 2000 tile-length table has an incomplete entry", "path")
        for entry in layout.iter_unpack(segment[2:]):
            tile = len(entries) if implicit_indices else entry[0]
            length = entry[-1]
            if tile >= tile_count or (index_bytes == 1 and tile == 255) or length < 14:
                raise ValidationError("Invalid tile index or length in JPEG 2000 tile-length table", "path")
            totals[tile] += 1
            if totals[tile] > _MAX_PARTS_PER_TILE:
                raise ValidationError(f"JPEG 2000 exceeds {_MAX_PARTS_PER_TILE} parts per tile", "path")
            entries.append((tile, length))
    return entries, totals


def _check_tiles(encoded, position, end, tile_count, length_segments):
    lengths, totals = _tile_lengths(length_segments, tile_count)
    received = [0] * tile_count
    declared = [0] * tile_count
    length_index = 0
    while position < end:
        tile_start = position
        marker, segment, position = _marker_segment(encoded, position, end)
        if marker != 0x90 or len(segment) != 8:
            raise ValidationError("JPEG 2000 needs a tile-part header at each tile boundary", "path")
        tile, size, part, parts = struct.unpack(">HIBB", segment)
        if tile >= tile_count:
            raise ValidationError("JPEG 2000 tile index is out of range", "path")
        if part != received[tile]:
            raise ValidationError("JPEG 2000 tile parts are duplicated or out of sequence", "path")
        tile_end = tile_start + size if size else end
        if not position + 2 < tile_end <= end:
            raise ValidationError("JPEG 2000 tile-part length exceeds its bounds", "path")
        if lengths:
            if length_index == len(lengths) or lengths[length_index] != (tile, tile_end - tile_start):
                raise ValidationError("JPEG 2000 tile-length table does not match the tile part", "path")
            length_index += 1
        # A complete length table can supply a count omitted from the part header.
        total = totals[tile] or parts or 1
        if max(total, parts) > _MAX_PARTS_PER_TILE:
            raise ValidationError(f"JPEG 2000 exceeds {_MAX_PARTS_PER_TILE} parts per tile", "path")
        if part >= total or parts not in (0, total) or declared[tile] not in (0, total):
            raise ValidationError("Invalid or inconsistent JPEG 2000 tile-part count", "path")
        declared[tile] = total
        while position < tile_end and encoded[position:position + 2] != b"\xff\x93":
            marker, _, position = _marker_segment(encoded, position, tile_end)
            if marker not in (0x58, 0x64):  # Packet lengths and comments.
                raise ValidationError("Unsupported JPEG 2000 tile-header marker or coding override", "path")
        if position + 2 >= tile_end:
            raise ValidationError("JPEG 2000 tile part is missing packet data", "path")
        _check_packets(encoded, position + 2, tile_end)
        received[tile] += 1
        position = tile_end
    if length_index != len(lengths):
        raise ValidationError("JPEG 2000 tile-length table lists absent tile parts", "path")
    if 0 in received:
        raise ValidationError("JPEG 2000 codestream does not contain every declared tile", "path")
    if received != declared:
        raise ValidationError("JPEG 2000 codestream does not contain every declared tile part", "path")


def _check_codestream(encoded, options):
    if not encoded.startswith(b"\xff\x4f"):
        raise ValidationError("DICOM JPEG 2000 needs a raw codestream", "path")
    end = len(encoded) - (3 if encoded.endswith(b"\xff\xd9\0") else 2)
    if end <= 2 or encoded[end:end + 2] != b"\xff\xd9":
        raise ValidationError("JPEG 2000 codestream is missing its end marker", "path")
    marker, segment, position = _marker_segment(encoded, 2, end)
    if marker != 0x51:
        raise ValidationError("JPEG 2000 codestream needs an image size marker", "path")
    image_size, tile_size, tile_count = _check_size(segment, options)

    levels = quantization = None
    length_segments = {}
    while position < end and encoded[position:position + 2] != b"\xff\x90":
        marker, segment, position = _marker_segment(encoded, position, end)
        if marker == 0x52 and levels is None:
            levels = _check_coding(segment, image_size, tile_size)
        elif marker == 0x5C and quantization is None:
            quantization = segment
        elif marker == 0x55:
            if len(segment) < 4 or segment[0] in length_segments:
                raise ValidationError("JPEG 2000 tile-length table segment is empty, truncated, or duplicated", "path")
            length_segments[segment[0]] = segment
        elif marker != 0x64:  # Comment metadata.
            raise ValidationError("Unsupported JPEG 2000 main-header marker", "path")
    if levels is None or quantization is None or len(quantization) != 2 + 3 * levels or quantization[0] & 0x1F:
        raise ValidationError("JPEG 2000 Lossless requires unquantized wavelet coefficients", "path")

    _check_tiles(encoded, position, end, tile_count, length_segments)


def read_jpeg2000_frame(stream, items, options):
    from pydicom.encaps import encapsulate_buffer
    from pydicom.pixels.decoders import JPEG2000LosslessDecoder

    encoded = read_encoded_frame(stream, items, "JPEG 2000")
    _check_codestream(encoded, options)
    with BytesIO(encoded) as frame:
        with encapsulate_buffer([frame]) as pixel_data:
            pixels, _ = JPEG2000LosslessDecoder.as_array(
                pixel_data, index=0, number_of_frames=1, pixel_vr="OB",
                decoding_plugin="gdcm", **options,
            )
    return pixels


def decode_jpeg2000_frame(stream, frame_number, frame_count, options, maximum_bytes):
    check_jpeg2000_options(options)
    items = indexed_frame_ranges(stream, frame_count, "JPEG 2000")[frame_number - 1]
    if sum(size for _, size in items) > maximum_bytes:
        raise ValidationError("DICOM JPEG 2000 frame exceeds Maximum encoded MiB", "maximum_encoded_mib")
    return read_jpeg2000_frame(stream, items, options)
