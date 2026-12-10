"""Qualify bounded monochrome JPEG 2000 and HTJ2K codestreams."""

import struct
from io import BytesIO
from typing import NamedTuple

from .parameter_validation import ValidationError
from .pydicom_encapsulation import indexed_frame_ranges, read_encoded_frame


_MAX_TILES = 4096
_MAX_PARTS_PER_TILE = 32
_MAX_QUALITY_LAYERS = 32
_MAX_CUSTOM_PRECINCT_PACKETS = 1_048_576


class _Coding(NamedTuple):
    levels: int
    layers: int
    precincts: bytes
    progression: int
    reversible: bool


def is_jpeg2000_syntax(syntax):
    from pydicom.uid import HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL, JPEG2000, JPEG2000Lossless

    return syntax in (JPEG2000, JPEG2000Lossless, HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL)


def _decoder(syntax):
    from pydicom.pixels.decoders import (
        HTJ2KDecoder, HTJ2KLosslessDecoder, HTJ2KLosslessRPCLDecoder, JPEG2000Decoder, JPEG2000LosslessDecoder,
    )
    from pydicom.uid import HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL, JPEG2000

    if syntax == HTJ2KLosslessRPCL:
        return HTJ2KLosslessRPCLDecoder, "pylibjpeg", "HTJ2K RPCL", "dicom-htj2k"
    if syntax == HTJ2KLossless:
        return HTJ2KLosslessDecoder, "pylibjpeg", "HTJ2K", "dicom-htj2k"
    if syntax == HTJ2K:
        return HTJ2KDecoder, "pylibjpeg", "HTJ2K", "dicom-htj2k"
    if syntax == JPEG2000:
        return JPEG2000Decoder, "gdcm", "JPEG 2000", "dicom-compression"
    return JPEG2000LosslessDecoder, "gdcm", "JPEG 2000", "dicom-compression"


def index_jpeg2000_frames(stream, frame_count, options, syntax):
    from pydicom.uid import HTJ2K, HTJ2KLosslessRPCL

    decoder, plugin, name, extra = _decoder(syntax)
    bits, stored = options["bits_allocated"], options["bits_stored"]
    if not (bits == stored == 8 or bits == 16 and 9 <= stored <= 16):
        raise ValidationError(f"{name} needs 8-bit or 9–16-bit monochrome precision", "path")
    if plugin not in decoder.available_plugins:
        raise RuntimeError(f'Install the {name} codec in the app environment: pip install ".[{extra}]"')
    frames = indexed_frame_ranges(stream, frame_count, name)
    if syntax in (HTJ2K, HTJ2KLosslessRPCL) and any(len(items) != 1 for items in frames):
        raise ValidationError(f"DICOM {name} requires one DICOM fragment per frame", "path")
    return frames


def _marker_segment(encoded, position, limit):
    if position + 4 > limit or encoded[position] != 0xFF:
        raise ValidationError("JPEG 2000 marker segment is truncated", "path")
    marker = encoded[position + 1]
    length, = struct.unpack_from(">H", encoded, position + 2)
    end = position + 2 + length
    if length < 2 or end > limit:
        raise ValidationError("JPEG 2000 marker length exceeds the codestream", "path")
    return marker, memoryview(encoded)[position + 4:end], end


def _check_size(segment, options, high_throughput):
    if len(segment) != 39:
        raise ValidationError("JPEG 2000 needs one baseline monochrome component", "path")
    profile, width, height, x, y, tile_width, tile_height, tile_x, tile_y, count, sample, dx, dy = (
        struct.unpack(">H8IHBBB", segment)
    )
    permitted_profiles = (0x4000,) if high_throughput else (0, 1, 2)
    if profile not in permitted_profiles or count != 1 or dx != 1 or dy != 1:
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
    if high_throughput and tile_count != 1:
        raise ValidationError("DICOM HTJ2K requires a single tile per frame", "path")
    precision, signed = (sample & 0x7F) + 1, sample >> 7
    if (precision, signed) != (options["bits_stored"], options["pixel_representation"]):
        raise ValidationError("JPEG 2000 codestream precision or signedness differs from DICOM", "path")
    return (width, height), (tile_width, tile_height), tile_count


def _axis_precincts(start, end, scale, step):
    start = (start + scale - 1) // scale
    end = (end + scale - 1) // scale
    return (end + step - 1) // step - start // step if start < end else 0


def _tile_precinct_packets(coding, tile, image_size, tile_size):
    packets = 0
    width, height = image_size
    tile_width, tile_height = tile_size
    tile_row, tile_col = divmod(tile, (width + tile_width - 1) // tile_width)
    x, y = tile_col * tile_width, tile_row * tile_height
    right, bottom = min(x + tile_width, width), min(y + tile_height, height)
    for resolution, spec in enumerate(coding.precincts):
        scale = 1 << (coding.levels - resolution)
        x_count = _axis_precincts(x, right, scale, 1 << (spec & 0x0F))
        y_count = _axis_precincts(y, bottom, scale, 1 << (spec >> 4))
        packets += x_count * y_count
    return packets * coding.layers


def _check_coding(segment, tile_size, high_throughput, allow_irreversible):
    if len(segment) < 10:
        raise ValidationError("JPEG 2000 coding parameters are truncated", "path")
    flags, progression, layers, transform_components, levels, block_x, block_y, style, wavelet = (
        struct.unpack_from(">BBHBBBBBB", segment)
    )
    if transform_components != 0 or (wavelet != 1 and not (allow_irreversible and wavelet == 0)):
        raise ValidationError("JPEG 2000 needs reversible monochrome coding", "path")
    if not 1 <= layers <= _MAX_QUALITY_LAYERS:
        raise ValidationError(f"JPEG 2000 needs 1–{_MAX_QUALITY_LAYERS} quality layers", "path")
    if high_throughput and (style != 0x40 or layers != 1):
        raise ValidationError("DICOM HTJ2K requires single-layer HT code-blocks", "path")
    allowed_style = 0x40 if high_throughput else 0x3F
    if flags & ~0x07 or progression > 4 or style & ~allowed_style or block_x + block_y > 8:
        raise ValidationError("JPEG 2000 needs a baseline coding style", "path")
    if levels >= min(tile_size).bit_length():
        raise ValidationError("JPEG 2000 decomposition exceeds its tile dimensions", "path")
    precincts = segment[10:]
    if len(precincts) != (levels + 1 if flags & 1 else 0):
        raise ValidationError("JPEG 2000 precinct count does not match its coding parameters", "path")
    if any(not (spec & 0x0F and spec >> 4) for spec in precincts[1:]):
        raise ValidationError("Invalid JPEG 2000 precinct size above the coarsest resolution", "path")
    return _Coding(levels, layers, bytes(precincts), progression, wavelet == 1)


def _check_quantization(segment, coding):
    if coding.reversible:
        if segment is None or len(segment) != 2 + 3 * coding.levels or segment[0] & 0x1F:
            raise ValidationError("JPEG 2000 Lossless requires unquantized wavelet coefficients", "path")
    elif segment is None or len(segment) != 3 + 6 * coding.levels or segment[0] & 0x1F != 2:
        raise ValidationError("Irreversible JPEG 2000 requires an explicit quantization step for each sub-band", "path")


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


def _read_tile_header(encoded, position, end, part):
    coding = quantization = None
    while position < end and encoded[position:position + 2] != b"\xff\x93":
        marker, segment, position = _marker_segment(encoded, position, end)
        if marker == 0x52 and part == 0 and coding is None:
            coding = segment
        elif marker == 0x5C and part == 0 and quantization is None:
            quantization = segment
        elif marker not in (0x58, 0x64):  # Packet lengths and comments.
            raise ValidationError("Unsupported, duplicate, or misplaced JPEG 2000 tile-header marker", "path")
    if position + 2 >= end:
        raise ValidationError("JPEG 2000 tile part is missing packet data", "path")
    return position + 2, coding, quantization


def _check_rpcl(coding, image_size):
    if coding.progression != 2:
        raise ValidationError("DICOM HTJ2K RPCL requires resolution-position-component-layer progression", "path")
    scale = 1 << coding.levels
    if (min(image_size) + scale - 1) // scale > 64:
        raise ValidationError("DICOM HTJ2K RPCL needs a base-resolution width or height of at most 64", "path")


def _check_tiles(
    encoded, position, end, grid, length_segments, coding, quantization, high_throughput, rpcl, allow_irreversible,
):
    image_size, tile_size, tile_count = grid
    lengths, totals = _tile_lengths(length_segments, tile_count)
    received = [0] * tile_count
    declared = [0] * tile_count
    length_index = 0
    custom_packets = 0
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
        if high_throughput and not rpcl and total != 1:
            raise ValidationError("DICOM HTJ2K requires a single tile part", "path")
        if max(total, parts) > _MAX_PARTS_PER_TILE:
            raise ValidationError(f"JPEG 2000 exceeds {_MAX_PARTS_PER_TILE} parts per tile", "path")
        if part >= total or parts not in (0, total) or declared[tile] not in (0, total):
            raise ValidationError("Invalid or inconsistent JPEG 2000 tile-part count", "path")
        declared[tile] = total
        packet_start, tile_coding, tile_quantization = _read_tile_header(encoded, position, tile_end, part)
        if part == 0:
            effective = coding
            if tile_coding is not None:
                effective = _check_coding(tile_coding, tile_size, high_throughput, allow_irreversible)
            if rpcl and tile_coding is not None:
                _check_rpcl(effective, image_size)
            _check_quantization(quantization if tile_quantization is None else tile_quantization, effective)
            if effective.precincts:
                custom_packets += _tile_precinct_packets(effective, tile, image_size, tile_size)
                if custom_packets > _MAX_CUSTOM_PRECINCT_PACKETS:
                    raise ValidationError(
                        f"JPEG 2000 custom precincts exceed {_MAX_CUSTOM_PRECINCT_PACKETS:,} packets per frame",
                        "path",
                    )
        _check_packets(encoded, packet_start, tile_end)
        received[tile] += 1
        position = tile_end
    if length_index != len(lengths):
        raise ValidationError("JPEG 2000 tile-length table lists absent tile parts", "path")
    if 0 in received:
        raise ValidationError("JPEG 2000 codestream does not contain every declared tile", "path")
    if received != declared:
        raise ValidationError("JPEG 2000 codestream does not contain every declared tile part", "path")


def _check_ht_capabilities(encoded, position, end, general):
    marker, segment, position = _marker_segment(encoded, position, end)
    if marker != 0x50 or len(segment) != 6:
        raise ValidationError("DICOM HTJ2K requires a Part 15 capability marker after the size marker", "path")
    part_flags, capabilities = struct.unpack(">IH", segment)
    allowed = 0x3F if general else 0x1F
    if part_flags != 0x00020000 or capabilities & ~allowed:
        if general:
            raise ValidationError("DICOM HTJ2K requires HT-only, single-set capabilities", "path")
        raise ValidationError("DICOM HTJ2K requires reversible HT-only, single-set capabilities", "path")
    return position, bool(capabilities & 0x20)


def _check_codestream(encoded, options, *, syntax=None):
    from pydicom.uid import HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL, JPEG2000

    rpcl = syntax == HTJ2KLosslessRPCL
    high_throughput = syntax in (HTJ2K, HTJ2KLossless, HTJ2KLosslessRPCL)
    if not encoded.startswith(b"\xff\x4f"):
        raise ValidationError("DICOM JPEG 2000 needs a raw codestream", "path")
    end = len(encoded) - (3 if encoded.endswith(b"\xff\xd9\0") else 2)
    if end <= 2 or encoded[end:end + 2] != b"\xff\xd9":
        raise ValidationError("JPEG 2000 codestream is missing its end marker", "path")
    marker, segment, position = _marker_segment(encoded, 2, end)
    if marker != 0x51:
        raise ValidationError("JPEG 2000 codestream needs an image size marker", "path")
    grid = _check_size(segment, options, high_throughput)
    allow_irreversible = syntax == JPEG2000
    if high_throughput:
        position, allow_irreversible = _check_ht_capabilities(encoded, position, end, syntax == HTJ2K)
    _, tile_size, _ = grid

    coding = quantization = None
    length_segments = {}
    while position < end and encoded[position:position + 2] != b"\xff\x90":
        marker, segment, position = _marker_segment(encoded, position, end)
        if marker == 0x52 and coding is None:
            coding = _check_coding(segment, tile_size, high_throughput, allow_irreversible)
        elif marker == 0x5C and quantization is None:
            quantization = segment
        elif marker == 0x55:
            if len(segment) < 4 or segment[0] in length_segments:
                raise ValidationError("JPEG 2000 tile-length table segment is empty, truncated, or duplicated", "path")
            length_segments[segment[0]] = segment
        elif marker != 0x64:  # Comment metadata.
            raise ValidationError("Unsupported JPEG 2000 main-header marker", "path")
    if coding is None:
        raise ValidationError("JPEG 2000 codestream is missing its main coding parameters", "path")
    _check_quantization(quantization, coding)
    if rpcl:
        _check_rpcl(coding, grid[0])
        if not length_segments:
            raise ValidationError("DICOM HTJ2K RPCL requires a tile-length table", "path")

    _check_tiles(
        encoded, position, end, grid, length_segments, coding, quantization, high_throughput, rpcl, allow_irreversible,
    )


def read_jpeg2000_frame(stream, items, options, *, syntax=None):
    from pydicom.encaps import encapsulate_buffer

    decoder, plugin, name, _ = _decoder(syntax)
    encoded = read_encoded_frame(stream, items, name)
    _check_codestream(encoded, options, syntax=syntax)
    with BytesIO(encoded) as frame:
        with encapsulate_buffer([frame]) as pixel_data:
            pixels, _ = decoder.as_array(
                pixel_data, index=0, number_of_frames=1, pixel_vr="OB",
                decoding_plugin=plugin, **options,
            )
    return pixels


def decode_jpeg2000_frame(stream, frame_number, frame_count, options, maximum_bytes, *, syntax=None):
    items = index_jpeg2000_frames(stream, frame_count, options, syntax)[frame_number - 1]
    if sum(size for _, size in items) > maximum_bytes:
        _, _, name, _ = _decoder(syntax)
        raise ValidationError(f"DICOM {name} frame exceeds Maximum encoded MiB", "maximum_encoded_mib")
    return read_jpeg2000_frame(stream, items, options, syntax=syntax)
