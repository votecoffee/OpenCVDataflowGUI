"""Index DICOM RLE items and check each PackBits segment before decoding."""

import os
import struct
from io import BytesIO

from .parameter_validation import ValidationError
from .pydicom_encapsulation import DELIMITER, ITEM, read_exact, read_item_header, read_pixel_tables

_MAX_RLE_FRAMES = 65_536


def _check_packbits(data, start, end, rows, cols):
    expected = rows * cols
    produced = 0
    pos = start
    while produced < expected and pos < end:
        control = data[pos]
        pos += 1
        if control == 128:
            continue
        if control < 128:
            count = consumed = control + 1
        else:
            count, consumed = 257 - control, 1
        if pos + consumed > end:
            raise ValidationError("DICOM RLE segment has a truncated run", "path")
        if count > cols - produced % cols:
            raise ValidationError("DICOM RLE run exceeds its declared row width", "path")
        produced += count
        pos += consumed
    if produced != expected:
        raise ValidationError("DICOM RLE segment does not fill the declared frame", "path")
    if pos != end and (pos != end - 1 or data[pos] != 0):
        raise ValidationError("DICOM RLE segment has trailing runs or invalid padding", "path")


def _check_segments(fragment, rows, cols, itemsize):
    count, *offsets = struct.unpack_from("<16I", fragment)
    starts = offsets[:itemsize]
    ends = [*starts[1:], len(fragment)]
    if (
        count != itemsize or offsets[0] != 64 or any(offsets[itemsize:])
        or any(start % 2 or not start < end for start, end in zip(starts, ends, strict=True))
    ):
        raise ValidationError("DICOM RLE segment offsets do not match the sample layout", "path")
    for start, end in zip(starts, ends, strict=True):
        _check_packbits(fragment, start, end, rows, cols)


def rle_item_ranges(stream, frame_count):
    """Yield one fragment range per frame and verify the table and sequence terminator."""
    if frame_count > _MAX_RLE_FRAMES:
        raise ValidationError("DICOM RLE supports at most 65,536 frames per instance", "path")
    offsets, lengths, table_word = read_pixel_tables(stream, frame_count, "RLE")
    first_item = stream.tell()
    file_size = os.fstat(stream.fileno()).st_size
    for index in range(frame_count):
        offset = stream.tell() - first_item
        tag, size = read_item_header(stream, "RLE")
        if tag != ITEM or not 66 <= size < 0xFFFFFFFF or size % 2:
            raise ValidationError("DICOM RLE needs one valid fragment per declared frame", "path")
        value_position = stream.tell()
        if value_position + size > file_size:
            raise ValidationError("DICOM RLE fragment is truncated", "path")
        table_position = index * table_word.size
        if offsets and table_word.unpack_from(offsets, table_position)[0] != offset:
            raise ValidationError("DICOM RLE frame offset does not match its fragment", "path")
        if lengths is not None and table_word.unpack_from(lengths, table_position)[0] != size:
            raise ValidationError("DICOM RLE frame length does not match its fragment", "path")
        stream.seek(value_position + size)
        yield value_position, size
    if read_item_header(stream, "RLE") != (DELIMITER, 0):
        raise ValidationError("DICOM RLE fragment count does not match Number of Frames", "path")


def check_rle_volume_budget(items, parameters):
    maximum_frame = int(parameters["maximum_encoded_frame_mib"]) * 1024**2
    maximum_volume = int(parameters["maximum_encoded_volume_mib"]) * 1024**2
    total = 0
    for _, size in items:
        if size > maximum_frame:
            raise ValidationError(
                "DICOM RLE fragment exceeds Maximum encoded frame MiB", "maximum_encoded_frame_mib"
            )
        total += size
    if total > maximum_volume:
        raise ValidationError(
            "DICOM RLE fragments exceed Maximum encoded volume MiB", "maximum_encoded_volume_mib"
        )


def read_rle_item(stream, item, options):
    position, size = item
    stream.seek(position)
    fragment = read_exact(stream, size, "RLE")
    _check_segments(fragment, options["rows"], options["columns"], options["bits_allocated"] // 8)
    return fragment


def check_rle_sample_width(bits):
    if bits not in (8, 16):
        raise ValidationError("DICOM RLE requires 8- or 16-bit monochrome integer samples", "path")


def read_rle_frame(stream, frame_number, frame_count, options, maximum_bytes):
    """Check item headers while skipping other frame payloads."""
    for number, item in enumerate(rle_item_ranges(stream, frame_count), start=1):
        if number == frame_number:
            if item[1] > maximum_bytes:
                raise ValidationError(
                    "DICOM RLE fragment exceeds Maximum encoded MiB", "maximum_encoded_mib"
                )
            selected = item
    return read_rle_item(stream, selected, options)


def decode_rle_frame(fragment, options):
    from pydicom.encaps import encapsulate_buffer
    from pydicom.pixels.decoders import RLELosslessDecoder

    # Decode the immutable, checked fragment independently of the source file.
    with BytesIO(fragment) as buffer:
        with encapsulate_buffer([buffer]) as pixel_data:
            pixels, _ = RLELosslessDecoder.as_array(
                pixel_data, index=0, number_of_frames=1, pixel_vr="OB",
                decoding_plugin="pydicom", **options,
            )
    return pixels
