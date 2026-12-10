"""Bound the selected DICOM RLE fragment and each PackBits segment before pydicom."""

import os
import struct

from .parameter_validation import ValidationError

_ITEM = (0xFFFE, 0xE000)
_DELIMITER = (0xFFFE, 0xE0DD)
_MAX_RLE_FRAMES = 65_536


def _read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValidationError("DICOM RLE encapsulation is truncated", "path")
    return data


def _item_header(stream):
    group, element, size = struct.unpack("<HHI", _read_exact(stream, 8))
    return (group, element), size


def _offset_tables(stream, frame_count):
    """Read optional extended tables followed by the required Basic Offset Table item."""
    header = _read_exact(stream, 12)
    lengths = None
    if header[:4] == b"\xe0\x7f\x01\x00":
        table_bytes = frame_count * 8
        for element in (1, 2):
            tag = struct.pack("<HH", 0x7FE0, element)
            expected = tag + b"OV\0\0" + struct.pack("<I", table_bytes)
            if header != expected:
                raise ValidationError("Invalid DICOM RLE Extended Offset Table or lengths", "path")
            values = _read_exact(stream, table_bytes)
            if element == 1:
                offsets = values
            else:
                lengths = values
            header = _read_exact(stream, 12)

    if header[:4] == b"\xe0\x7f\x03\x00":
        if header[4:] != b"UV\0\0\x08\0\0\0":
            raise ValidationError("Invalid DICOM encapsulated Pixel Data total length element", "path")
        _read_exact(stream, 8)
        header = _read_exact(stream, 12)
    if header != b"\xe0\x7f\x10\x00OB\0\0\xff\xff\xff\xff":
        raise ValidationError("DICOM RLE requires undefined-length OB Pixel Data", "path")

    tag, size = _item_header(stream)
    if tag != _ITEM or size not in (0, frame_count * 4) or (lengths is not None and size):
        raise ValidationError("Invalid DICOM RLE Basic Offset Table", "path")
    if lengths is not None:
        return offsets, lengths, struct.Struct("<Q")
    return _read_exact(stream, size), None, struct.Struct("<I")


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


def read_rle_fragment(stream, frame_number, frame_count, rows, cols, itemsize, maximum_bytes):
    """Use one item per frame, scanning item headers while skipping other frame payloads."""
    if frame_count > _MAX_RLE_FRAMES:
        raise ValidationError("DICOM RLE supports at most 65,536 frames per instance", "path")
    offsets, lengths, table_word = _offset_tables(stream, frame_count)
    first_item = stream.tell()
    file_size = os.fstat(stream.fileno()).st_size
    selected = None
    for index in range(frame_count):
        offset = stream.tell() - first_item
        tag, size = _item_header(stream)
        if tag != _ITEM or not 66 <= size < 0xFFFFFFFF or size % 2:
            raise ValidationError("DICOM RLE needs one valid fragment per declared frame", "path")
        value_position = stream.tell()
        if value_position + size > file_size:
            raise ValidationError("DICOM RLE fragment is truncated", "path")
        table_position = index * table_word.size
        if offsets and table_word.unpack_from(offsets, table_position)[0] != offset:
            raise ValidationError("DICOM RLE frame offset does not match its fragment", "path")
        if lengths is not None and table_word.unpack_from(lengths, table_position)[0] != size:
            raise ValidationError("DICOM RLE frame length does not match its fragment", "path")
        if index + 1 == frame_number:
            if size > maximum_bytes:
                raise ValidationError(
                    "DICOM RLE fragment exceeds Maximum encoded MiB", "maximum_encoded_mib"
                )
            selected = value_position, size
        stream.seek(value_position + size)
    if _item_header(stream) != (_DELIMITER, 0):
        raise ValidationError("DICOM RLE fragment count does not match Number of Frames", "path")

    position, size = selected
    stream.seek(position)
    fragment = _read_exact(stream, size)
    _check_segments(fragment, rows, cols, itemsize)
    return fragment