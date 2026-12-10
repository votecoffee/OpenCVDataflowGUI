"""Read DICOM encapsulated pixel tables without reading fragment payloads."""

import struct

from .parameter_validation import ValidationError

ITEM = (0xFFFE, 0xE000)
DELIMITER = (0xFFFE, 0xE0DD)


def read_exact(stream, size, codec):
    data = stream.read(size)
    if len(data) != size:
        raise ValidationError(f"DICOM {codec} encapsulation is truncated", "path")
    return data


def read_item_header(stream, codec):
    group, element, size = struct.unpack("<HHI", read_exact(stream, 8, codec))
    return (group, element), size


def read_pixel_tables(stream, frame_count, codec):
    """Read optional extended tables followed by the required Basic Offset Table item."""
    header = read_exact(stream, 12, codec)
    lengths = None
    if header[:4] == b"\xe0\x7f\x01\x00":
        table_bytes = frame_count * 8
        for element in (1, 2):
            tag = struct.pack("<HH", 0x7FE0, element)
            expected = tag + b"OV\0\0" + struct.pack("<I", table_bytes)
            if header != expected:
                raise ValidationError(f"Invalid DICOM {codec} Extended Offset Table or lengths", "path")
            values = read_exact(stream, table_bytes, codec)
            if element == 1:
                offsets = values
            else:
                lengths = values
            header = read_exact(stream, 12, codec)

    if header[:4] == b"\xe0\x7f\x03\x00":
        if header[4:] != b"UV\0\0\x08\0\0\0":
            raise ValidationError("Invalid DICOM encapsulated Pixel Data total length element", "path")
        read_exact(stream, 8, codec)
        header = read_exact(stream, 12, codec)
    if header != b"\xe0\x7f\x10\x00OB\0\0\xff\xff\xff\xff":
        raise ValidationError(f"DICOM {codec} requires undefined-length OB Pixel Data", "path")

    tag, size = read_item_header(stream, codec)
    if tag != ITEM or size not in (0, frame_count * 4) or (lengths is not None and size):
        raise ValidationError(f"Invalid DICOM {codec} Basic Offset Table", "path")
    if lengths is not None:
        return offsets, lengths, struct.Struct("<Q")
    return read_exact(stream, size, codec), None, struct.Struct("<I")
