"""Read DICOM encapsulated pixel tables without reading fragment payloads."""

import os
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


def indexed_frame_ranges(stream, frame_count, codec):
    maximum_items = 65_536
    if frame_count > maximum_items:
        raise ValidationError(f"DICOM {codec} supports at most 65,536 frames per instance", "path")
    table, lengths, word = read_pixel_tables(stream, frame_count, codec)
    offsets = [offset for offset, in word.iter_unpack(table)]
    if offsets and (offsets[0] != 0 or any(a >= b for a, b in zip(offsets, offsets[1:]))):
        raise ValidationError(f"Invalid DICOM {codec} frame offsets", "path")

    start = stream.tell()
    file_size = os.fstat(stream.fileno()).st_size
    frames = [[] for _ in range(frame_count)]
    frame_index = 0
    for item_index in range(maximum_items + 1):
        offset = stream.tell() - start
        tag, size = read_item_header(stream, codec)
        if (tag, size) == (DELIMITER, 0):
            break
        if item_index == maximum_items:
            raise ValidationError(f"DICOM {codec} exceeds 65,536 fragments", "path")
        position = stream.tell()
        if tag != ITEM or not 2 <= size < 0xFFFFFFFF or size % 2:
            raise ValidationError(f"Invalid DICOM {codec} fragment item", "path")
        if position + size > file_size:
            raise ValidationError(f"DICOM {codec} fragment is truncated", "path")
        if offsets:
            if frame_index + 1 < frame_count and offset >= offsets[frame_index + 1]:
                if offset != offsets[frame_index + 1]:
                    raise ValidationError(f"DICOM {codec} offset does not address a fragment", "path")
                frame_index += 1
            if lengths is not None:
                length, = word.unpack_from(lengths, frame_index * word.size)
                if offset != offsets[frame_index] or length + length % 2 != size:
                    raise ValidationError(f"DICOM {codec} extended table does not match its fragment", "path")
        elif frame_count > 1:
            frame_index = item_index
            if frame_index >= frame_count:
                raise ValidationError(f"DICOM {codec} split frames need a populated offset table", "path")
        frames[frame_index].append((position, size))
        stream.seek(position + size)

    if not all(frames):
        raise ValidationError(f"DICOM {codec} fragments do not match Number of Frames", "path")
    return frames


def read_encoded_frame(stream, items, codec):
    fragments = []
    for position, length in items:
        stream.seek(position)
        fragments.append(read_exact(stream, length, codec))
    return b"".join(fragments)
