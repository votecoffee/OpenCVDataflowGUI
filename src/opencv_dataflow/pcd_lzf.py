"""LZF byte streams used by PCD 0.7 binary_compressed bodies."""

_MAX_LITERAL = 32
_MAX_DISTANCE = 8192
_MAX_MATCH = 264
_TABLE_SIZE = 16384


def decompress_lzf(data, expected_size):
    """Decode exactly expected_size bytes. The PCD caller bounds both sizes first."""
    output = bytearray(expected_size)
    cursor = written = 0
    while cursor < len(data):
        control = data[cursor]
        cursor += 1
        if control < _MAX_LITERAL:
            length = control + 1
            if cursor + length > len(data) or written + length > expected_size:
                raise ValueError("Invalid PCD LZF literal length")
            output[written:written + length] = data[cursor:cursor + length]
            cursor += length
        else:
            length = (control >> 5) + 2
            if length == 9:
                if cursor == len(data):
                    raise ValueError("Truncated PCD LZF match length")
                length += data[cursor]
                cursor += 1
            if cursor == len(data):
                raise ValueError("Truncated PCD LZF match distance")
            distance = ((control & 31) << 8) + data[cursor] + 1
            cursor += 1
            if distance > written or written + length > expected_size:
                raise ValueError("Invalid PCD LZF back-reference")
            # An overlapping match repeats the already-decoded distance-byte prefix.
            prefix = output[written - distance:written - distance + min(length, distance)]
            output[written:written + length] = (prefix * ((length - 1) // distance + 1))[:length]
        written += length
    if written != expected_size:
        raise ValueError("PCD LZF stream did not produce the declared uncompressed length")
    return output


def _emit_literals(output, data, start, end):
    for offset in range(start, end, _MAX_LITERAL):
        stop = min(end, offset + _MAX_LITERAL)
        output.append(stop - offset - 1)
        output.extend(data[offset:stop])


def compress_lzf(data):
    """Write LZF with a fixed-size match table and no native dependency."""
    table = [-_MAX_DISTANCE] * _TABLE_SIZE
    output = bytearray()
    cursor = literals = 0
    size = len(data)
    while cursor + 2 < size:
        a, b, c = data[cursor], data[cursor + 1], data[cursor + 2]
        key = ((a * 251 + b) * 251 + c) & (_TABLE_SIZE - 1)
        previous = table[key]
        table[key] = cursor
        distance = cursor - previous
        if previous < 0 or distance > _MAX_DISTANCE or (
            a != data[previous] or b != data[previous + 1] or c != data[previous + 2]
        ):
            cursor += 1
            if cursor - literals == _MAX_LITERAL:
                _emit_literals(output, data, literals, cursor)
                literals = cursor
            continue

        limit = min(size - cursor, _MAX_MATCH)
        length = 3
        while length + 8 <= limit and data[cursor + length:cursor + length + 8] == (
            data[previous + length:previous + length + 8]
        ):
            length += 8
        while length < limit and data[cursor + length] == data[previous + length]:
            length += 1
        _emit_literals(output, data, literals, cursor)
        link = distance - 1
        output.append((min(length - 2, 7) << 5) | (link >> 8))
        if length >= 9:
            output.append(length - 9)
        output.append(link & 255)
        cursor += length
        literals = cursor

    _emit_literals(output, data, literals, size)
    return output
