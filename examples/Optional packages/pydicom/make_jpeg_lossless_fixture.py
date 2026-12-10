"""Recode the PROTEAS MRI fixture with JPEG Lossless predictor 4."""

import argparse
import struct
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from pydicom import dcmread, dcmwrite
from pydicom.encaps import encapsulate
from pydicom.uid import JPEGLossless


def _encode_interval(values, precision, predictor):
    diff = values.copy()
    diff[0, 0] -= 1 << (precision - 1)
    diff[0, 1:] -= values[0, :-1]
    diff[1:, 0] -= values[:-1, 0]
    left, above, diagonal = values[1:, :-1], values[:-1, 1:], values[:-1, :-1]
    predictions = (
        left, above, diagonal, left + above - diagonal,
        left + ((above - diagonal) >> 1), above + ((left - diagonal) >> 1),
        (left + above) >> 1,
    )
    diff[1:, 1:] -= predictions[predictor - 1]

    # T.81 Annex H encodes the predictor difference as a signed 16-bit value.
    bits = []
    for value in diff.flat:
        delta = (int(value) + 32768) % 65536 - 32768
        category = abs(delta).bit_length()
        bits.append(f"{category:05b}")
        if 0 < category < 16:
            magnitude = delta if delta > 0 else delta + (1 << category) - 1
            bits.append(f"{magnitude:0{category}b}")
    payload = "".join(bits)
    payload += "1" * (-len(payload) % 8)
    return int(payload, 2).to_bytes(len(payload) // 8).replace(b"\xff", b"\xff\0")


def encode_samples(samples, precision, predictor, *, restart_rows=0):
    """Generate a monochrome or RGB fixture with optional row restarts."""
    if not 1 <= predictor <= 7 or not 8 <= precision <= 16:
        raise ValueError("Use a lossless predictor from 1 to 7 and precision from 8 to 16")
    values = samples.astype(np.int32) & ((1 << precision) - 1)
    if values.ndim == 2:
        components = b"\x01"
    elif values.ndim == 3 and values.shape[2] == 3:
        components = b"RGB"
    else:
        raise ValueError("Use a monochrome plane or an interleaved RGB plane")
    rows, cols = values.shape[:2]
    interval = restart_rows * cols
    if not 0 <= interval <= 65535:
        raise ValueError("Restart interval must fit the 16-bit DRI value")
    step = restart_rows or rows
    entropy = bytearray()
    for index, row in enumerate(range(0, rows, step)):
        if index:
            entropy.extend((0xFF, 0xD0 + (index - 1) % 8))
        entropy.extend(_encode_interval(values[row:row + step], precision, predictor))

    count = len(components)
    sof = b"\xff\xc3" + struct.pack(">HBHHB", 8 + 3 * count, precision, rows, cols, count)
    sof += b"".join(bytes((component, 0x11, 0)) for component in components)
    table = b"\x00" + bytes(4) + bytes((17,)) + bytes(11) + bytes(range(17))
    dht = b"\xff\xc4" + struct.pack(">H", len(table) + 2) + table
    scan = b"\xff\xda" + struct.pack(">HB", 6 + 2 * count, count)
    scan += b"".join(bytes((component, 0)) for component in components)
    scan += bytes((predictor, 0, 0))
    dri = b"\xff\xdd\x00\x04" + struct.pack(">H", interval) if interval else b""
    return b"\xff\xd8" + sof + dht + dri + scan + bytes(entropy) + b"\xff\xd9"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart-rows", type=int, default=0)
    restart_rows = parser.parse_args().restart_rows
    directory = Path(__file__).resolve().parent
    dataset = dcmread(directory / "p40_two_frame_excerpt.dcm")
    frames = [
        encode_samples(plane, dataset.BitsStored, 4, restart_rows=restart_rows)
        for plane in dataset.pixel_array
    ]
    namespace = "https://github.com/votecoffee/OpenCVDataflowGUI/proteas-p40-jpeg-lossless-4"
    filename = "p40_two_frame_jpeg_lossless_predictor4.dcm"
    if restart_rows:
        namespace += f"/restart-rows-{restart_rows}"
        filename = "p40_two_frame_jpeg_lossless_restarts.dcm"
    dataset.SOPInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/instance').int}"
    dataset.SeriesInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/series').int}"
    dataset.file_meta.TransferSyntaxUID = JPEGLossless
    dataset.PixelData = encapsulate(frames, fragments_per_frame=2)
    dataset["PixelData"].VR = "OB"
    dcmwrite(
        directory / "jpeg_lossless_sv1" / filename,
        dataset, enforce_file_format=True,
    )


if __name__ == "__main__":
    main()
