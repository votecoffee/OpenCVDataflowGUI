"""Recode the PROTEAS MRI fixture with JPEG Lossless predictor 4."""

import struct
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from pydicom import dcmread, dcmwrite
from pydicom.encaps import encapsulate
from pydicom.uid import JPEGLossless


def encode_monochrome(samples, precision, predictor):
    """Generate a fixture codestream using one fixed Huffman table and no restart intervals."""
    if not 1 <= predictor <= 7 or not 8 <= precision <= 16:
        raise ValueError("Use a lossless predictor from 1 to 7 and precision from 8 to 16")
    values = samples.astype(np.int32) & ((1 << precision) - 1)
    rows, cols = values.shape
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
    entropy = int(payload, 2).to_bytes(len(payload) // 8).replace(b"\xff", b"\xff\0")
    sof = b"\xff\xc3" + struct.pack(">HBHHBBBB", 11, precision, rows, cols, 1, 1, 0x11, 0)
    table = b"\x00" + bytes(4) + bytes((17,)) + bytes(11) + bytes(range(17))
    dht = b"\xff\xc4" + struct.pack(">H", len(table) + 2) + table
    scan = b"\xff\xda\x00\x08\x01\x01\x00" + bytes((predictor, 0, 0))
    return b"\xff\xd8" + sof + dht + scan + entropy + b"\xff\xd9"


def main():
    directory = Path(__file__).resolve().parent
    dataset = dcmread(directory / "p40_two_frame_excerpt.dcm")
    frames = [encode_monochrome(plane, dataset.BitsStored, 4) for plane in dataset.pixel_array]
    namespace = "https://github.com/votecoffee/OpenCVDataflowGUI/proteas-p40-jpeg-lossless-4"
    dataset.SOPInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/instance').int}"
    dataset.SeriesInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/series').int}"
    dataset.file_meta.TransferSyntaxUID = JPEGLossless
    dataset.PixelData = encapsulate(frames, fragments_per_frame=2)
    dataset["PixelData"].VR = "OB"
    dcmwrite(
        directory / "jpeg_lossless_sv1/p40_two_frame_jpeg_lossless_predictor4.dcm",
        dataset, enforce_file_format=True,
    )


if __name__ == "__main__":
    main()
