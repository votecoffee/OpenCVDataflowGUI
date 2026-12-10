"""Generate uncompressed planar RGB test volumes on a synthetic patient grid."""

from pathlib import Path

import numpy as np
from pydicom import dcmread, dcmwrite
from pydicom.uid import ExplicitVRLittleEndian


def main():
    directory = Path(__file__).parent
    # Reuse only the geometry and synthetic metadata of the color chart.
    dataset = dcmread(
        directory.parent / "jpeg_baseline/color_swatches_volume.dcm", stop_before_pixels=True
    )
    dataset.SOPInstanceUID = "2.25.158836404055106785268808178537446262007"
    dataset.SeriesInstanceUID = "2.25.158836404055106785268808178537446262008"
    dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset.PhotometricInterpretation = "RGB"
    dataset.PlanarConfiguration = 1
    dataset.LossyImageCompression = "00"
    del dataset.LossyImageCompressionRatio
    del dataset.LossyImageCompressionMethod

    # File order is high Z then low Z. Distinct planes make sorting visible.
    row, col = np.indices((dataset.Rows, dataset.Columns))
    red = col * 255 // (dataset.Columns - 1)
    green = row * 255 // (dataset.Rows - 1)
    tile = (row // 8 + col // 8) % 2
    high = np.stack((red, green, 220 - 160 * tile))
    low = np.stack((255 - red, green, 20 + 160 * tile))
    dataset.PixelData = np.stack((high, low)).astype(np.uint8).tobytes()
    dataset["PixelData"].VR = "OB"
    dcmwrite(directory / "native_planar_rgb_volume.dcm", dataset, enforce_file_format=True)

    # The standard True Color Secondary Capture SOP is limited to 8 bits.
    # Use a private fixture SOP Class UID for the 16-bit stored sample exercise.
    dataset.SOPClassUID = "2.25.28567573975570876710956684328288718511"
    dataset.SOPInstanceUID = "2.25.158836404055106785268808178537446262013"
    dataset.SeriesInstanceUID = "2.25.158836404055106785268808178537446262014"
    dataset.BitsAllocated, dataset.BitsStored, dataset.HighBit = 16, 16, 15
    fine_detail = (row * 13 + col * 29) % 257 - 128
    words = np.clip(np.stack((high, low)) * 257 + fine_detail, 0, 65535)
    dataset.PixelData = words.astype("<u2").tobytes()
    dataset["PixelData"].VR = "OW"
    dcmwrite(directory / "native_planar_rgb16_volume.dcm", dataset, enforce_file_format=True)


if __name__ == "__main__":
    main()
