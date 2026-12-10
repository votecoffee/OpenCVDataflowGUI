"""Generate a synthetic native YBR_FULL_422 volume with row-aligned chroma pairs."""

from pathlib import Path

import numpy as np
from pydicom import dcmread, dcmwrite
from pydicom.uid import ExplicitVRLittleEndian


def main():
    directory = Path(__file__).parent
    dataset = dcmread(
        directory.parent / "native_rgb/native_planar_rgb_volume.dcm", stop_before_pixels=True,
    )
    dataset.SOPInstanceUID = "2.25.158836404055106785268808178537446262015"
    dataset.SeriesInstanceUID = "2.25.158836404055106785268808178537446262016"
    dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset.PhotometricInterpretation = "YBR_FULL_422"
    dataset.PlanarConfiguration = 0
    dataset.Columns = 76

    row, pair = np.indices((dataset.Rows, dataset.Columns // 2))
    band = (pair // 5 + row // 9) % 4
    cb = np.array([87, 83, 207, 128])[band]
    cr = np.array([220, 55, 112, 128])[band]
    y1 = 70 + (3 * row + 7 * pair) % 116
    packed = np.stack((y1, y1 + 15, cb, cr), axis=-1).astype(np.uint8)
    dataset.PixelData = np.stack((packed, packed[::-1, ::-1])).tobytes()
    dataset["PixelData"].VR = "OB"
    dcmwrite(directory / "native_ybr422_volume.dcm", dataset, enforce_file_format=True)


if __name__ == "__main__":
    main()
