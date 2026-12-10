"""Recreate the attributed JPEG 2000 Lossless MRI fixture with python-gdcm 3.2.6."""

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import gdcm
from make_jpegls_fixture import encode_fragments
from pydicom import dcmread, dcmwrite
from pydicom.encaps import encapsulate
from pydicom.uid import JPEG2000Lossless


def main():
    folder = Path(__file__).resolve().parent
    original = folder / "p40_two_frame_excerpt.dcm"
    dataset = dcmread(original)
    parts = encode_fragments(original, gdcm.TransferSyntax.JPEG2000Lossless)
    if len(parts) != int(dataset.NumberOfFrames):
        raise RuntimeError("Expected one JPEG 2000 codestream per original frame")
    namespace = "https://github.com/votecoffee/OpenCVDataflowGUI/proteas-p40-jpeg2000"
    dataset.SOPInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/instance').int}"
    dataset.SeriesInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/series').int}"
    dataset.file_meta.TransferSyntaxUID = JPEG2000Lossless
    dataset.PixelData = encapsulate(parts)
    dataset["PixelData"].VR = "OB"
    dcmwrite(folder / "jpeg_2000" / "p40_two_frame_jpeg2000.dcm", dataset, enforce_file_format=True)


if __name__ == "__main__":
    main()