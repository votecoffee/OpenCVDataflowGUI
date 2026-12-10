"""Recreate the attributed native-to-JPEG-LS fixture with python-gdcm 3.2.6."""

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import gdcm
from pydicom import dcmread, dcmwrite
from pydicom.encaps import encapsulate
from pydicom.uid import JPEGLSLossless


def encode_fragments(path, transfer_syntax=gdcm.TransferSyntax.JPEGLSLossless):
    reader = gdcm.ImageReader()
    reader.SetFileName(str(path.resolve()))
    if not reader.Read():
        raise RuntimeError("Could not open the native DICOM fixture for encoding")
    converter = gdcm.ImageChangeTransferSyntax()
    converter.SetInput(reader.GetImage())
    converter.SetTransferSyntax(gdcm.TransferSyntax(transfer_syntax))
    if not converter.Change():
        raise RuntimeError("GDCM could not encode the requested transfer syntax")
    element = converter.GetOutput().GetDataElement()
    fragments = element.GetSequenceOfFragments()
    result = []
    for index in range(fragments.GetNumberOfFragments()):
        value = fragments.GetFragment(index).GetByteValue().GetBuffer()
        result.append(value.encode("utf-8", "surrogateescape") if isinstance(value, str) else value)
    return result


def main():
    folder = Path(__file__).resolve().parent
    original = folder / "p40_two_frame_excerpt.dcm"
    dataset = dcmread(original)
    parts = encode_fragments(original)
    if len(parts) != int(dataset.NumberOfFrames):
        raise RuntimeError("Expected one encoded fragment per original frame")
    namespace = "https://github.com/votecoffee/OpenCVDataflowGUI/proteas-p40-jpegls"
    dataset.SOPInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/instance').int}"
    dataset.SeriesInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/series').int}"
    dataset.file_meta.TransferSyntaxUID = JPEGLSLossless
    dataset.PixelData = encapsulate(parts)
    dataset["PixelData"].VR = "OB"
    dcmwrite(folder / "jpeg_ls" / "p40_two_frame_jpegls.dcm", dataset, enforce_file_format=True)


if __name__ == "__main__":
    main()
