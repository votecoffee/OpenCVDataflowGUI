"""Recreate the attributed native-to-JPEG-LS MRI fixtures."""

import argparse
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from pydicom import dcmread, dcmwrite
from pydicom.encaps import encapsulate
from pydicom.uid import JPEGLSLossless, JPEGLSNearLossless


def encode_fragments(path, transfer_syntax=None):
    import gdcm

    if transfer_syntax is None:
        transfer_syntax = gdcm.TransferSyntax.JPEGLSLossless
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--near-lossless", action="store_true", help="Encode with pyjpegls 1.5.1 and NEAR=3.")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    original = folder / "p40_two_frame_excerpt.dcm"
    dataset = dcmread(original)
    if args.near_lossless:
        from pydicom.pixels.encoders import JPEGLSNearLosslessEncoder

        parts = list(JPEGLSNearLosslessEncoder.iter_encode(dataset, encoding_plugin="pyjpegls", jls_error=3))
    else:
        parts = encode_fragments(original)
    if len(parts) != int(dataset.NumberOfFrames):
        raise RuntimeError("Expected one encoded fragment per original frame")
    namespace = "https://github.com/votecoffee/OpenCVDataflowGUI/proteas-p40-jpegls"
    filename = "p40_two_frame_jpegls.dcm"
    if args.near_lossless:
        namespace += "-near"
        filename = "p40_two_frame_jpegls_near.dcm"
        image_type = dataset.get("ImageType", ["ORIGINAL", "PRIMARY", "VOLUME", "NONE"])
        dataset.ImageType = ["DERIVED", *image_type[1:]]
        dataset.LossyImageCompression = "01"
        dataset.LossyImageCompressionMethod = "ISO_14495_1"
        dataset.LossyImageCompressionRatio = f"{len(dataset.PixelData) / sum(map(len, parts)):.6g}"
        dataset.DerivationDescription = "JPEG-LS Near-Lossless transcode of the PROTEAS P40 excerpt with NEAR=3"
    dataset.SOPInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/instance').int}"
    dataset.SeriesInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/series').int}"
    dataset.file_meta.TransferSyntaxUID = JPEGLSNearLossless if args.near_lossless else JPEGLSLossless
    dataset.PixelData = encapsulate(parts)
    dataset["PixelData"].VR = "OB"
    dcmwrite(folder / "jpeg_ls" / filename, dataset, enforce_file_format=True)


if __name__ == "__main__":
    main()
