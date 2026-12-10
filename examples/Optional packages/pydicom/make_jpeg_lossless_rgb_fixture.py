"""Recode the synthetic native 8- or 16-bit RGB volume as DICOM JPEG Lossless."""

import argparse
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from make_jpeg_lossless_fixture import encode_samples
from make_jpegls_fixture import encode_fragments
from pydicom import dcmread, dcmwrite
from pydicom.encaps import encapsulate
from pydicom.uid import JPEGLossless, JPEGLosslessSV1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb16", action="store_true", help="Encode 16-bit RGB with predictor 4")
    rgb16 = parser.parse_args().rgb16
    directory = Path(__file__).resolve().parent
    source_name = "native_planar_rgb16_volume.dcm" if rgb16 else "native_planar_rgb_volume.dcm"
    source = directory / "native_rgb" / source_name
    dataset = dcmread(source)
    if rgb16:
        frames = [encode_samples(plane, 16, 4, restart_rows=5) for plane in dataset.pixel_array]
        syntax = JPEGLossless
        filename = "rgb16_two_frame_jpeg_lossless.dcm"
        namespace = "https://github.com/votecoffee/OpenCVDataflowGUI/native-rgb16-jpeg-lossless"
    else:
        import gdcm

        frames = encode_fragments(source, gdcm.TransferSyntax.JPEGLosslessProcess14_1)
        syntax = JPEGLosslessSV1
        filename = "rgb_two_frame_jpeg_lossless_sv1.dcm"
        namespace = "https://github.com/votecoffee/OpenCVDataflowGUI/native-rgb-jpeg-lossless-sv1"
    if len(frames) != int(dataset.NumberOfFrames):
        raise RuntimeError("Expected one encoded frame per source frame")
    dataset.SOPInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/instance').int}"
    dataset.SeriesInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/series').int}"
    dataset.file_meta.TransferSyntaxUID = syntax
    dataset.PlanarConfiguration = 0
    dataset.PixelData = encapsulate(frames, fragments_per_frame=2)
    dataset["PixelData"].VR = "OB"
    dcmwrite(
        directory / "jpeg_lossless_sv1" / filename,
        dataset, enforce_file_format=True,
    )


if __name__ == "__main__":
    main()
