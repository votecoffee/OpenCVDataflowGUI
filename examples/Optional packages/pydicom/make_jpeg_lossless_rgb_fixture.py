"""Transcode the synthetic native RGB volume to DICOM JPEG Lossless SV1."""

from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from make_jpegls_fixture import encode_fragments
from pydicom import dcmread, dcmwrite
from pydicom.encaps import encapsulate
from pydicom.uid import JPEGLosslessSV1


def main():
    import gdcm

    directory = Path(__file__).resolve().parent
    source = directory / "native_rgb/native_planar_rgb_volume.dcm"
    dataset = dcmread(source)
    frames = encode_fragments(source, gdcm.TransferSyntax.JPEGLosslessProcess14_1)
    if len(frames) != int(dataset.NumberOfFrames):
        raise RuntimeError("Expected one encoded frame per source frame")
    namespace = "https://github.com/votecoffee/OpenCVDataflowGUI/native-rgb-jpeg-lossless-sv1"
    dataset.SOPInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/instance').int}"
    dataset.SeriesInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/series').int}"
    dataset.file_meta.TransferSyntaxUID = JPEGLosslessSV1
    dataset.PlanarConfiguration = 0
    dataset.PixelData = encapsulate(frames, fragments_per_frame=2)
    dataset["PixelData"].VR = "OB"
    dcmwrite(
        directory / "jpeg_lossless_sv1/rgb_two_frame_jpeg_lossless_sv1.dcm",
        dataset, enforce_file_format=True,
    )


if __name__ == "__main__":
    main()
