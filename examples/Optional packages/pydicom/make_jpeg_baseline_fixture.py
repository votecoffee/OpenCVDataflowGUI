"""Create an attributed 8-bit JPEG Baseline transcode of the PROTEAS MRI excerpt."""

from io import BytesIO
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from PIL import Image
from pydicom import dcmread, dcmwrite
from pydicom.dataset import Dataset
from pydicom.encaps import encapsulate
from pydicom.pixels import pixel_array
from pydicom.uid import JPEGBaseline8Bit


def main():
    folder = Path(__file__).resolve().parent
    original = folder / "p40_two_frame_excerpt.dcm"
    dataset = dcmread(original)
    native = pixel_array(original, raw=True)
    samples = ((native.astype(np.int32) + 2) // 4).clip(0, 255).astype(np.uint8)
    frames = []
    for image in samples:
        with BytesIO() as output:
            Image.fromarray(image).save(output, format="JPEG", quality=95, optimize=True)
            frames.append(output.getvalue())

    namespace = "https://github.com/votecoffee/OpenCVDataflowGUI/proteas-p40-jpeg-baseline"
    dataset.SOPInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/instance').int}"
    dataset.SeriesInstanceUID = f"2.25.{uuid5(NAMESPACE_URL, namespace + '/series').int}"
    dataset.file_meta.TransferSyntaxUID = JPEGBaseline8Bit
    dataset.BitsAllocated = dataset.BitsStored = 8
    dataset.HighBit, dataset.PixelRepresentation = 7, 0
    dataset.ImageType = ["DERIVED", "PRIMARY", "VOLUME", "NONE"]
    dataset.LossyImageCompression = "01"
    dataset.LossyImageCompressionMethod = "ISO_10918_1"
    dataset.LossyImageCompressionRatio = f"{samples.nbytes / sum(map(len, frames)):.6g}"
    dataset.DerivationDescription = "Rounded division by four to 8-bit stored values, followed by JPEG Baseline encoding"
    rescale = Dataset()
    rescale.RescaleSlope, rescale.RescaleIntercept, rescale.RescaleType = "4", "0", "US"
    dataset.SharedFunctionalGroupsSequence[0].PixelValueTransformationSequence = [rescale]
    dataset.PixelData = encapsulate(frames, fragments_per_frame=2)
    dataset["PixelData"].VR = "OB"
    destination = folder / "jpeg_baseline"
    destination.mkdir(exist_ok=True)
    dcmwrite(destination / "p40_two_frame_jpeg_baseline.dcm", dataset, enforce_file_format=True)


if __name__ == "__main__":
    main()
