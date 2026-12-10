"""Rebuild the synthetic DICOM JPEG Baseline RGB review fixture."""

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw
from pydicom import dcmwrite
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.encaps import encapsulate
from pydicom.uid import JPEGBaseline8Bit, SecondaryCaptureImageStorage


def main():
    # Fixed, distinct 2.25 UUID-derived UIDs for the synthetic project.
    identifiers = "2.25.158836404055106785268808178537446262"
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = JPEGBaseline8Bit
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = identifiers + "001"
    dataset = FileDataset("", {}, file_meta=meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = meta.MediaStorageSOPClassUID
    dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    dataset.StudyInstanceUID = identifiers + "002"
    dataset.SeriesInstanceUID = identifiers + "003"
    dataset.FrameOfReferenceUID = identifiers + "004"
    dataset.Modality = "OT"
    dataset.ConversionType = "SYN"
    dataset.PatientName = ""
    dataset.PatientID = ""

    dataset.Rows, dataset.Columns = 51, 75
    dataset.SamplesPerPixel = 3
    dataset.PlanarConfiguration = 0
    dataset.PhotometricInterpretation = "YBR_FULL_422"
    dataset.BitsAllocated = dataset.BitsStored = 8
    dataset.HighBit, dataset.PixelRepresentation = 7, 0
    dataset.ImagePositionPatient = [40, -25, 12]
    dataset.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    dataset.PixelSpacing = [0.75, 0.5]
    dataset.LossyImageCompression = "01"
    dataset.LossyImageCompressionMethod = "ISO_10918_1"

    image = Image.new("RGB", (dataset.Columns, dataset.Rows), (39, 39, 39))
    draw = ImageDraw.Draw(image)
    for index, fill in enumerate(((228, 31, 46), (28, 210, 73), (44, 106, 232),
                                  (245, 195, 38), (22, 193, 215), (219, 53, 155))):
        x = 3 + (index % 3) * 24
        y = 3 + (index // 3) * 24
        draw.rectangle((x, y, x + 20, y + 20), fill=fill)
    with BytesIO() as buffer:
        image.save(buffer, "JPEG", quality=95, subsampling="4:2:2")
        encoded = buffer.getvalue()
    dataset.LossyImageCompressionRatio = f"{dataset.Rows * dataset.Columns * 3 / len(encoded):.6g}"
    dataset.PixelData = encapsulate([encoded])
    dataset["PixelData"].VR = "OB"
    dcmwrite(Path(__file__).with_name("color_swatches.dcm"), dataset, enforce_file_format=True)


if __name__ == "__main__":
    main()
