"""Rebuild an out-of-order two-plane DICOM fixture from the synthetic color chart."""

from io import BytesIO
from pathlib import Path

from PIL import Image
from pydicom import dcmread, dcmwrite
from pydicom.dataset import Dataset
from pydicom.encaps import encapsulate, generate_frames
from pydicom.uid import MultiFrameTrueColorSecondaryCaptureImageStorage


def main():
    path = Path(__file__).parent
    dataset = dcmread(path / "color_swatches.dcm")
    first, = generate_frames(dataset.PixelData)
    with Image.open(BytesIO(first)) as chart, BytesIO() as stream:
        chart.transpose(Image.Transpose.ROTATE_180).save(
            stream, "JPEG", quality=95, subsampling="4:2:2"
        )
        second = stream.getvalue()

    dataset.SOPInstanceUID = "2.25.158836404055106785268808178537446262005"
    dataset.SeriesInstanceUID = "2.25.158836404055106785268808178537446262006"
    dataset.SOPClassUID = MultiFrameTrueColorSecondaryCaptureImageStorage
    dataset.NumberOfFrames = 2

    shared = Dataset()
    measures, orientation = Dataset(), Dataset()
    measures.PixelSpacing = dataset.PixelSpacing
    measures.SpacingBetweenSlices = 2.5
    orientation.ImageOrientationPatient = dataset.ImageOrientationPatient
    shared.PixelMeasuresSequence = [measures]
    shared.PlaneOrientationSequence = [orientation]
    dataset.SharedFunctionalGroupsSequence = [shared]
    dataset.PerFrameFunctionalGroupsSequence = []
    for z in (14.5, 12):
        group, position = Dataset(), Dataset()
        position.ImagePositionPatient = [40, -25, z]
        group.PlanePositionSequence = [position]
        dataset.PerFrameFunctionalGroupsSequence.append(group)
    del dataset.ImagePositionPatient
    del dataset.ImageOrientationPatient
    del dataset.PixelSpacing

    dataset.LossyImageCompressionRatio = (
        f"{2 * dataset.Rows * dataset.Columns * 3 / (len(first) + len(second)):.6g}"
    )
    dataset.PixelData = encapsulate([first, second], fragments_per_frame=2)
    dcmwrite(path / "color_swatches_volume.dcm", dataset, enforce_file_format=True)


if __name__ == "__main__":
    main()
