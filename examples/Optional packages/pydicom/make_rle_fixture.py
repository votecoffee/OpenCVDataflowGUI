"""Recreate the attributed lossless RLE examples with pydicom 3.0.2."""

from copy import deepcopy
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from pydicom import dcmread, dcmwrite
from pydicom.uid import RLELossless


def fixture_uid(role):
    namespace = "https://github.com/votecoffee/OpenCVDataflowGUI/proteas-p40-rle"
    return f"2.25.{uuid5(NAMESPACE_URL, f'{namespace}/{role}').int}"


def main():
    folder = Path(__file__).resolve().parent
    dataset = dcmread(folder / "p40_two_frame_excerpt.dcm")
    dataset.SOPInstanceUID = fixture_uid("instance")
    dataset.SeriesInstanceUID = fixture_uid("series")
    dataset.compress(RLELossless, encoding_plugin="pydicom", generate_instance_uid=False)
    dcmwrite(folder / "p40_two_frame_rle.dcm", dataset, enforce_file_format=True)


    original = folder.parents[1] / "SimpleITK Tools" / "dicom_series" / "data"
    mixed = folder / "mixed_classic_series" / "data"
    mixed.mkdir(parents=True, exist_ok=True)
    for number in (4, 5, 6):
        name = f"baseline-{number:02}.dcm"
        dataset = dcmread(original / name)
        dataset.SeriesInstanceUID = fixture_uid("mixed-series")
        dataset.SOPInstanceUID = fixture_uid(f"mixed-instance-{number}")
        if number != 4:
            dataset.compress(RLELossless, encoding_plugin="pydicom", generate_instance_uid=False)
        dcmwrite(mixed / name, dataset, enforce_file_format=True)


    original_frames = dcmread(folder / "p40_two_frame_excerpt.dcm")
    parts = folder / "enhanced_concatenation" / "data"
    parts.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(("part_b.dcm", "part_a.dcm")):
        dataset = deepcopy(original_frames)
        dataset.SeriesInstanceUID = fixture_uid("concatenation-series")
        dataset.SOPInstanceUID = fixture_uid(f"concatenation-instance-{index + 1}")
        dataset.ConcatenationUID = fixture_uid("concatenation")
        dataset.SOPInstanceUIDOfConcatenationSource = original_frames.SOPInstanceUID
        dataset.InstanceNumber = 1
        dataset.InConcatenationNumber = index + 1
        dataset.InConcatenationTotalNumber = 2
        dataset.ConcatenationFrameOffsetNumber = index
        dataset.NumberOfFrames = 1
        dataset.PerFrameFunctionalGroupsSequence = [dataset.PerFrameFunctionalGroupsSequence[index]]
        samples = original_frames.pixel_array[index]
        dataset.PixelData = samples.astype("<i2", copy=False).tobytes()
        if index == 1:
            dataset.compress(RLELossless, encoding_plugin="pydicom", generate_instance_uid=False)
        dcmwrite(parts / name, dataset, enforce_file_format=True)


if __name__ == "__main__":
    main()
