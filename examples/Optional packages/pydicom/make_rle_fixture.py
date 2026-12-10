"""Recreate the attributed lossless RLE fixture with pydicom 3.0.2."""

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


if __name__ == "__main__":
    main()