"""Install the pinned FCN model beside the saved inference contracts."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from opencv_dataflow.geometry_fileio import exclusive_output

FOLDER = Path(__file__).resolve().parent
MODEL_PATH = FOLDER / "assets/model/model.onnx"
MODEL_SHA256 = "eb5017d1b80372eb0b58552655274698817ba2e774437e2c2d3c0a613d2e99bd"
MODEL_BYTES = 141_193_555
MODEL_URL = (
    "https://media.githubusercontent.com/media/onnx/models/"
    "491ce05590abb7551d7fae43c067c060eeb575a6/validated/vision/"
    "object_detection_segmentation/fcn/model/fcn-resnet50-12.onnx"
)


def checked_model(path):
    if path.stat().st_size != MODEL_BYTES:
        raise ValueError(f"Unexpected FCN model size at {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError(f"Unexpected FCN model checksum at {path}")
    return path


def install(source):
    if MODEL_PATH.exists():
        return checked_model(MODEL_PATH)
    download = source.open("rb") if source else urlopen(MODEL_URL, timeout=90)
    with download, exclusive_output(
        MODEL_PATH, ".fcn-download-", MODEL_BYTES, "FCN model exceeds its pinned size",
    ) as output:
        digest = hashlib.sha256()
        while chunk := download.read(min(1024 * 1024, MODEL_BYTES - output.tell() + 1)):
            if output.tell() + len(chunk) > MODEL_BYTES:
                raise ValueError("FCN model exceeds its pinned size")
            digest.update(chunk)
            output.write(chunk)
        if output.tell() != MODEL_BYTES or digest.hexdigest() != MODEL_SHA256:
            raise ValueError("FCN model differs from the pinned release")
    return MODEL_PATH


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-file", type=Path, help="Use an already downloaded pinned model")
    print(install(parser.parse_args().from_file))
