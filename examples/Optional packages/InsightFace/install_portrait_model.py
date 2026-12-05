"""Install only the pinned SCRFD detector from a user-supplied buffalo_sc.zip."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

ARCHIVE_SHA256 = "57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72"
MODEL_SHA256 = "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    archive_path = parser.parse_args().archive
    if digest(archive_path) != ARCHIVE_SHA256:
        parser.error("The buffalo_sc.zip SHA-256 differs from the pinned release")
    with ZipFile(archive_path) as archive:
        model = archive.read("det_500m.onnx")
    if hashlib.sha256(model).hexdigest() != MODEL_SHA256:
        parser.error("The detector SHA-256 differs from the project pin")
    repo = Path(__file__).resolve().parents[3]
    destination = repo / ".local/models/insightface/buffalo_sc/det_500m.onnx"
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with destination.open("xb") as stream:
            stream.write(model)
    except FileExistsError:
        if digest(destination) != MODEL_SHA256:
            parser.error(f"An existing file at {destination} differs from the project pin")
    print(destination)


if __name__ == "__main__":
    main()
