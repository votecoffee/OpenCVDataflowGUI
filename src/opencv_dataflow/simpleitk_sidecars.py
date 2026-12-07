"""Verified, lossless medical metadata for a single-file image."""

import gzip
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from .calibration_revisions import check_sha256, digest
from .parameter_validation import ValidationError
from .simpleitk_image import (
    MAX_BYTES,
    check_allocation,
    pixel_types,
    set_information,
    validate_metadata,
)

_MODEL = "simpleitk_file_metadata_v1"
_METADATA_FIELDS = {
    "model",
    "dimension",
    "size_xyz",
    "origin_xyz",
    "spacing_xyz",
    "direction_xyz",
    "pixel_type",
    "components",
    "tags",
}
_MAX_SIDECAR_BYTES = 2 * 1024 * 1024
_MAX_HEADER_BYTES = 2 * 1024 * 1024
_BLOCK_BYTES = 1024 * 1024
_IMAGE_IO = {
    ".nii": "NiftiImageIO",
    ".nii.gz": "NiftiImageIO",
    ".mha": "MetaImageIO",
    ".nrrd": "NrrdImageIO",
}


def medical_file_suffix(path):
    suffix = ".nii.gz" if path.name.lower().endswith(".nii.gz") else path.suffix.lower()
    if suffix not in _IMAGE_IO:
        raise ValidationError("Use a single-file .nii, .nii.gz, .mha or .nrrd image", "path")
    return suffix


def medical_file_reader(sitk, path, *, image_io=None):
    reader = sitk.ImageFileReader()
    if image_io is not None:
        reader.SetImageIO(image_io)
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    dtype = pixel_types().get(reader.GetPixelID())
    if dtype is None:
        raise ValidationError("Only real scalar/vector medical images are supported")
    check_allocation(list(reader.GetSize()), reader.GetNumberOfComponents(), dtype.itemsize)
    return reader


def _sidecar_path(path):
    return path.with_name(path.name + ".sitk.json")


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate sidecar field: {key}")
        result[key] = value
    return result


def _load_sidecar(path):
    try:
        with path.open("rb") as stream:
            payload = stream.read(_MAX_SIDECAR_BYTES + 1)
    except FileNotFoundError as exc:
        raise ValidationError(f"Required medical sidecar is missing: {path.name}", "path") from exc
    if len(payload) > _MAX_SIDECAR_BYTES:
        raise ValidationError("Medical sidecar exceeds 2 MiB", "path")
    try:
        document = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_fields)
        if not isinstance(document, dict) or (
            document.keys() != {"model", "image", "metadata", "revision"}
            or document["model"] != _MODEL
        ):
            raise ValueError("Expected a versioned medical file metadata sidecar")
        image = document["image"]
        if not isinstance(image, dict) or image.keys() != {"sha256", "bytes"}:
            raise ValueError("Expected an exact image fingerprint")
        if type(image["bytes"]) is not int or not 0 < image["bytes"] <= MAX_BYTES:
            raise ValueError("Invalid sidecar image byte count")
        check_sha256(image["sha256"])
        check_sha256(document["revision"], "revision")
        if (
            digest({key: value for key, value in document.items() if key != "revision"})
            != (document["revision"])
        ):
            raise ValueError("Medical sidecar revision does not match its contents")
        metadata = validate_metadata(document["metadata"])
        if (
            metadata.keys() != _METADATA_FIELDS
            or type(metadata["components"]) is not int
            or not isinstance(metadata["pixel_type"], str)
            or any(
                not isinstance(metadata[key], list)
                or any(type(value) not in (int, float) for value in metadata[key])
                for key in ("origin_xyz", "spacing_xyz", "direction_xyz")
            )
        ):
            raise ValueError("Medical sidecar needs a complete sample and tag description")
        return document
    except (ValueError, UnicodeError, TypeError, OverflowError, RecursionError) as exc:
        raise ValidationError(f"Invalid medical sidecar: {exc}", "path") from exc


def _fingerprint(path, *, snapshot=None, limit=MAX_BYTES):
    digestor, size = hashlib.sha256(), 0
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(_BLOCK_BYTES), b""):
            size += len(chunk)
            if size > limit:
                raise ValidationError("Medical image exceeds the verified file byte count", "path")
            digestor.update(chunk)
            if snapshot is not None:
                snapshot.write(chunk)
    return {"sha256": digestor.hexdigest(), "bytes": size}


def has_inline_medical_pixels(path, suffix):
    if suffix in (".nii", ".nii.gz"):
        opener = gzip.open if suffix == ".nii.gz" else Path.open
        with opener(path, "rb") as stream:
            header = stream.read(348)
        return header[344:348] == b"n+1\x00" or header[4:12] == b"n+2\x00\r\n\x1a\n"
    with path.open("rb") as stream:
        header = stream.read(_MAX_HEADER_BYTES)
    if suffix == ".mha":
        for line in header.split(b"\n"):
            key, _, value = line.partition(b"=")
            if key.strip().lower() == b"elementdatafile":
                return value.strip() == b"LOCAL"
        return False
    # NRRD ends the header at the first blank line. The data-file field (in
    # either spelling) selects detached data even if inline bytes follow it.
    for line in header.split(b"\n")[:-1]:
        if line in (b"", b"\r"):
            return header.startswith(b"NRRD")
        key, separator, value = line.partition(b":")
        if (
            separator
            and not value.startswith(b"=")
            and b"".join(key.lower().split()) == b"datafile"
        ):
            return False
    return False


def _paired_reader(sitk, path, suffix, metadata):
    if not has_inline_medical_pixels(path, suffix):
        raise ValidationError("Medical sidecars require self-contained image pixels", "path")
    reader = medical_file_reader(sitk, path, image_io=_IMAGE_IO[suffix])
    if list(reader.GetSize()) != metadata["size_xyz"] or (
        reader.GetNumberOfComponents() != metadata["components"]
        or sitk.GetPixelIDValueAsString(reader.GetPixelID()) != metadata["pixel_type"]
    ):
        raise ValidationError("Medical sidecar sample layout differs from the image file", "path")
    return reader


def _receipt(path, document):
    return {
        "path": str(path),
        "revision": document["revision"],
        "image_sha256": document["image"]["sha256"],
    }


def read_medical_pair(sitk, path):
    suffix = medical_file_suffix(path)
    sidecar = _sidecar_path(path)
    document = _load_sidecar(sidecar)
    # Decode only a private snapshot whose exact bytes match the sidecar.
    with TemporaryDirectory(prefix="simpleitk-verified-") as work:
        snapshot = Path(work) / f"image{suffix}"
        with snapshot.open("wb") as stream:
            try:
                image = _fingerprint(path, snapshot=stream, limit=document["image"]["bytes"])
            except FileNotFoundError as exc:
                raise ValidationError(
                    "Medical sidecar has no published image file", "path"
                ) from exc
        if image != document["image"]:
            raise ValidationError("Medical sidecar SHA-256 or image byte count differs", "path")
        native = _paired_reader(sitk, snapshot, suffix, document["metadata"]).Execute()
    for key in native.GetMetaDataKeys():
        native.EraseMetaData(key)
    set_information(native, document["metadata"])
    return native, _receipt(sidecar, document)


def publish_medical_pair(sitk, staged, path, metadata):
    suffix = medical_file_suffix(path)
    _paired_reader(sitk, staged, suffix, metadata)
    document = {"model": _MODEL, "image": _fingerprint(staged), "metadata": metadata}
    document["revision"] = digest(document)
    contents = (json.dumps(document, allow_nan=False, sort_keys=True, indent=2) + "\n").encode(
        "utf-8"
    )
    if len(contents) > _MAX_SIDECAR_BYTES:
        raise ValidationError("Medical sidecar exceeds 2 MiB", "path")
    with staged.open("r+b") as stream:
        os.fsync(stream.fileno())
    sidecar = _sidecar_path(path)
    staging = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".sitk-sidecar-", delete=False) as stream:
            staging = Path(stream.name)
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(staging, sidecar)
        except FileExistsError as exc:
            # An interrupted writer leaves the receipt ahead of the image name.
            # Resume only if the existing receipt matches this exact write.
            if _load_sidecar(sidecar) != document:
                raise FileExistsError(
                    f"Medical sidecar already exists with different contents: {sidecar}"
                ) from exc
        os.link(staged, path)
    finally:
        if staging is not None:
            staging.unlink(missing_ok=True)
    return _receipt(sidecar, document)
