"""Assemble one native or RLE multi-frame DICOM instance on a checked physical grid."""

import numpy as np

from .core import Port, Result
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE
from .pydicom_frame import (
    _checked_samples, _native_pixels, _patient_plane, _sample_dtype, _sample_options,
)
from .pydicom_headers import DicomFileSource, _frame_info
from .pydicom_rle import (
    check_rle_sample_width, decode_rle_frame, read_rle_item, rle_item_ranges,
)
from .simpleitk_image import MedicalImage, check_allocation, sitk_module

_MAX_FRAMES = 2048
_SPATIAL_DIMENSIONS = {
    (0x00209057, 0x00209111),  # In-Stack Position Number in Frame Content
    (0x00200032, 0x00209113),  # Image Position (Patient) in Plane Position (Patient)
}


def _validate_dimensions(dataset, attributes):
    for field in ("StackID", "TemporalPositionIndex", "TemporalPositionTimeOffset"):
        if len({entry.get(field) for entry in attributes}) > 1:
            raise ValidationError(f"DICOM volume contains inconsistent {field} values", "path")
    dimensions = dataset.get("DimensionIndexSequence")
    values = [entry.get("DimensionIndexValues") for entry in attributes]
    if dimensions is None and all(value is None for value in values):
        return
    if not dimensions or any(value is None or len(value) != len(dimensions) for value in values):
        raise ValidationError("DICOM dimension indices do not match the declared dimensions", "path")
    indices_by_dimension = zip(*values, strict=True)
    for dimension, indices in zip(dimensions, indices_by_dimension, strict=True):
        pointer = dimension.get("DimensionIndexPointer")
        group = dimension.get("FunctionalGroupPointer")
        if pointer is None:
            raise ValidationError("DICOM dimension needs a Dimension Index Pointer", "path")
        if len(set(indices)) > 1 and (pointer, group) not in _SPATIAL_DIMENSIONS:
            raise ValidationError("DICOM volume contains varying nonspatial dimension indices", "path")


def _stack_grid(instance, attributes, size_xy, tolerance):
    positions, spacings, directions = (
        np.asarray(items) for items in zip(*(_patient_plane(instance, a) for a in attributes))
    )
    direction = directions[0]
    if not np.allclose(directions, direction, rtol=0, atol=1e-5):
        raise ValidationError("DICOM volume contains mixed plane orientations", "path")
    with np.errstate(over="ignore", invalid="ignore"):
        edges = directions[:, :, :2] * (spacings[:, None, :] * np.asarray(size_xy))
        edge_error = np.hypot.reduce(edges - edges[0], axis=1)
        projected = (positions - positions[0]) @ direction[:, 2]
        if not np.isfinite(edge_error).all() or np.any(edge_error > tolerance):
            raise ValidationError("DICOM volume contains inconsistent in-plane sampling", "path")
        if not np.isfinite(projected).all():
            raise ValidationError("DICOM frame positions exceed the representable patient grid", "path")
        order = np.argsort(projected, kind="stable")
        distances = projected[order]
        gaps = np.diff(distances)
        if np.any(gaps <= 1e-6):
            raise ValidationError("DICOM volume contains duplicate slice positions", "path")
        spacing_z = (distances[-1] - distances[0]) / len(gaps)
        ideal = np.arange(len(order))[:, None] * spacing_z * direction[:, 2]
        origin = positions[order[0]]
        residual = np.hypot.reduce(positions[order] - origin - ideal, axis=1)
    if (
        not np.isfinite(residual).all() or np.any(residual > tolerance)
        or not np.allclose(gaps, spacing_z, rtol=0, atol=tolerance)
    ):
        raise ValidationError("DICOM volume has irregular slice spacing or drifting origins", "path")
    return order, origin.tolist(), [*spacings[0].tolist(), float(spacing_z)], direction.ravel().tolist()


class ReadDicomVolume(DicomFileSource):
    type_id, title = "input.pydicom_volume", "Assemble a DICOM multi-frame volume"
    description = "Read a regular patient-space stack from one native or RLE monochrome DICOM instance."
    outputs = (
        Port("image", "sitk"), *DicomFileSource.outputs, Port("info", "data"), Port("planes", "data"),
    )
    flow_primary = ("image",)
    defaults = {
        **DicomFileSource.defaults, "maximum_volume_mib": 64, "position_tolerance_mm": 0.01,
        "maximum_encoded_frame_mib": 32, "maximum_encoded_volume_mib": 128,
    }
    parameter_ranges = {
        **DicomFileSource.parameter_ranges,
        "maximum_volume_mib": NumericRange(1, 128, whole=True),
        "position_tolerance_mm": NumericRange(1e-6, 1.0),
        "maximum_encoded_frame_mib": NumericRange(1, 64, whole=True),
        "maximum_encoded_volume_mib": NumericRange(1, 256, whole=True),
    }
    parameter_help = {
        **DicomFileSource.parameter_help,
        "maximum_volume_mib": "Maximum decoded byte count of the whole stack.",
        "position_tolerance_mm": "Maximum in-plane and slice-position error on the regular patient grid.",
        "maximum_encoded_frame_mib": "Maximum compressed byte count per RLE frame.",
        "maximum_encoded_volume_mib": "Maximum combined compressed byte count of the RLE fragments.",
    }
    output_help = {
        **DicomFileSource.output_help,
        "image": "SimpleITK volume on the checked LPS grid with its original integer samples.",
        "info": "Physical grid and source identity, including the source of Z spacing.",
        "planes": "For each output Z index, the one-based source frame and its declared metadata.",
    }

    def _rle_stack(self, stream, options, order):
        count = len(order)
        items = list(rle_item_ranges(stream, count))
        maximum_frame = int(self.parameters["maximum_encoded_frame_mib"]) * 1024**2
        maximum_volume = int(self.parameters["maximum_encoded_volume_mib"]) * 1024**2
        if any(size > maximum_frame for _, size in items):
            raise ValidationError(
                "DICOM RLE fragment exceeds Maximum encoded frame MiB", "maximum_encoded_frame_mib"
            )
        if sum(size for _, size in items) > maximum_volume:
            raise ValidationError(
                "DICOM RLE fragments exceed Maximum encoded volume MiB", "maximum_encoded_volume_mib"
            )
        if self._cancelled():
            return None
        shape = (options["rows"], options["columns"])
        pixels = np.empty((count, *shape), dtype=_sample_dtype(options))
        # Order maps output Z to source frame. Invert it for file-order decoding.
        destination_indices = np.argsort(order)
        for item, destination in zip(items, destination_indices, strict=True):
            if self._cancelled():
                return None
            fragment = read_rle_item(stream, item, options)
            pixels[destination] = _checked_samples(decode_rle_frame(fragment, options), shape, options)
            del fragment
        return pixels

    def _read_source(self, stream, dataset, syntax, header):
        from pydicom.uid import (
            ExplicitVRBigEndian, ExplicitVRLittleEndian, ImplicitVRLittleEndian, RLELossless,
        )

        if syntax not in (
            ImplicitVRLittleEndian, ExplicitVRLittleEndian, ExplicitVRBigEndian, RLELossless,
        ):
            raise ValidationError(
                "DICOM volume assembly supports native or RLE Lossless transfer syntax", "path"
            )
        is_rle = syntax == RLELossless
        count = header["frame_count"]
        if not 2 <= count <= _MAX_FRAMES:
            raise ValidationError("DICOM volume requires 2 to 2,048 frames in one instance", "path")
        options = _sample_options(header["stored_samples"])
        rows, cols = options["rows"], options["columns"]
        bits = options["bits_allocated"]
        if is_rle:
            check_rle_sample_width(bits)
        itemsize = bits // 8
        check_allocation([cols, rows, count], 1, itemsize)
        if rows * cols * count * itemsize > int(self.parameters["maximum_volume_mib"]) * 1024**2:
            raise ValidationError("DICOM volume exceeds Maximum volume MiB", "maximum_volume_mib")
        instance = header["instance"]
        frames = [_frame_info(dataset, number) for number in range(1, count + 1)]
        attributes = [frame["attributes"] for frame in frames]
        _validate_dimensions(dataset, attributes)
        order, origin, spacing, direction = _stack_grid(
            instance, attributes, [cols, rows], float(self.parameters["position_tolerance_mm"])
        )
        sitk = sitk_module()
        if is_rle:
            pixels = self._rle_stack(stream, options, order)
        else:
            pixels = _checked_samples(
                _native_pixels(stream, syntax, options, count), (count, rows, cols), options,
            )
            if not np.array_equal(order, np.arange(count)):
                pixels = pixels[order]
        if pixels is None or self._cancelled():
            return Result(
                {port.name: NO_VALUE for port in self.outputs},
                message="DICOM volume assembly cancelled",
            )
        native = sitk.GetImageFromArray(pixels)
        native.SetOrigin(origin)
        native.SetSpacing(spacing)
        native.SetDirection(direction)
        info = {
            "model": "dicom_multiframe_volume_v1",
            "sample_domain": "stored",
            "coordinate_system": "LPS",
            "frame_of_reference_uid": instance.get("FrameOfReferenceUID"),
            "sop_instance_uid": instance["SOPInstanceUID"],
            "series_uid": instance.get("SeriesInstanceUID"),
            "frame_count": count,
            "stack_id": attributes[0].get("StackID"),
            "temporal_position_index": attributes[0].get("TemporalPositionIndex"),
            "z_spacing_source": "ImagePositionPatient",
        }
        payload = {"medical_dicom_volume": info}
        image = MedicalImage(native, payload)
        info["grid"] = image.describe()
        planes = [{"z_index": index, **frames[source]} for index, source in enumerate(order)]
        return Result(
            {"image": image, "header": header, "info": info, "planes": planes},
            payloads={"image": payload},
            message=f"{header['filename']} · assembled {count} DICOM frames",
        )
