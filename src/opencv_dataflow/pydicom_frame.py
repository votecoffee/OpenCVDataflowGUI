"""Decode a bounded DICOM frame onto its patient grid."""

import os
import struct

import numpy as np

from .core import Port
from .parameter_validation import NumericRange, ValidationError
from .pydicom_compressed import supported_stack_syntax
from .pydicom_headers import DicomFrameSource
from .pydicom_jpeg import decode_jpeg_frame, is_jpeg_syntax
from .pydicom_jpeg2000 import decode_jpeg2000_frame, is_jpeg2000_syntax
from .pydicom_jpegls import decode_jpegls_frame
from .pydicom_rle import check_rle_sample_width, decode_rle_frame, read_rle_frame
from .simpleitk_image import MedicalImage, check_allocation, sitk_module

_NATIVE_YBR = ("YBR_FULL", "YBR_FULL_422")


def _patient_plane(instance, attributes):
    orientation_type = instance.get("AnatomicalOrientationType", "BIPED")
    if orientation_type != "BIPED":
        raise ValidationError("DICOM decoding requires BIPED patient coordinates", "path")
    position = attributes.get("ImagePositionPatient")
    orientation = attributes.get("ImageOrientationPatient")
    pixel_spacing = attributes.get("PixelSpacing")
    if position is None or orientation is None or pixel_spacing is None:
        raise ValidationError("DICOM frame requires position, orientation and pixel spacing", "path")
    if min(pixel_spacing) <= 0:
        raise ValidationError("DICOM frame pixel spacing must be positive", "path")
    x, y = np.asarray(orientation).reshape(2, 3)
    axes = np.stack((x, y))
    if not np.allclose(axes @ axes.T, np.eye(2), rtol=0, atol=1e-5):
        raise ValidationError("DICOM frame orientation needs perpendicular unit directions", "path")
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return position, pixel_spacing[::-1], np.column_stack((x, y, z))


def _patient_grid(instance, attributes):
    position, spacing, direction = _patient_plane(instance, attributes)
    geometry_spacing = attributes.get("SpacingBetweenSlices")
    z_spacing = geometry_spacing if geometry_spacing is not None else 1.0
    if z_spacing <= 0:
        raise ValidationError("DICOM Spacing Between Slices must be positive", "path")
    return position, [*spacing, z_spacing], direction.ravel().tolist()


def _pixel_header(stream, syntax, expected_size, bits):
    endian = "<" if syntax.is_little_endian else ">"
    element = stream.read(8)
    if len(element) != 8 or struct.unpack_from(endian + "HH", element) != (0x7FE0, 0x0010):
        raise ValidationError("DICOM file needs native integer Pixel Data", "path")
    if syntax.is_implicit_VR:
        length, = struct.unpack_from(endian + "I", element, 4)
        vr = "OW"
    else:
        vr = {b"OB": "OB", b"OW": "OW"}.get(element[4:6])
        if vr is None or (vr == "OB" and bits > 8) or element[6:8] != b"\0\0":
            raise ValidationError("DICOM Pixel Data needs a valid OB or OW element header", "path")
        length_bytes = stream.read(4)
        if len(length_bytes) != 4:
            raise ValidationError("DICOM Pixel Data length is truncated", "path")
        length, = struct.unpack(endian + "I", length_bytes)
    if length == 0xFFFFFFFF or length != expected_size + expected_size % 2:
        raise ValidationError(
            "DICOM Pixel Data length does not match the declared frame layout", "path"
        )
    if stream.tell() + length > os.fstat(stream.fileno()).st_size:
        raise ValidationError("DICOM Pixel Data is truncated", "path")
    return vr


def _sample_options(samples, syntax):
    if samples.get("SamplesPerPixel") == 3 and (
        not syntax.is_encapsulated or is_jpeg_syntax(syntax)
    ):
        return _color_sample_options(samples, syntax)
    rows, cols = samples["Rows"], samples["Columns"]
    bits = samples.get("BitsAllocated", 0)
    stored = samples.get("BitsStored", 0)
    representation = samples.get("PixelRepresentation")
    photometric = samples.get("PhotometricInterpretation")
    if (
        bits not in (8, 16, 32)
        or not 1 <= stored <= bits
        or samples.get("HighBit") != stored - 1
        or representation not in (0, 1)
        or samples.get("SamplesPerPixel") != 1
        or photometric not in ("MONOCHROME1", "MONOCHROME2")
    ):
        raise ValidationError(
            "DICOM frame requires 8-, 16- or 32-bit monochrome integer samples", "path"
        )
    return {
        "raw": True, "rows": rows, "columns": cols, "samples_per_pixel": 1,
        "photometric_interpretation": photometric, "bits_allocated": bits,
        "bits_stored": stored, "pixel_representation": representation, "pixel_keyword": "PixelData",
    }


def _color_sample_options(samples, syntax):
    from pydicom.uid import JPEGBaseline8Bit

    photometric = samples.get("PhotometricInterpretation")
    planar = samples.get("PlanarConfiguration")
    bits = samples.get("BitsAllocated", 0)
    stored = samples.get("BitsStored", 0)
    high_bit = samples.get("HighBit")
    representation = samples.get("PixelRepresentation")
    byte_samples = (bits, stored, high_bit, representation) == (8, 8, 7, 0)
    word_samples = bits == 16 and 9 <= stored <= 16 and high_bit == stored - 1
    if syntax == JPEGBaseline8Bit:
        if photometric not in ("YBR_FULL_422", "RGB") or planar != 0 or not byte_samples:
            raise ValidationError(
                "Use unsigned 8-bit RGB or YBR_FULL_422 with Planar Configuration 0 for JPEG Baseline",
                "path",
            )
    elif syntax.is_encapsulated:
        if (
            photometric != "RGB" or planar != 0 or representation != 0
            or not (byte_samples or word_samples)
        ):
            raise ValidationError(
                "JPEG Lossless color needs unsigned RGB with Planar Configuration 0 and "
                "8 stored bits in bytes or 9–16 stored bits in words with matching High Bit",
                "path",
            )
    else:
        if photometric not in ("RGB", *_NATIVE_YBR) or planar not in (0, 1) or representation != 0:
            raise ValidationError(
                "Native DICOM color needs unsigned RGB, YBR_FULL, or YBR_FULL_422 "
                "with Planar Configuration 0 or 1",
                "path",
            )
        if photometric == "RGB" and not (byte_samples or word_samples):
            raise ValidationError(
                "Native RGB needs 8 or 9–16 stored bits in an 8- or 16-bit container, "
                "with High Bit equal to Bits Stored minus one",
                "path",
            )
        if photometric in _NATIVE_YBR and not byte_samples:
            raise ValidationError("Native DICOM YCbCr requires unsigned 8-bit samples", "path")
        if photometric == "YBR_FULL_422" and (planar != 0 or samples["Columns"] % 2):
            raise ValidationError(
                "Native YBR_FULL_422 requires even Columns and Planar Configuration 0", "path"
            )
    options = {
        "rows": samples["Rows"], "columns": samples["Columns"], "samples_per_pixel": 3,
        "photometric_interpretation": photometric,
        "bits_allocated": bits, "bits_stored": stored, "pixel_representation": representation,
    }
    if syntax != JPEGBaseline8Bit:
        options.update(raw=True, planar_configuration=planar, pixel_keyword="PixelData")
    return options


def _native_pixels(stream, syntax, options, frame_count, index=None):
    from pydicom.pixels import convert_color_space, get_decoder

    bits = options["bits_allocated"]
    photometric = options["photometric_interpretation"]
    stored_components = 2 if photometric == "YBR_FULL_422" else options["samples_per_pixel"]
    total = frame_count * options["rows"] * options["columns"] * stored_components * (bits // 8)
    vr = _pixel_header(stream, syntax, total, bits)
    pixels, properties = get_decoder(syntax).as_array(
        stream, index=index, number_of_frames=frame_count, pixel_vr=vr, **options,
    )
    if photometric in _NATIVE_YBR:
        # pydicom expands each native 4:2:2 pair even in raw mode. Convert
        # one plane at a time to bound the conversion workspace for volumes.
        return convert_color_space(
            pixels, properties["photometric_interpretation"], "RGB", per_frame=True,
        )
    return pixels


def _sample_dtype(options):
    kind = "i" if options["pixel_representation"] else "u"
    return np.dtype(f"{kind}{options['bits_allocated'] // 8}")


def _frame_shape(options):
    shape = (options["rows"], options["columns"])
    components = options["samples_per_pixel"]
    return (*shape, components) if components > 1 else shape


def _sample_domain(options, syntax):
    from pydicom.uid import JPEGBaseline8Bit

    if options["samples_per_pixel"] == 3:
        source = options["photometric_interpretation"]
        converted = syntax == JPEGBaseline8Bit or source != "RGB"
        color = {
            "sample_domain": "decoded_rgb" if converted else "stored",
            "decoded_photometric_interpretation": "RGB",
            "source_photometric_interpretation": source,
        }
        if "planar_configuration" in options:
            color.update(
                source_planar_configuration=options["planar_configuration"],
                source_bits_allocated=options["bits_allocated"],
                source_bits_stored=options["bits_stored"],
            )
        return color
    return {"sample_domain": "stored"}


def _checked_samples(pixels, shape, options):
    dtype = _sample_dtype(options)
    if pixels.shape != shape or pixels.dtype.newbyteorder("=") != dtype:
        raise ValidationError("Decoded DICOM pixels do not match the declared layout", "path")
    return pixels.astype(dtype, copy=False)


class ReadDicomFrame(DicomFrameSource):
    type_id, title = "input.pydicom_frame", "Decode DICOM frame"
    description = (
        "Decode one DICOM frame onto its patient grid as monochrome samples or RGB components."
    )
    outputs = (Port("image", "sitk"), *DicomFrameSource.outputs)
    defaults = {
        **DicomFrameSource.defaults, "maximum_frame_mib": 64, "maximum_encoded_mib": 32,
    }
    parameter_ranges = {
        **DicomFrameSource.parameter_ranges,
        "maximum_frame_mib": NumericRange(1, 128, whole=True),
        "maximum_encoded_mib": NumericRange(1, 64, whole=True),
    }
    parameter_help = {
        **DicomFrameSource.parameter_help,
        "maximum_frame_mib": "Maximum decoded byte count for the selected frame.",
        "maximum_encoded_mib": "Maximum compressed byte count for the selected frame.",
    }
    output_help = {
        **DicomFrameSource.output_help,
        "image": "One 3D SimpleITK plane on its LPS grid, with stored integers or RGB components.",
    }

    def _read_pixels(self, stream, syntax, outputs):
        from pydicom.uid import JPEGLSLossless, JPEGLSNearLossless, RLELossless

        if not supported_stack_syntax(syntax):
            raise ValidationError("Unsupported DICOM frame transfer syntax", "path")
        is_rle = syntax == RLELossless
        header, frame = outputs["header"], outputs["frame"]
        decode_options = _sample_options(header["stored_samples"], syntax)
        rows, cols = decode_options["rows"], decode_options["columns"]
        components = decode_options["samples_per_pixel"]
        bits = decode_options["bits_allocated"]
        if is_rle:
            check_rle_sample_width(bits)
        itemsize = bits // 8
        check_allocation([cols, rows, 1], components, itemsize)
        frame_bytes = rows * cols * components * itemsize
        if frame_bytes > int(self.parameters["maximum_frame_mib"]) * 1024**2:
            raise ValidationError("DICOM frame exceeds Maximum frame MiB", "maximum_frame_mib")
        attrs = frame["attributes"]
        origin, spacing, direction = _patient_grid(header["instance"], attrs)
        sitk = sitk_module()
        frame_number, frame_count = frame["frame_number"], frame["frame_count"]
        maximum_encoded = int(self.parameters["maximum_encoded_mib"]) * 1024**2
        if is_jpeg_syntax(syntax):
            pixels = decode_jpeg_frame(
                stream, frame_number, frame_count, decode_options, maximum_encoded,
                syntax=syntax,
            )
        elif syntax in (JPEGLSLossless, JPEGLSNearLossless):
            pixels = decode_jpegls_frame(
                stream, frame_number, frame_count, decode_options, maximum_encoded,
                near_lossless=syntax == JPEGLSNearLossless,
            )
        elif is_jpeg2000_syntax(syntax):
            pixels = decode_jpeg2000_frame(
                stream, frame_number, frame_count, decode_options, maximum_encoded,
                syntax=syntax,
            )
        elif is_rle:
            encoded = read_rle_frame(
                stream, frame_number, frame_count, decode_options,
                maximum_encoded,
            )
            pixels = decode_rle_frame(encoded, decode_options)
        else:
            pixels = _native_pixels(stream, syntax, decode_options, frame_count, frame_number - 1)
        pixels = _checked_samples(pixels, _frame_shape(decode_options), decode_options)
        native = sitk.GetImageFromArray(pixels[np.newaxis, ...], isVector=components > 1)
        native.SetOrigin(origin)
        native.SetSpacing(spacing)
        native.SetDirection(direction)
        z_source = "SpacingBetweenSlices" if "SpacingBetweenSlices" in attrs else "singleton_1_mm"
        frame.update({
            **_sample_domain(decode_options, syntax),
            "coordinate_system": "LPS",
            "frame_of_reference_uid": header["instance"].get("FrameOfReferenceUID"),
            "z_spacing_source": z_source,
        })
        payload = {"medical_dicom_frame": frame}
        image = MedicalImage(native, payload)
        frame["grid"] = image.describe()
        outputs["image"] = image
        return {"image": payload}
