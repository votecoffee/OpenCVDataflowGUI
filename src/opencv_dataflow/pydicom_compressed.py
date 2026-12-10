"""Index and decode bounded compressed frames for DICOM stack readers."""

from .parameter_validation import ValidationError
from .pydicom_jpeg import index_jpeg_frames, read_jpeg_frame
from .pydicom_jpeg2000 import index_jpeg2000_frames, is_jpeg2000_syntax, read_jpeg2000_frame
from .pydicom_jpegls import index_jpegls_frames, read_jpegls_frame
from .pydicom_rle import check_rle_sample_width, decode_rle_frame, read_rle_item, rle_item_ranges


def supported_stack_syntax(syntax):
    from pydicom.uid import (
        ExplicitVRBigEndian,
        ExplicitVRLittleEndian,
        ImplicitVRLittleEndian,
        JPEGBaseline8Bit,
        JPEGLosslessSV1,
        JPEGLSLossless,
        JPEGLSNearLossless,
        RLELossless,
    )

    return syntax in (
        ExplicitVRBigEndian, ExplicitVRLittleEndian, ImplicitVRLittleEndian,
        JPEGBaseline8Bit, JPEGLSLossless, JPEGLSNearLossless, JPEGLosslessSV1, RLELossless,
    ) or is_jpeg2000_syntax(syntax)


def index_compressed_frames(stream, syntax, options, frame_count):
    from pydicom.uid import JPEGBaseline8Bit, JPEGLosslessSV1, JPEGLSNearLossless, RLELossless

    if syntax == RLELossless:
        check_rle_sample_width(options["bits_allocated"])
        return [[item] for item in rle_item_ranges(stream, frame_count)]
    if syntax in (JPEGBaseline8Bit, JPEGLosslessSV1):
        return index_jpeg_frames(stream, frame_count, options, lossless=syntax == JPEGLosslessSV1)
    if is_jpeg2000_syntax(syntax):
        return index_jpeg2000_frames(stream, frame_count, options, syntax)
    return index_jpegls_frames(stream, frame_count, options, near_lossless=syntax == JPEGLSNearLossless)


def check_encoded_stack_budget(frames, parameters):
    maximum_frame = int(parameters["maximum_encoded_frame_mib"]) * 1024**2
    maximum_volume = int(parameters["maximum_encoded_volume_mib"]) * 1024**2
    total = 0
    for items in frames:
        size = sum(length for _, length in items)
        if size > maximum_frame:
            raise ValidationError(
                "DICOM compressed frame exceeds Maximum encoded frame MiB", "maximum_encoded_frame_mib"
            )
        total += size
    if total > maximum_volume:
        raise ValidationError(
            "DICOM compressed frames exceed Maximum encoded volume MiB", "maximum_encoded_volume_mib"
        )


def read_compressed_frame(stream, syntax, items, options):
    from pydicom.uid import JPEGBaseline8Bit, JPEGLosslessSV1, JPEGLSNearLossless, RLELossless

    if syntax == RLELossless:
        item, = items
        return decode_rle_frame(read_rle_item(stream, item, options), options)
    if syntax in (JPEGBaseline8Bit, JPEGLosslessSV1):
        return read_jpeg_frame(stream, items, options, lossless=syntax == JPEGLosslessSV1)
    if is_jpeg2000_syntax(syntax):
        return read_jpeg2000_frame(stream, items, options, syntax=syntax)
    return read_jpegls_frame(stream, items, options, near_lossless=syntax == JPEGLSNearLossless)
