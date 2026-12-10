"""Index and decode bounded compressed frames for DICOM stack readers."""

from .parameter_validation import ValidationError
from .pydicom_encapsulation import indexed_frame_ranges
from .pydicom_jpeg2000 import check_jpeg2000_options, read_jpeg2000_frame
from .pydicom_jpegls import check_jpegls_options, read_jpegls_frame
from .pydicom_rle import check_rle_sample_width, decode_rle_frame, read_rle_item, rle_item_ranges


def supported_stack_syntax(syntax):
    from pydicom.uid import (
        ExplicitVRBigEndian, ExplicitVRLittleEndian, HTJ2KLossless, ImplicitVRLittleEndian,
        JPEG2000Lossless, JPEGLSLossless, RLELossless,
    )

    return syntax in (
        ExplicitVRBigEndian, ExplicitVRLittleEndian, HTJ2KLossless, ImplicitVRLittleEndian,
        JPEG2000Lossless, JPEGLSLossless, RLELossless,
    )


def index_compressed_frames(stream, syntax, options, frame_count):
    from pydicom.uid import HTJ2KLossless, JPEG2000Lossless, RLELossless

    if syntax == RLELossless:
        check_rle_sample_width(options["bits_allocated"])
        return [[item] for item in rle_item_ranges(stream, frame_count)]
    if syntax in (JPEG2000Lossless, HTJ2KLossless):
        high_throughput = syntax == HTJ2KLossless
        check_jpeg2000_options(options, high_throughput=high_throughput)
        return indexed_frame_ranges(stream, frame_count, "HTJ2K" if high_throughput else "JPEG 2000")
    check_jpegls_options(options)
    return indexed_frame_ranges(stream, frame_count, "JPEG-LS")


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
    from pydicom.uid import HTJ2KLossless, JPEG2000Lossless, RLELossless

    if syntax == RLELossless:
        item, = items
        return decode_rle_frame(read_rle_item(stream, item, options), options)
    if syntax in (JPEG2000Lossless, HTJ2KLossless):
        return read_jpeg2000_frame(stream, items, options, high_throughput=syntax == HTJ2KLossless)
    return read_jpegls_frame(stream, items, options)
