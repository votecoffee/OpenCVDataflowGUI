"""Bounded scikit-image operations on 2D inspection label planes."""

import numpy as np

from .core import Block, Port, Result
from .label_measurement import check_label_plane
from .parameter_validation import NumericRange, ValidationError
from .selection import selection_mask
from .skimage_regions import INSTALL

_INT32 = np.iinfo(np.int32)
_MAX_IDS = 10_000


def _segmentation_module():
    try:
        from skimage import segmentation
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    return segmentation


def _native_labels(source, background):
    """Shift foreground IDs into the positive int64 range in their original order."""
    check_label_plane(source)
    labels = np.asarray(source, dtype=np.int32)
    shift = 1 - int(labels.min())
    native = labels.astype(np.int64) + shift
    native[(labels == background) | (labels == -1)] = 0
    return labels, native, shift


class _Labels(Block):
    category = block_type = "Image processing"
    subtype = "Segmentation"
    inputs = (Port("labels"),)
    payload_reference = "labels"
    preview_safe = parallel_safe = True
    defaults = {"background_label": 0}
    parameter_ranges = {"background_label": NumericRange(_INT32.min, _INT32.max, whole=True)}
    parameter_help = {
        "background_label": "ID for input background. Set -1 when zero represents a real class.",
    }
    input_help = {
        "labels": "Single-channel uint8, uint16, int16 or int32 labels. -1 is excluded "
        "unless used as background. Other signed IDs are accepted.",
    }


class RelabelSequential(_Labels):
    type_id, title = "skimage.relabel_sequential", "Relabel sequential"
    process_inputs_readonly = True
    outputs = (Port("labels"), Port("forward_map", "data"), Port("inverse_map", "data"))
    defaults = {**_Labels.defaults, "offset": 1}
    parameter_ranges = {
        **_Labels.parameter_ranges,
        "offset": NumericRange(1, _INT32.max, whole=True),
    }
    parameter_help = {
        **_Labels.parameter_help,
        "offset": "First positive output ID. Foreground IDs are compacted in original "
        "numeric order. Output background is zero.",
    }

    def process(self, inputs):
        p = self.parameters
        background = int(p["background_label"])
        original, native, shift = _native_labels(inputs["labels"], background)
        count = int(np.count_nonzero(np.unique(native)))
        if count > _MAX_IDS:
            raise ValidationError("Relabeling supports up to 10,000 foreground IDs")
        offset = int(p["offset"])
        if offset + count - 1 > _INT32.max:
            raise ValidationError("Offset and label count exceed the int32 range", "offset")
        compact, forward, _ = _segmentation_module().relabel_sequential(native, offset=offset)
        labels = compact.astype(np.int32)
        # Read the sparse map entries directly. Materializing the ArrayMap
        # would allocate according to the maximum input label.
        foreground = forward.in_values > 0
        pairs = [
            list(pair)
            for pair in zip(
                (forward.in_values[foreground] - shift).tolist(),
                forward.out_values[foreground].tolist(),
                strict=True,
            )
        ]
        if np.any(original == background):
            pairs.append([background, 0])
        if background != -1:
            excluded = original == -1
            if excluded.any():
                labels[excluded] = -1
                pairs.append([-1, -1])
        pairs.sort()
        return Result(
            {
                "labels": labels,
                "forward_map": pairs,
                "inverse_map": sorted([after, before] for before, after in pairs),
            },
            message=f"Compacted {count} label IDs",
        )


class ClearBorder(_Labels):
    type_id, title = "skimage.clear_border", "Clear border labels"
    process_inputs_readonly = True
    inputs = (
        *_Labels.inputs,
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("labels"), Port("removed_mask"), Port("removed_labels", "data"))
    defaults = {
        **_Labels.defaults,
        "buffer_size": 0,
        "fill_value": 0,
        "mask_alignment": "same_frame",
    }
    parameter_choices = {"mask_alignment": ("same_frame", "pixel_grid")}
    parameter_ranges = {
        **_Labels.parameter_ranges,
        "buffer_size": NumericRange(0, 16383, whole=True),
        "fill_value": NumericRange(_INT32.min, _INT32.max, whole=True),
    }
    parameter_help = {
        **_Labels.parameter_help,
        "buffer_size": "Additional border width in pixels. Zero checks the outermost pixels. "
        "A wired mask or region defines the permitted area instead.",
        "fill_value": "ID written at cleared foreground pixels. Original background is preserved.",
        "mask_alignment": "Same frame checks spatial provenance. Pixel grid permits a separate "
        "mask on the same pixel grid.",
    }
    input_help = {
        **_Labels.input_help,
        "mask": "Nonzero pixels are valid. A component overlapping any invalid pixel is cleared.",
        "region": "Valid area as a rectangle, circle or polygon. Intersects a wired mask.",
    }

    def process(self, inputs):
        p = self.parameters
        source = inputs["labels"]
        original, native, shift = _native_labels(source, int(p["background_label"]))
        permit = selection_mask(
            inputs, source, match_mask_frame=p["mask_alignment"] == "same_frame"
        )
        buffer = int(p["buffer_size"])
        if permit is None and buffer >= min(native.shape):
            raise ValidationError("Border buffer must be smaller than both axes", "buffer_size")
        ids, counts = np.unique(native, return_counts=True)
        if np.count_nonzero(ids) > _MAX_IDS:
            raise ValidationError("Border clearing supports up to 10,000 foreground IDs")
        kept = _segmentation_module().clear_border(
            native,
            buffer_size=buffer,
            mask=None if permit is None else permit != 0,
        )
        removed = (native != 0) & (kept == 0)
        removed_ids, removed_counts = np.unique(native[removed], return_counts=True)
        remaining = counts[np.searchsorted(ids, removed_ids)] - removed_counts
        rows = [
            {
                "label": int(label - shift),
                "removed_pixels": int(lost),
                "remaining_pixels": int(left),
            }
            for label, lost, left in zip(removed_ids, removed_counts, remaining, strict=True)
        ]
        output = original.copy()
        output[removed] = p["fill_value"]
        return Result(
            {
                "labels": output,
                "removed_mask": removed.astype(np.uint8) * 255,
                "removed_labels": rows,
            },
            message=f"Cleared {int(removed.sum())} pixels across {len(rows)} label IDs",
        )
