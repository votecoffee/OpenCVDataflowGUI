"""Bounded scikit-image operations on 2D inspection label planes."""

import numpy as np

from .core import Block, Port, Result
from .label_measurement import check_label_plane
from .parameter_validation import NumericRange, ValidationError
from .payloads import NO_VALUE, require_same_frame
from .selection import selection_mask
from .skimage_regions import INSTALL
from .tickets import ticket_key

_INT32 = np.iinfo(np.int32)
_MAX_IDS = 10_000
_SELECTION = (
    Port("mask", required=False, required_when_connected=True),
    Port("region", "data", required=False, required_when_connected=True),
)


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
    inputs = (*_Labels.inputs, *_SELECTION)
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


class ExpandLabels(_Labels):
    type_id, title = "skimage.expand_labels", "Expand labels"
    process_inputs_readonly = True
    inputs = (*_Labels.inputs, *_SELECTION)
    outputs = (Port("labels"), Port("added_mask"))
    defaults = {
        **_Labels.defaults,
        "distance": 1.0,
        "spacing_y": 1.0,
        "spacing_x": 1.0,
        "mask_alignment": "same_frame",
    }
    parameter_choices = {"mask_alignment": ("same_frame", "pixel_grid")}
    parameter_ranges = {
        **_Labels.parameter_ranges,
        "distance": NumericRange(0, 1e12),
        "spacing_y": NumericRange(1e-12, 1e6),
        "spacing_x": NumericRange(1e-12, 1e6),
    }
    parameter_help = {
        **_Labels.parameter_help,
        "distance": "Maximum Euclidean distance in the same units as the configured spacing.",
        "spacing_y": "Distance between adjacent rows in the chosen units.",
        "spacing_x": "Distance between adjacent columns in the chosen units.",
        "mask_alignment": "Same frame checks spatial provenance. Pixel grid permits "
        "a separate mask on the same pixel grid.",
    }
    input_help = {
        **_Labels.input_help,
        "mask": "Nonzero pixels permit writes to background. Seeds anywhere on the grid "
        "can influence those pixels.",
        "region": "Area where background can be filled. Intersects a wired mask.",
    }

    def process(self, inputs):
        p = self.parameters
        source = inputs["labels"]
        background = int(p["background_label"])
        original, native, shift = _native_labels(source, background)
        permit = selection_mask(
            inputs, source, match_mask_frame=p["mask_alignment"] == "same_frame"
        )
        target = original == background
        if permit is not None:
            target &= permit != 0
        output = original.copy()
        if p["distance"] and target.any() and native.any():
            grown = _segmentation_module().expand_labels(
                native,
                distance=float(p["distance"]),
                spacing=(float(p["spacing_y"]), float(p["spacing_x"])),
            )
            target &= grown > 0
            output[target] = (grown[target] - shift).astype(np.int32)
        else:
            target.fill(False)
        return Result(
            {"labels": output, "added_mask": target.astype(np.uint8) * 255},
            message=f"Expanded labels into {int(target.sum())} background pixels",
        )


def _compact_for_join(native):
    ids, inverse = np.unique(native, return_inverse=True)
    has_background = ids[0] == 0
    if ids.size - int(has_background) > _MAX_IDS:
        raise ValidationError("Segmentation join supports up to 10,000 foreground IDs per input")
    dense = inverse.astype(np.int64, copy=False)
    if not has_background:
        dense += 1
        ids = np.concatenate(([0], ids))
    return dense, ids


class JoinSegmentations(Block):
    type_id, title = "skimage.join_segmentations", "Join segmentations"
    category = block_type = "Image processing"
    subtype = "Segmentation"
    inputs = (Port("labels_a"), Port("labels_b"))
    outputs = (
        Port("labels"),
        Port("map_to_a", "data", required=False),
        Port("map_to_b", "data", required=False),
    )
    payload_reference = "labels_a"
    preview_safe = parallel_safe = process_inputs_readonly = True
    defaults = {
        "background_a": 0,
        "background_b": 0,
        "alignment": "same_frame",
        "return_mapping": True,
    }
    parameter_choices = {"alignment": ("same_frame", "pixel_grid")}
    parameter_ranges = {
        "background_a": _Labels.parameter_ranges["background_label"],
        "background_b": _Labels.parameter_ranges["background_label"],
    }
    parameter_help = {
        "background_a": "Input A background ID. Set -1 when zero represents a real class.",
        "background_b": "Input B background ID. Set -1 when zero represents a real class.",
        "alignment": "Same frame checks coordinate provenance and known tickets. Pixel grid "
        "permits separately loaded and already aligned labels.",
        "return_mapping": "Emit sparse [joined ID, original ID] pairs for both inputs.",
    }
    input_help = {
        "labels_a": "First 2D integer label plane. Supplies the output frame and ticket.",
        "labels_b": "Second label plane on the same pixel grid.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["return_mapping"]) is not bool:
            raise ValidationError("Return mapping must be on or off", "return_mapping")

    def process(self, inputs):
        a, b = inputs["labels_a"], inputs["labels_b"]
        if a.shape != b.shape:
            raise ValidationError("Joined label planes must have matching dimensions")
        p = self.parameters
        if p["alignment"] == "same_frame":
            require_same_frame((a, b), message="Joined label planes must share a coordinate frame")
            ticket_a, ticket_b = (
                self.input_payloads[name].get("ticket") for name in ("labels_a", "labels_b")
            )
            if (
                ticket_a is not None
                and ticket_b is not None
                and ticket_key(ticket_a) != ticket_key(ticket_b)
            ):
                raise ValidationError("Joined label planes have different tickets")

        background_a, background_b = int(p["background_a"]), int(p["background_b"])
        raw_a, native_a, shift_a = _native_labels(a, background_a)
        raw_b, native_b, shift_b = _native_labels(b, background_b)
        active = ((raw_a != -1) | (background_a == -1)) & ((raw_b != -1) | (background_b == -1))
        labels = np.full(a.shape, -1, dtype=np.int32)
        outputs = {
            "labels": labels,
            "map_to_a": [] if p["return_mapping"] else NO_VALUE,
            "map_to_b": [] if p["return_mapping"] else NO_VALUE,
        }
        count = 0
        if active.any():
            # Compact first so native mixed-radix coding cannot overflow
            # with large sparse IDs. Also bound the result before native work.
            dense_a, ids_a = _compact_for_join(native_a[active])
            dense_b, ids_b = _compact_for_join(native_b[active])
            count = int(np.count_nonzero(np.unique(dense_a * len(ids_b) + dense_b)))
            if count > _MAX_IDS:
                raise ValidationError(
                    "Segmentation join supports up to 10,000 joined foreground IDs"
                )
            joined = _segmentation_module().join_segmentations(
                dense_a, dense_b, return_mapping=p["return_mapping"]
            )
            if p["return_mapping"]:
                joined, map_a, map_b = joined
                for name, side, ids, shift, background in (
                    ("map_to_a", map_a, ids_a, shift_a, background_a),
                    ("map_to_b", map_b, ids_b, shift_b, background_b),
                ):
                    original_ids = ids[side.out_values]
                    original_ids = np.where(original_ids == 0, background, original_ids - shift)
                    outputs[name] = [
                        list(pair)
                        for pair in zip(side.in_values.tolist(), original_ids.tolist(), strict=True)
                    ]
            labels[active] = joined
        return Result(outputs, message=f"Joined into {count} foreground IDs")
