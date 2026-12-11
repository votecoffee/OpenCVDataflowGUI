"""Compose medical label maps without arithmetic on label IDs."""

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import ValidationError
from .simpleitk_image import MedicalImage, image_metadata, set_information, sitk_module
from .simpleitk_label_data import validate_label_ids
from .simpleitk_label_inputs import LABEL_MAP_PORTS, aligned_label_maps, chunks, require_label_fit


def _combine_chunk(destination, sources, assigned, background, prefer_last):
    overlap = np.zeros(destination.shape, dtype=bool)
    conflict = np.zeros_like(overlap)
    for samples, replacement in zip(sources, assigned, strict=True):
        foreground = samples != background
        covered = foreground & (destination != background)
        overlap |= covered
        labels = (
            samples.astype(destination.dtype, copy=False) if replacement is None else replacement
        )
        conflict |= covered & (destination != labels)
        update = foreground if prefer_last else foreground & ~covered
        np.copyto(destination, labels, where=update)
    return overlap, conflict


class MedicalLabelCompose(Block):
    type_id, title = "sitk.label_compose", "Compose medical labels"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = "Merge foreground labels across aligned maps and mark conflicting IDs."
    inputs = tuple(
        Port(name, "sitk", required=i < 2, required_when_connected=i >= 2)
        for i, name in enumerate(LABEL_MAP_PORTS)
    )
    outputs = (
        Port("image", "sitk"),
        Port("overlap", "sitk"),
        Port("conflict", "sitk"),
        Port("conflict_count", "integer"),
        Port("info", "data"),
    )
    payload_reference = "labels"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "background_label": 0,
        "foreground_labels": {},
        "conflict_policy": "fail",
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "conflict_policy": ("fail", "background", "first_input", "last_input"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_help = {
        "background_label": "Shared empty ID. Background samples never overwrite a foreground ID.",
        "foreground_labels": "Optional object mapping input port names to assigned foreground IDs.",
        "conflict_policy": "Fail or clear conflicting voxels, or choose the first or last input.",
        "input_alignment": "Match grids. Same ticket mode also matches known tickets.",
    }
    input_help = {
        "labels": "First integer label map. Defines the output pixel type, grid and ticket.",
        **{name: "Aligned integer label map or mask." for name in LABEL_MAP_PORTS[1:]},
    }
    output_help = {
        "image": "Composed labels in the first map's pixel type.",
        "overlap": "UInt8 mask marking voxels occupied by at least two inputs.",
        "conflict": "UInt8 mask marking voxels with different foreground IDs.",
        "conflict_count": "Number of voxels with different foreground IDs.",
        "info": "Policy, assignments, foreground, overlap and conflict counts.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        background, assignments = p["background_label"], p["foreground_labels"]
        validate_label_ids(background, [])
        if not isinstance(assignments, dict) or any(
            port not in LABEL_MAP_PORTS
            or type(label) is not int
            or not -(2**63) <= label < 2**64
            or label == background
            for port, label in assignments.items()
        ):
            raise ValidationError(
                "Map input port names to nonbackground integer labels", "foreground_labels"
            )

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        native, maps = aligned_label_maps(sitk, self, inputs)
        reference = maps["labels"]
        background = p["background_label"]
        dtype = reference.dtype
        output_limits = np.iinfo(dtype)
        assignments = {}
        for name, samples in maps.items():
            limits = np.iinfo(samples.dtype)
            if not limits.min <= background <= limits.max:
                raise ValidationError(
                    "Background label must fit each input type", "background_label", name
                )
            if name in p["foreground_labels"]:
                label = p["foreground_labels"][name]
                if not output_limits.min <= label <= output_limits.max:
                    raise ValidationError(
                        "Assigned ID must fit the first map's pixel type", "foreground_labels", name
                    )
                assignments[name] = np.asarray(label, dtype=dtype)
            else:
                require_label_fit(samples, dtype, name)
        sources = [samples.reshape(-1) for samples in maps.values()]
        assigned = [assignments.get(name) for name in maps]
        policy = p["conflict_policy"]
        clear_conflict = policy in ("fail", "background")
        prefer_last = policy == "last_input"
        selected = np.full(reference.size, background, dtype=dtype)
        overlap_mask = np.empty(reference.size, dtype=np.uint8)
        conflict_mask = np.empty(reference.size, dtype=np.uint8)
        for span in chunks(selected):
            destination = selected[span]
            overlap, conflict = _combine_chunk(
                destination, [array[span] for array in sources], assigned, background, prefer_last
            )
            overlap_mask[span] = overlap
            conflict_mask[span] = conflict
            if clear_conflict:
                destination[conflict] = background

        conflicts = int(np.count_nonzero(conflict_mask))
        overlaps = int(np.count_nonzero(overlap_mask))
        passed = policy != "fail" or not conflicts
        grid = image_metadata(native)
        outputs = {}
        for name, pixels in (
            ("image", selected),
            ("overlap", overlap_mask),
            ("conflict", conflict_mask),
        ):
            result = sitk.GetImageFromArray(pixels.reshape(reference.shape))
            set_information(result, grid)
            outputs[name] = MedicalImage(result, self.input_payloads["labels"])
        outputs.update(
            conflict_count=conflicts,
            info={
                "input_ports": list(maps),
                "background_label": background,
                "foreground_labels": {name: int(label) for name, label in assignments.items()},
                "conflict_policy": policy,
                "foreground_count": int(np.count_nonzero(selected != background)),
                "overlap_count": overlaps,
                "conflict_count": conflicts,
            },
        )
        message = f"Composed {len(maps)} maps, {overlaps} overlaps, {conflicts} conflicts"
        return Result(
            outputs,
            passed=passed,
            message=message,
            fail_reasons=[] if passed else [{"code": "medical_label_conflict", "message": message}],
            payloads={"conflict_count": {}, "info": {}},
        )
