"""Exact label voting and agreement on an aligned medical grid."""

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import ValidationError
from .simpleitk_image import (
    MedicalImage,
    image_metadata,
    require_medical,
    set_information,
    sitk_module,
)
from .simpleitk_label_data import aligned_medical_input, chunks, require_integer_labels

_ADDITIONAL_VOTERS = ("labels_b", "labels_c", "labels_d", "labels_e")


def _vote_chunk(ballots):
    # Count only labels in the current voxel so memory does not depend on the largest ID.
    support = np.stack(
        [(ballots == candidate).sum(axis=0, dtype=np.uint8) for candidate in ballots]
    )
    first = support.argmax(axis=0, keepdims=True)
    chosen = np.take_along_axis(ballots, first, axis=0)[0]
    strongest = np.take_along_axis(support, first, axis=0)[0]
    tied = np.any((support == strongest) & (ballots != chosen), axis=0)
    return chosen, strongest, tied


class MedicalLabelVote(Block):
    type_id, title = "sitk.label_vote", "Vote on medical labels"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = "Fuse aligned label maps and highlight disagreement and undecided samples."
    inputs = (
        Port("labels", "sitk"),
        Port("labels_b", "sitk"),
        *(
            Port(name, "sitk", required=False, required_when_connected=True)
            for name in _ADDITIONAL_VOTERS[1:]
        ),
    )
    outputs = (
        Port("image", "sitk"),
        Port("agreement", "sitk"),
        Port("disagreement", "sitk"),
        Port("unresolved", "sitk"),
        Port("disagreement_count", "integer"),
        Port("info", "data"),
    )
    payload_reference = "labels"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "mode": "plurality",
        "tie_break": "undecided",
        "undecided_label": 0,
        "input_alignment": "same_ticket",
    }
    parameter_choices = {
        "mode": ("plurality", "majority"),
        "tie_break": ("undecided", "input_order"),
        "input_alignment": ("same_ticket", "physical_grid"),
    }
    parameter_help = {
        "mode": "Plurality takes the leading label. Majority requires more than half the votes.",
        "tie_break": "For plurality ties, use the undecided label or the first tied vote by port.",
        "undecided_label": "Label to write where the configured rule has no winner.",
        "input_alignment": "Match grids. Same ticket mode also matches known tickets.",
    }
    input_help = {
        "labels": "First scalar integer label map. Defines the output grid, pixel type and ticket.",
        **{
            name: "Aligned scalar integer labels with the same ID meanings."
            for name in _ADDITIONAL_VOTERS
        },
    }
    output_help = {
        "image": "Fused labels in the first map's pixel type.",
        "agreement": "Float32 fraction of votes supporting the leading label, even when undecided.",
        "disagreement": "UInt8 mask marking voxels with more than one label among the votes.",
        "unresolved": "UInt8 mask marking voxels assigned the undecided label by the voting rule.",
        "disagreement_count": "Number of voxels with any disagreement.",
        "info": "Voter ports, unanimous, disagreement, tie and unresolved counts.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        value = p["undecided_label"]
        if type(value) is not int or not -(2**63) <= value < 2**64:
            raise ValidationError("Use an integer undecided label ID", "undecided_label")

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        native = require_medical(inputs["labels"])
        require_integer_labels(native, "labels")
        reference = sitk.GetArrayViewFromImage(native)
        limits = np.iinfo(reference.dtype)
        undecided = p["undecided_label"]
        if not limits.min <= undecided <= limits.max:
            raise ValidationError(
                "Undecided label must fit the first map's pixel type", "undecided_label"
            )
        fill = np.asarray(undecided, dtype=reference.dtype)

        ports = ["labels"]
        voters = [reference.reshape(-1)]
        for name in _ADDITIONAL_VOTERS:
            if name not in inputs:
                continue
            voter = aligned_medical_input(self, native, inputs, name)
            require_integer_labels(voter, name)
            samples = sitk.GetArrayViewFromImage(voter).reshape(-1)
            if not np.can_cast(samples.dtype, reference.dtype) and (
                int(samples.min()) < limits.min or int(samples.max()) > limits.max
            ):
                raise ValidationError("Labels must fit the first map's pixel type", name)
            voters.append(samples)
            ports.append(name)
        count = len(voters)

        fused = np.empty(reference.size, dtype=reference.dtype)
        agreement = np.empty(reference.size, dtype=np.float32)
        disagreement = np.empty(reference.size, dtype=np.uint8)
        unresolved = np.empty(reference.size, dtype=np.uint8)
        tied_count = 0
        for span in chunks(fused):
            votes = np.stack(
                [voter[span] for voter in voters], dtype=reference.dtype, casting="unsafe"
            )
            chosen, strongest, tied = _vote_chunk(votes)
            if p["mode"] == "majority":
                pending = strongest * 2 <= count
            elif p["tie_break"] == "undecided":
                pending = tied
            else:
                pending = np.zeros_like(tied)
            fused[span] = np.where(pending, fill, chosen)
            agreement[span] = strongest / count
            disagreement[span] = strongest != count
            unresolved[span] = pending
            tied_count += int(np.count_nonzero(tied))

        disagreement_count = int(np.count_nonzero(disagreement))
        unresolved_count = int(np.count_nonzero(unresolved))
        grid = image_metadata(native)
        outputs = {}
        for name, pixels in (
            ("image", fused),
            ("agreement", agreement),
            ("disagreement", disagreement),
            ("unresolved", unresolved),
        ):
            result = sitk.GetImageFromArray(pixels.reshape(reference.shape))
            set_information(result, grid)
            outputs[name] = MedicalImage(result, self.input_payloads["labels"])
        outputs.update(
            disagreement_count=disagreement_count,
            info={
                "voter_ports": ports,
                "mode": p["mode"],
                "tie_break": p["tie_break"],
                "unanimous_count": reference.size - disagreement_count,
                "disagreement_count": disagreement_count,
                "tied_count": tied_count,
                "unresolved_count": unresolved_count,
            },
        )
        return Result(
            outputs,
            payloads={"disagreement_count": {}, "info": {}},
            message=(
                f"{count} maps, {disagreement_count} disagreements, {unresolved_count} unresolved"
            ),
        )
