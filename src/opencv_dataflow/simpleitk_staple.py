"""Native STAPLE consensus for aligned medical label images."""

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_image import (
    MedicalImage,
    check_allocation,
    image_metadata,
    set_information,
    sitk_module,
)
from .simpleitk_label_inputs import LABEL_MAP_PORTS, aligned_label_maps


class MedicalStaple(Block):
    type_id, title = "sitk.staple", "Estimate medical label consensus (STAPLE)"
    category, block_type, subtype = "SimpleITK", "Image processing", "Segmentation"
    description = "Estimate a foreground probability map from multiple aligned segmentations."
    inputs = tuple(
        Port(name, "sitk", required=index < 2, required_when_connected=index >= 2)
        for index, name in enumerate(LABEL_MAP_PORTS)
    )
    outputs = (
        Port("image", "sitk"),
        Port("probability", "sitk"),
        Port("count", "integer"),
        Port("info", "data"),
    )
    payload_reference = "labels"
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "foreground_value": 1,
        "probability_threshold": 0.95,
        "confidence_weight": 1.0,
        "max_iterations": 100,
        "input_alignment": "same_ticket",
    }
    parameter_choices = {"input_alignment": ("same_ticket", "physical_grid")}
    parameter_ranges = {
        "probability_threshold": NumericRange(0, 1),
        "confidence_weight": NumericRange(1e-6),
        "max_iterations": NumericRange(1, 1000, whole=True),
    }
    parameter_help = {
        "foreground_value": "One integer label ID to fuse. All other labels count as background.",
        "probability_threshold": "Probabilities strictly greater than this become foreground.",
        "confidence_weight": "Multiplier for the native foreground prevalence prior.",
        "max_iterations": "Cap the number of native estimation iterations.",
        "input_alignment": "Require matching physical grids. "
        "Same ticket also checks known tickets.",
    }
    input_help = {
        "labels": "First label estimate. Its grid, tags and ticket define the outputs.",
        **{name: "Another aligned scalar integer label estimate." for name in LABEL_MAP_PORTS[1:]},
    }
    output_help = {
        "image": "UInt8 consensus mask with zero background and one foreground.",
        "probability": "Float64 foreground probability on the input grid.",
        "count": "Number of voxels above the configured probability threshold.",
        "info": "Fitted sensitivity and specificity by input port and native iteration count.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        label = p["foreground_value"]
        if type(label) is not int or not -(2**63) <= label < 2**64:
            raise ValidationError("Use an integer foreground label ID", "foreground_value")

    def process(self, inputs):
        sitk, p = sitk_module(), self.parameters
        if self._cancelled():
            raise InterruptedError("Medical STAPLE stopped")
        image, maps = aligned_label_maps(sitk, self, inputs)
        size = list(image.GetSize())
        check_allocation(size, len(maps), 1)
        check_allocation(size, 1, 8)
        estimates = []
        positive = 0
        for values in maps.values():
            binary = values == p["foreground_value"]
            positive += int(np.count_nonzero(binary))
            native = sitk.GetImageFromArray(binary.astype(np.uint8))
            native.CopyInformation(image)
            estimates.append(native)
        total = maps["labels"].size * len(maps)
        if positive == 0 or positive == total:
            raise ValidationError(
                "STAPLE needs foreground and background votes across the estimates",
                "foreground_value",
            )
        prevalence_prior = (positive / total) * float(p["confidence_weight"])
        if not 0 < prevalence_prior < 1:
            raise ValidationError(
                "The scaled foreground prior must lie between 0 and 1", "confidence_weight"
            )

        operator = sitk.STAPLEImageFilter()
        operator.SetForegroundValue(1)
        operator.SetConfidenceWeight(float(p["confidence_weight"]))
        operator.SetMaximumIterations(int(p["max_iterations"]))
        operator.AddCommand(
            sitk.sitkProgressEvent, lambda: operator.Abort() if self._cancelled() else None
        )
        try:
            probability = operator.Execute(estimates)
        except RuntimeError as exc:
            if self._cancelled():
                raise InterruptedError("Medical STAPLE stopped") from exc
            raise
        finally:
            operator.RemoveAllCommands()
        if self._cancelled():
            raise InterruptedError("Medical STAPLE stopped")

        values = sitk.GetArrayViewFromImage(probability)
        sensitivity = operator.GetSensitivity()
        specificity = operator.GetSpecificity()
        if not (
            0 <= float(values.min()) <= float(values.max()) <= 1
            and all(0 <= rate <= 1 for rate in (*sensitivity, *specificity))
        ):
            raise ValidationError("STAPLE did not produce valid probabilities or fit statistics")
        consensus = probability > float(p["probability_threshold"])
        count = int(np.count_nonzero(sitk.GetArrayViewFromImage(consensus)))
        grid = image_metadata(image)
        set_information(probability, grid)
        set_information(consensus, grid)
        payload = self.input_payloads["labels"]
        iterations = int(operator.GetElapsedIterations())
        return Result(
            {
                "image": MedicalImage(consensus, payload),
                "probability": MedicalImage(probability, payload),
                "count": count,
                "info": {
                    "iterations": iterations,
                    "reached_iteration_limit": iterations >= p["max_iterations"],
                    "prior_foreground_probability": prevalence_prior,
                    "estimates": [
                        {"port": name, "sensitivity": sens, "specificity": spec}
                        for name, sens, spec in zip(maps, sensitivity, specificity, strict=True)
                    ],
                },
            },
            payloads={"count": {}, "info": {}},
            message=f"Estimated consensus from {len(maps)} label maps",
        )
