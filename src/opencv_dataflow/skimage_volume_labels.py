"""Connected-component labels on scalar calibrated volumes."""

import numpy as np

from .core import Block, Port, Result
from .parameter_validation import NumericRange, ValidationError
from .simpleitk_image import MedicalImage, image_metadata, set_information, sitk_module
from .skimage_histogram_match import _volume_array, _volume_selection
from .skimage_regions import INSTALL

_CONNECTIVITY = {6: 1, 18: 2, 26: 3}


class LabelVolume(Block):
    type_id, title = "skimage.label_volume", "Label connected volume components"
    category = block_type = "Image processing"
    subtype = "Segmentation"
    description = "Label connected foreground components on a calibrated 3D voxel grid."
    inputs = (
        Port("image", "sitk"),
        Port("mask", "sitk", required=False, required_when_connected=True),
    )
    outputs = (Port("labels", "sitk"), Port("count", "integer"), Port("info", "data"))
    defaults = {"input_mode": "binary", "connectivity": 26, "background_value": 0}
    parameter_choices = {
        "input_mode": ("binary", "equal_values"),
        "connectivity": tuple(_CONNECTIVITY),
    }
    parameter_ranges = {
        "background_value": NumericRange(-(2**31), 2**32 - 1, whole=True),
    }
    parameter_help = {
        "input_mode": "Binary combines foreground values. Equal values connects only matching "
        "integer samples.",
        "connectivity": "6 joins faces. 18 also joins edges. 26 also joins corners.",
        "background_value": "Input sample reserved for background. Output background is zero.",
    }
    input_help = {
        "image": "Scalar 3D SimpleITK volume. Equal values mode needs integer samples.",
        "mask": "Optional same-grid mask. Excluded voxels become background before labeling.",
    }
    output_help = {
        "labels": "Scalar int32 volume. Background is zero and IDs are consecutive from one.",
        "count": "Number of connected components.",
        "info": "Connectivity, mode, background value, and voxel counts.",
    }
    payload_reference = "image"
    parallel_safe = preview_safe = process_inputs_readonly = True

    def process(self, inputs):
        try:
            from skimage.measure import label
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc

        sitk = sitk_module()
        source, values = _volume_array(inputs["image"], sitk)
        selected = _volume_selection(inputs.get("mask"), source, sitk)
        p = self.parameters
        connectivity = int(p["connectivity"])
        background = int(p["background_value"])
        if p["input_mode"] == "binary":
            samples = values != np.int64(background)
            if selected is not None:
                samples &= selected
            native_background = 0
        else:
            if values.dtype.kind not in "iu":
                raise ValidationError("Equal values mode requires an integer volume", "input_mode")
            samples = values.astype(np.int64)
            if selected is not None:
                samples[~selected] = background
            native_background = background

        labels, count = label(
            samples,
            background=native_background,
            connectivity=_CONNECTIVITY[connectivity],
            return_num=True,
        )
        native = sitk.GetImageFromArray(labels.astype(np.int32, copy=False), isVector=False)
        set_information(native, image_metadata(source))
        return Result(
            {
                "labels": MedicalImage(native, self.input_payloads["image"]),
                "count": int(count),
                "info": {
                    "input_mode": p["input_mode"],
                    "connectivity": connectivity,
                    "background_value": background,
                    "selected_voxels": values.size
                    if selected is None
                    else int(np.count_nonzero(selected)),
                    "foreground_voxels": int(np.count_nonzero(labels)),
                },
            },
            message=f"{int(count):,} connected components",
        )
