"""Single-frame luminance adaptation on the original image grid."""

import cv2
import numpy as np

from .core import Port, Result
from .images import ImageArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .processing import ImageTool, image_value
from .retina_preprocessing import RETINA_MOSAICS, create_retina
from .selection import SELECTION_INPUTS, selection_mask


class RetinaToneMap(ImageTool):
    type_id, title, subtype = "cv.tonemap_retina", "Tone map (Retina)", "Exposure stacks"
    description = "Apply Retina's two-stage local luminance adaptation to a still image."
    inputs = SELECTION_INPUTS
    outputs = (Port("image"), Port("report", "data"))
    preview_safe = parallel_safe = process_inputs_readonly = True
    requires_opencl_context = True
    defaults = {
        "photoreceptor_sensitivity": 0.75,
        "ganglion_sensitivity": 0.75,
        "color_sampling": "bayer",
    }
    parameter_ranges = {
        "photoreceptor_sensitivity": NumericRange(0, 0.99),
        "ganglion_sensitivity": NumericRange(0, 0.99),
    }
    parameter_choices = {"color_sampling": tuple(RETINA_MOSAICS)}
    parameter_help = {
        "photoreceptor_sensitivity": "Strength of the first local luminance compression stage.",
        "ganglion_sensitivity": "Strength of the second local luminance compression stage.",
        "color_sampling": "Native color mosaic. Random may vary between executions.",
    }
    input_help = {
        "image": "Grayscale, BGR or RGB in uint8, uint16 or nonnegative float. "
        "For HDR, float samples above 1 set the working white point.",
        "mask": "Write the adapted values inside this mask. Outside uses linear byte conversion.",
        "region": "Combine a source-grid region with the optional mask.",
    }
    output_help = {
        "image": "Native 8-bit display image with the source grid and channel order.",
        "report": "Working white in source units, selected pixel count and native method.",
    }

    def process(self, inputs):
        source = inputs["image"]
        height, width = source.shape[:2]
        if min(height, width) < 16 or max(height, width) > 4096 or height * width > 1_048_576:
            raise ValidationError("Retina supports 16–4096 pixels per axis and 1,048,576 total")
        encoding = image_format(source)
        channels = 1 if source.ndim == 2 else source.shape[2]
        if {"gray": 1, "bgr": 3, "rgb": 3}.get(encoding) != channels:
            raise ValidationError("Use gray, BGR or RGB with matching pixel channels")
        samples = image_value(source, (np.uint8, np.uint16, np.float32, np.float64), canonical=True)
        if samples.dtype.kind == "f":
            if samples.min() < 0:
                raise ValidationError("Retina tone mapping requires nonnegative float samples")
            input_white = max(1.0, float(samples.max()))
        else:
            input_white = int(np.iinfo(samples.dtype).max)
        signal = np.multiply(samples, 255.0 / input_white, dtype=np.float64).astype(np.float32)
        mask = selection_mask(inputs, source)
        selected = height * width if mask is None else cv2.countNonZero(mask)
        p = self.parameters
        if selected and signal.any():
            color = channels == 3
            mapper = create_retina((width, height), color, p["color_sampling"])
            # Only the two sensitivities affect the fast path. Keep native defaults for Parvo.
            mapper.setupOPLandIPLParvoChannel(
                color,
                True,
                float(p["photoreceptor_sensitivity"]),
                0.9,
                0.53,
                0.01,
                0.5,
                7.0,
                float(p["ganglion_sensitivity"]),
            )
            # Avoid zero denominators in the native adaptation stages.
            adapted = mapper.applyFastToneMapping(np.maximum(signal, np.float32(1e-4)))
            if adapted is None or adapted.shape != signal.shape or adapted.dtype != np.uint8:
                raise ValidationError("OpenCV Retina returned an invalid display image")
            if mask is not None:
                outside = mask == 0
                adapted[outside] = np.rint(signal[outside]).astype(np.uint8)
        else:
            adapted = np.rint(signal).astype(np.uint8)

        if encoding == "rgb":
            adapted = cv2.cvtColor(adapted, cv2.COLOR_BGR2RGB)
        context = {
            key: value
            for key, value in self.input_payloads["image"].items()
            if key not in ("alpha_representation", "raw_sensor")
        }
        return Result(
            {
                "image": ImageArray(adapted, encoding),
                "report": {
                    "method": "Retina.applyFastToneMapping",
                    "input_white": input_white,
                    "selected_pixels": selected,
                },
            },
            payloads={"image": context, "report": context},
            message=f"Tone mapped {selected:,} pixels with Retina",
        )
