"""Multiscale scikit-image ridge filters on the source image grid."""

from abc import ABC, abstractmethod
from numbers import Real

import numpy as np

from .core import Port, Result
from .parameter_validation import NumericRange, ValidationError
from .processing import ImageTool, gray_image, image_value
from .selection import RegionalOperation
from .skeleton import SKIMAGE_INSTALL
from .skimage_regions import INSTALL


class _RidgeImage(RegionalOperation, ImageTool):
    subtype = "Filtering"
    inputs = (
        Port("image"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    region_background = "zero"
    defaults = {"sigmas": [1, 2, 4], "polarity": "dark", "border": "reflect", "border_value": 0.0}
    parameter_choices = {
        "polarity": ("dark", "bright"),
        "border": ("reflect", "constant", "nearest", "mirror", "wrap"),
    }
    parameter_ranges = {"border_value": NumericRange(-1e12, 1e12)}
    parameter_help = {
        "sigmas": "One to eight distinct Gaussian scales from 1 to 12 pixels.",
        "polarity": "Select dark or bright ridges.",
        "border": "How the filter samples beyond the image edge.",
        "border_value": "Original grayscale intensity outside the frame with constant border mode.",
    }
    process_inputs_readonly = True
    parallel_safe = True

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        sigmas = p["sigmas"]
        if (
            not isinstance(sigmas, (list, tuple))
            or not 1 <= len(sigmas) <= 8
            or any(
                isinstance(sigma, bool) or not isinstance(sigma, Real) or not 1 <= sigma <= 12
                for sigma in sigmas
            )
            or len(set(sigmas)) != len(sigmas)
        ):
            raise ValidationError(
                "Enter one to eight distinct numeric sigmas from 1 to 12 pixels", "sigmas"
            )

    @staticmethod
    def _check_work(source, scale_passes):
        pixels = source.shape[0] * source.shape[1]
        if not 0 < pixels <= 2_100_000 or pixels * scale_passes > 16_800_000:
            raise ValidationError(
                "Use up to 2.1 million pixels and 16.8 million pixel-scale-polarity evaluations"
            )


class MultiscaleRidges(_RidgeImage):
    type_id, title = "inspect.multiscale_ridges", "Multiscale ridge response"
    outputs = (Port("image"), Port("scale", required=False))
    region_outputs = ("image", "scale")
    parameter_choices = {**_RidgeImage.parameter_choices, "polarity": ("dark", "bright", "both")}
    parameter_help = {
        **_RidgeImage.parameter_help,
        "sigmas": "One to eight distinct Gaussian scales from 1 to 12 pixels. "
        "The scale image reports the strongest response's sigma (zero where response is zero). "
        "Sigma is a filter setting, not a direct width measurement.",
        "polarity": "Detect dark or bright ridges, or keep the stronger of both.",
    }
    input_help = {
        "image": "Grayscale or color uint8, uint16 or float32. Response uses grayscale intensity "
        "units. Requires the morphology install extra.",
        "mask": "Zero both outputs outside the mask while retaining full-image neighborhoods.",
        "region": "Zero both outputs outside the region. Intersected with a wired mask.",
    }

    def process(self, inputs):
        try:
            from skimage.filters import sato
        except ImportError as exc:
            raise RuntimeError(SKIMAGE_INSTALL) from exc
        source = inputs["image"]
        p = self.parameters
        sigmas = sorted(p["sigmas"])
        polarity = p["polarity"]
        signs = (True, False) if polarity == "both" else (polarity == "dark",)
        self._check_work(source, len(sigmas) * len(signs))
        gray = gray_image(source).astype(np.float32, copy=False)
        if not np.isfinite(gray).all():
            raise ValidationError("Ridge filtering requires finite grayscale intensities")
        strength = np.zeros_like(gray)
        scale = np.zeros_like(gray)
        border_value = float(p["border_value"])
        for sigma in sigmas:
            for dark in signs:
                # Sato negates bright-mode pixels internally. Match the padding to that sign.
                response = sato(
                    gray,
                    sigmas=(sigma,),
                    black_ridges=dark,
                    mode=p["border"],
                    cval=border_value if dark else -border_value,
                )
                if not np.isfinite(response).all():
                    raise ValidationError("Nonfinite ridge response. Reduce the intensity range.")
                stronger = response > strength
                strength[stronger] = response[stronger]
                scale[stronger] = sigma
        return Result(
            {"image": strength, "scale": scale},
            message=f"{polarity.title()} ridges across {len(sigmas)} scales",
        )


class _NativeRidge(_RidgeImage, ABC):
    preview_safe = True
    payload_reference = "image"
    input_help = {
        "image": "A finite 2D grayscale image or supported color image converted to luminance.",
        "mask": "Zero the response outside the mask. Filtering uses full-image neighborhoods.",
        "region": "Zero the response outside the region, intersected with a wired mask.",
    }

    @abstractmethod
    def _response(self, filters, gray, options):
        """Return the native response over all configured scales."""

    def process(self, inputs):
        try:
            from skimage import filters
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        source = inputs["image"]
        p = self.parameters
        self._check_work(source, len(p["sigmas"]))
        values = image_value(source)
        gray = (values if values.ndim == 2 else gray_image(source)).astype(np.float64, copy=False)
        if np.max(np.abs(gray)) > 1e100:
            raise ValidationError("Ridge filtering requires magnitudes up to 1e100")
        dark = p["polarity"] == "dark"
        options = {
            "sigmas": p["sigmas"],
            "black_ridges": dark,
            "mode": p["border"],
            # The native filters work on a negated image when detecting bright ridges.
            "cval": float(p["border_value"]) * (1 if dark else -1),
        }
        response = self._response(filters, gray, options)
        if not np.isfinite(response).all():
            raise ValidationError("Nonfinite ridge response. Reduce the intensity range.")
        return Result(
            {"image": response.astype(np.float32)},
            message=f"{p['polarity'].title()} ridges across {len(p['sigmas'])} scales",
        )


class _VesselnessRidge(_NativeRidge):
    operation: str
    defaults = {**_RidgeImage.defaults, "beta": 0.5, "gamma_mode": "auto", "gamma": 15.0}
    parameter_choices = {**_RidgeImage.parameter_choices, "gamma_mode": ("auto", "fixed")}
    parameter_ranges = {
        **_RidgeImage.parameter_ranges,
        "beta": NumericRange(1e-6, 1e3),
        "gamma": NumericRange(1e-9, 1e100),
    }
    parameter_help = {
        **_RidgeImage.parameter_help,
        "beta": "Sensitivity to blob-like structures.",
        "gamma_mode": "Auto uses half the maximum Hessian norm from the first listed sigma.",
        "gamma": "Structuredness sensitivity in source intensity units when Gamma mode is Fixed.",
    }

    def _response(self, filters, gray, options):
        p = self.parameters
        native = getattr(filters, self.operation)
        return native(
            gray,
            beta=float(p["beta"]),
            gamma=None if p["gamma_mode"] == "auto" else float(p["gamma"]),
            **options,
        )


class FrangiRidges(_VesselnessRidge):
    type_id, title = "skimage.frangi", "Frangi ridge response"
    operation = "frangi"


class HessianRidges(_VesselnessRidge):
    type_id, title = "skimage.hessian", "Hybrid Hessian response"
    operation = "hessian"
    defaults = {**_VesselnessRidge.defaults, "gamma_mode": "fixed"}
    output_help = {"image": "Native hybrid Hessian response. A zero Frangi score becomes 1."}


class MeijeringRidges(_NativeRidge):
    type_id, title = "skimage.meijering", "Meijering ridge response"
    defaults = {**_RidgeImage.defaults, "alpha_mode": "auto", "alpha": 1 / 3}
    parameter_choices = {**_RidgeImage.parameter_choices, "alpha_mode": ("auto", "fixed")}
    parameter_ranges = {**_RidgeImage.parameter_ranges, "alpha": NumericRange(-10, 10)}
    parameter_help = {
        **_RidgeImage.parameter_help,
        "alpha_mode": "Auto uses the native coefficient of one third for a 2D image.",
        "alpha": "Weight of the other Hessian eigenvalue in Fixed mode.",
    }

    def _response(self, filters, gray, options):
        p = self.parameters
        alpha = None if p["alpha_mode"] == "auto" else float(p["alpha"])
        return filters.meijering(gray, alpha=alpha, **options)
