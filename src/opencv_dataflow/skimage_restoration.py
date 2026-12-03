"""Bounded scikit-image restoration for 2D inspection images."""

import math
from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import batched, product

import numpy as np

from .core import Block, Port, Result
from .images import DepthArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .processing import encoded_result, image_value
from .selection import RegionalOperation, selection_mask
from .skimage_regions import INSTALL


def _restoration_module():
    try:
        from skimage import restoration
    except ImportError as exc:
        raise RuntimeError(INSTALL) from exc
    return restoration


class RollingBall(Block):
    type_id, title = "skimage.rolling_ball", "Rolling-ball background subtraction"
    category = block_type = "Image processing"
    subtype = "Restoration"
    inputs = (
        Port("image"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (
        Port("image"),
        Port("background"),
        Port("valid_mask"),
        Port("preview"),
        Port("statistics", "data"),
    )
    process_inputs_readonly = parallel_safe = True
    defaults = {
        "kernel": "ball",
        "radius": 6.0,
        "kernel_height": 25,
        "kernel_width": 25,
        "kernel_intensity": 16.0,
        "foreground_polarity": "bright",
        "missing_pixels": "reject",
        "workers": 1,
    }
    parameter_choices = {
        "kernel": ("ball", "ellipsoid"),
        "foreground_polarity": ("bright", "dark"),
        "missing_pixels": ("reject", "propagate_nan"),
    }
    parameter_ranges = {
        "radius": NumericRange(1, 128),
        "kernel_height": NumericRange(3, 257, whole=True, odd=True),
        "kernel_width": NumericRange(3, 257, whole=True, odd=True),
        "kernel_intensity": NumericRange(1e-12, 1e12),
        "workers": NumericRange(1, 8, whole=True),
    }
    parameter_help = {
        "kernel": "A ball couples spatial radius to intensity height. An ellipsoid controls "
        "spatial size and peak intensity separately.",
        "radius": "Ball radius in pixels. Use a radius larger than the feature to retain. "
        "Image pixels multiplied by kernel sites must fit within 400 million.",
        "kernel_height": "Odd ellipsoid height in rows, used in ellipsoid mode.",
        "kernel_width": "Odd ellipsoid width in columns, used in ellipsoid mode.",
        "kernel_intensity": "Ellipsoid height in source intensity units. Tune separately "
        "for normalized float images and raw integer images.",
        "foreground_polarity": "Bright estimates a lower background. Dark estimates an upper "
        "background. Residual is always source minus background.",
        "missing_pixels": "Reject NaNs by default. Propagate NaN marks uncertain native "
        "neighborhoods invalid in the mask. Both modes reject infinities.",
        "workers": "Upper limit on native threads for one invocation.",
    }
    input_help = {
        "image": "2D grayscale or RGB/BGR(A) in uint8, uint16, int16, float32 or float64. "
        "Color uses luminance in original intensity units.",
        "mask": "Select output pixels. Full source neighborhoods estimate the background.",
        "region": "Select output pixels by rectangle, circle or polygon, intersected with mask.",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.preview_output = "preview"
        self.exposed_outputs.remove("preview")
        self.exposed_outputs.remove("statistics")

    def process(self, inputs):
        source = inputs["image"]
        p = self.parameters
        if (
            isinstance(source, DepthArray)
            or source.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64)
            or source.ndim not in (2, 3)
            or (source.ndim == 3 and source.shape[2] not in (3, 4))
        ):
            raise ValidationError("Use a grayscale or RGB/BGR(A) intensity image")
        rows, cols = source.shape[:2]
        if not 0 < rows * cols <= 2_100_000 or max(rows, cols) > 16384:
            raise ValidationError(
                "Rolling ball supports up to 2.1M pixels and 16384 pixels per axis"
            )
        radius = float(p["radius"])
        size = 2 * math.ceil(radius) + 1
        ellipsoid = p["kernel"] == "ellipsoid"
        kernel_shape = (
            (int(p["kernel_height"]), int(p["kernel_width"])) if ellipsoid else (size, size)
        )
        if rows * cols * math.prod(kernel_shape) > 400_000_000:
            raise ValidationError("Rolling-ball work budget exceeded. Reduce kernel or image size")
        selected = selection_mask(inputs, source)
        valid = np.ones((rows, cols), dtype=bool) if selected is None else selected != 0
        selected_pixels = int(np.count_nonzero(valid))
        if not selected_pixels:
            raise ValidationError("Rolling-ball selection is empty")

        values = np.asarray(source if source.ndim == 2 else source[..., :3], dtype=np.float64)
        if np.any(np.abs(values) > 1e12):
            raise ValidationError("Rolling-ball intensities must be within +/-1e12")
        if source.ndim == 3:
            encoding = image_format(source)
            if encoding not in ("rgb", "bgr", "rgba", "bgra"):
                raise ValidationError("Convert HSV/Lab to grayscale or extract a channel first")
            weights = (0.299, 0.587, 0.114) if encoding.startswith("rgb") else (0.114, 0.587, 0.299)
            values = np.einsum("ijk,k->ij", values, weights)
        finite = np.isfinite(values)
        nansafe = not finite.all()
        if nansafe and p["missing_pixels"] == "reject":
            raise ValidationError(
                "Image contains NaNs. Choose Propagate NaN to mark invalid results"
            )
        valid &= finite
        if not valid.any():
            raise ValidationError("Rolling-ball selection has no finite image samples")

        restoration = _restoration_module()
        kernel = (
            restoration.ellipsoid_kernel(kernel_shape, float(p["kernel_intensity"]))
            if ellipsoid
            else None
        )
        dark = p["foreground_polarity"] == "dark"
        background = restoration.rolling_ball(
            -values if dark else values,
            radius=radius,
            kernel=kernel,
            nansafe=nansafe,
            workers=int(p["workers"]),
        )
        if dark:
            background *= -1
        valid &= np.isfinite(background)
        valid_pixels = int(np.count_nonzero(valid))
        if not valid_pixels:
            raise ValidationError("Rolling-ball selection has no valid background estimates")
        residual = np.zeros_like(values)
        np.subtract(values, background, out=residual, where=valid)
        background[~valid] = 0
        low = float(np.min(residual, where=valid, initial=np.inf))
        high = float(np.max(residual, where=valid, initial=-np.inf))
        magnitude = max(abs(low), abs(high))
        preview = (
            np.rint(np.abs(residual) / magnitude * 255).astype(np.uint8)
            if magnitude
            else np.zeros_like(residual, dtype=np.uint8)
        )
        return Result(
            {
                "image": residual,
                "background": background,
                "valid_mask": valid.astype(np.uint8) * 255,
                "preview": preview,
                "statistics": {
                    "kernel_shape_yx": list(kernel_shape),
                    "foreground_polarity": p["foreground_polarity"],
                    "selected_pixels": selected_pixels,
                    "valid_pixels": valid_pixels,
                    "residual_range": [low, high],
                },
            },
            message=f"Rolling-ball background · {valid_pixels} valid pixels",
        )


class _DenoiseImage(RegionalOperation, Block):
    category = block_type = "Image processing"
    subtype = "Restoration"
    inputs = (
        Port("image"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
    )
    outputs = (Port("image"),)
    preview_safe = parallel_safe = True
    defaults = {"channel_axis": "auto", "output_depth": "preserve"}
    parameter_choices = {
        "channel_axis": ("auto", "none", "last"),
        "output_depth": ("preserve", "float64"),
    }
    parameter_help = {
        "channel_axis": "Auto detects the layout. None expects 2D grayscale. Last expects color "
        "channels on the final axis.",
        "output_depth": "Preserve the input dtype or return float64 in original intensity units.",
    }
    input_help = {
        "image": "Finite grayscale or RGB/BGR(A) in uint8, uint16, int16, float32 or float64. "
        "Alpha is copied. Integer samples are scaled by their dtype maximum inside the solver.",
        "mask": "Select pixels to replace. The solver uses the full image and keeps the original "
        "pixels outside the selection.",
        "region": "Select a rectangle, circle or polygon. Intersects a wired mask.",
    }

    def process(self, inputs):
        source = inputs["image"]
        rows, cols = source.shape[:2]
        if min(rows, cols) < 2 or max(rows, cols) > 16384 or rows * cols > 2_100_000:
            raise ValidationError(
                "Denoising needs at least 2×2 pixels and supports up to "
                "2.1M pixels and 16384 pixels per axis"
            )
        array = image_value(source)
        color = array.ndim == 3
        encoding = image_format(source)
        if color and encoding not in ("rgb", "bgr", "rgba", "bgra"):
            raise ValidationError("Convert HSV/Lab to grayscale or RGB/BGR before denoising")
        p = self.parameters
        if p["channel_axis"] not in ("auto", "last" if color else "none"):
            raise ValidationError("Channel axis disagrees with image layout", "channel_axis")
        samples = array[..., :3] if color else array
        self._validate_work(samples)
        limits = np.iinfo(array.dtype) if array.dtype.kind in "iu" else None
        if limits is None and np.any(np.abs(samples) > 1e6):
            raise ValidationError("Float denoising intensities must be within +/-1e6")
        scale = limits.max if limits is not None else 1
        image = samples.astype(np.float64)
        if limits is not None:
            image /= scale
        output = self._solve(image, scale, -1 if color else None, encoding)
        if limits is not None:
            output *= scale
        if not np.isfinite(output).all():
            raise ValidationError("Denoising did not produce finite results")
        if p["output_depth"] == "preserve":
            if limits is not None:
                output = np.clip(np.rint(output), limits.min, limits.max)
            output = output.astype(array.dtype, copy=False)
        if color and array.shape[2] == 4:
            output = np.concatenate((output, array[..., 3:]), axis=2)
        return encoded_result(output, source, message=f"Denoised {cols}×{rows} pixels")

    def _validate_work(self, samples):
        pass

    @abstractmethod
    def _solve(self, image, scale, channel_axis, encoding):
        raise NotImplementedError


class _TotalVariation(_DenoiseImage):
    defaults = {**_DenoiseImage.defaults, "iterations": 60}
    parameter_ranges = {
        "weight": NumericRange(1e-6, 1e4),
        "tolerance": NumericRange(1e-12, 1),
        "iterations": NumericRange(1, 200, whole=True),
    }
    parameter_help = {
        **_DenoiseImage.parameter_help,
        "iterations": "Maximum solver iterations. The image sample count multiplied by iterations "
        "must fit within 400 million.",
    }

    def _validate_work(self, samples):
        if samples.size * self.parameters["iterations"] > 400_000_000:
            raise ValidationError("TV denoising work exceeds the limit. Reduce image or iterations")

    def _solve(self, image, scale, channel_axis, encoding):
        p = self.parameters
        options = {
            "weight": float(p["weight"]),
            "eps": float(p["tolerance"]),
            "max_num_iter": int(p["iterations"]),
            "channel_axis": channel_axis,
        }
        return self._denoise(_restoration_module(), image, options)

    @abstractmethod
    def _denoise(self, restoration, image, options):
        raise NotImplementedError


class TVChambolle(_TotalVariation):
    type_id, title = "skimage.denoise_tv_chambolle", "TV denoise (Chambolle)"
    process_inputs_readonly = True
    defaults = {**_TotalVariation.defaults, "weight": 0.1, "tolerance": 2e-4}
    parameter_help = {
        **_TotalVariation.parameter_help,
        "weight": "Larger values smooth more. Uses scaled integer or original float samples.",
        "tolerance": "Stop when the energy change is smaller than this fraction of initial energy.",
    }

    def _denoise(self, restoration, image, options):
        return restoration.denoise_tv_chambolle(image, **options)


class TVBregman(_TotalVariation):
    type_id, title = "skimage.denoise_tv_bregman", "TV denoise (Bregman)"
    process_inputs_readonly = True
    defaults = {
        **_TotalVariation.defaults,
        "weight": 5.0,
        "tolerance": 1e-3,
        "variation": "isotropic",
    }
    parameter_choices = {
        **_TotalVariation.parameter_choices,
        "variation": ("isotropic", "anisotropic"),
    }
    parameter_help = {
        **_TotalVariation.parameter_help,
        "weight": "Smaller values smooth more. Uses scaled integer or original float samples.",
        "tolerance": "Stop when the solver's L2 change measure falls below this tolerance.",
        "variation": "Isotropic combines gradients by magnitude. Anisotropic penalizes each "
        "spatial direction separately.",
    }

    def _denoise(self, restoration, image, options):
        solve = restoration.denoise_tv_bregman
        settings = {**options, "isotropic": self.parameters["variation"] == "isotropic"}
        if settings["channel_axis"] is None:
            return solve(image, **settings)
        # scikit-image 0.26 reuses work buffers across channels, making this
        # native color path sensitive to channel order. Solve fresh per plane.
        settings["channel_axis"] = None
        output = np.empty_like(image)
        for channel in range(image.shape[-1]):
            output[..., channel] = solve(image[..., channel], **settings)
        return output


def _estimate_wavelet_sigma(image, wavelet, pywt):
    # Match scikit-image's finest diagonal-detail estimate. A flat plane or a
    # noise-free directional pattern can have no nonzero diagonal coefficients.
    detail = pywt.dwtn(image, wavelet)["dd"]
    nonzero = detail[detail != 0]
    return float(np.median(np.abs(nonzero)) / 0.6744897501960817) if nonzero.size else 0.0


class WaveletDenoise(_DenoiseImage):
    type_id, title = "skimage.denoise_wavelet", "Wavelet denoise"
    process_inputs_readonly = True
    defaults = {
        **_DenoiseImage.defaults,
        "method": "BayesShrink",
        "wavelet": "db2",
        "mode": "soft",
        "levels": 0,
        "sigma_mode": "estimate",
        "sigma": 0.05,
        "color_space": "channels",
    }
    parameter_choices = {
        **_DenoiseImage.parameter_choices,
        "method": ("BayesShrink", "VisuShrink"),
        "wavelet": ("haar", "db2", "db4", "db8", "sym2", "sym4", "sym8", "coif1", "coif3", "dmey"),
        "mode": ("soft", "hard"),
        "sigma_mode": ("estimate", "manual"),
        "color_space": ("channels", "YCbCr"),
    }
    parameter_ranges = {
        "levels": NumericRange(0, 12, whole=True),
        "sigma": NumericRange(1e-12, 1e6),
    }
    parameter_help = {
        **_DenoiseImage.parameter_help,
        "method": "BayesShrink adapts to detail bands. VisuShrink uses a universal threshold.",
        "wavelet": "Orthogonal discrete wavelet. Longer filters need larger images.",
        "mode": "Soft also shrinks retained coefficients. Hard preserves those above threshold.",
        "levels": "Zero chooses the native automatic level. Explicit levels must fit the image.",
        "sigma_mode": "Estimate from finest-scale diagonal detail or use a specified noise sigma.",
        "sigma": "Manual noise standard deviation in original input intensity units.",
        "color_space": "Denoise color channels directly or in YCbCr, then restore RGB/BGR order.",
    }

    def _wavelet_solver(self, image, scale, channel_axis, encoding):
        try:
            import pywt
        except ImportError as exc:
            raise RuntimeError(INSTALL) from exc
        restoration = _restoration_module()
        p = self.parameters
        wavelet = pywt.Wavelet(p["wavelet"])
        maximum = pywt.dwtn_max_level(image.shape[:2], wavelet)
        levels = int(p["levels"])
        if maximum < 1 or levels > maximum:
            raise ValidationError(
                "Wavelet levels do not fit this image. Choose a shorter "
                "wavelet, fewer levels, or a larger image",
                "wavelet",
                "levels",
            )
        ycbcr = p["color_space"] == "YCbCr"
        if ycbcr and channel_axis is None:
            raise ValidationError(
                "YCbCr wavelet denoising requires an RGB/BGR image", "color_space"
            )
        reverse = ycbcr and encoding.startswith("bgr")
        manual = p["sigma_mode"] == "manual"
        sigma = float(p["sigma"]) / scale if manual else None
        options = {
            "wavelet": wavelet.name,
            "wavelet_levels": levels or None,
            "mode": p["mode"],
            "method": p["method"],
            "channel_axis": channel_axis,
            "convert2ycbcr": ycbcr,
        }
        if ycbcr and not manual:
            from skimage.color import rgb2ycbcr

        def denoise(samples):
            if reverse:
                samples = samples[..., ::-1]
            current_sigma = sigma
            if not manual and channel_axis is None:
                current_sigma = _estimate_wavelet_sigma(samples, wavelet, pywt)
                if current_sigma == 0:
                    return samples.copy()
            elif not manual and ycbcr:
                encoded = rgb2ycbcr(samples)
                current_sigma = []
                for plane in np.moveaxis(encoded, -1, 0):
                    width = float(np.ptp(plane))
                    estimate = (
                        _estimate_wavelet_sigma((plane - plane.min()) / width, wavelet, pywt)
                        if width
                        else 0.0
                    )
                    current_sigma.append(max(estimate, np.finfo(float).eps) * width)
            elif not manual:
                current_sigma = [
                    max(_estimate_wavelet_sigma(plane, wavelet, pywt), np.finfo(float).eps)
                    for plane in np.moveaxis(samples, -1, 0)
                ]
            output = restoration.denoise_wavelet(
                samples, sigma=current_sigma, rescale_sigma=manual, **options
            )
            return output[..., ::-1] if reverse else output

        return denoise

    def _solve(self, image, scale, channel_axis, encoding):
        return self._wavelet_solver(image, scale, channel_axis, encoding)(image)


class CycleSpin(WaveletDenoise):
    type_id, title = "skimage.cycle_spin", "Cycle-spin denoise"
    process_inputs_readonly = True
    preview_safe = False
    defaults = {
        **WaveletDenoise.defaults,
        "denoiser": "wavelet",
        "shift_y": 1,
        "shift_x": 1,
        "step_y": 1,
        "step_x": 1,
        "workers": 1,
        "tv_weight": 0.1,
        "tv_tolerance": 2e-4,
        "tv_iterations": 30,
    }
    parameter_choices = {
        **WaveletDenoise.parameter_choices,
        "denoiser": ("wavelet", "tv_chambolle"),
    }
    parameter_ranges = {
        **WaveletDenoise.parameter_ranges,
        "shift_y": NumericRange(0, 15, whole=True),
        "shift_x": NumericRange(0, 15, whole=True),
        "step_y": NumericRange(1, 16, whole=True),
        "step_x": NumericRange(1, 16, whole=True),
        "workers": NumericRange(1, 4, whole=True),
        "tv_weight": _TotalVariation.parameter_ranges["weight"],
        "tv_tolerance": _TotalVariation.parameter_ranges["tolerance"],
        "tv_iterations": _TotalVariation.parameter_ranges["iterations"],
    }
    parameter_help = {
        **WaveletDenoise.parameter_help,
        "denoiser": "Wavelet uses the wavelet settings. TV Chambolle uses the TV settings.",
        "shift_y": "Maximum circular row shift. Zero disables row shifting.",
        "shift_x": "Maximum circular column shift. Zero disables column shifting.",
        "step_y": "Pixel step between row shifts.",
        "step_x": "Pixel step between column shifts.",
        "workers": "Maximum concurrent shifts. Use one for the native serial implementation.",
        "tv_weight": TVChambolle.parameter_help["weight"],
        "tv_tolerance": TVChambolle.parameter_help["tolerance"],
        "tv_iterations": "Maximum Chambolle iterations per shift.",
    }

    def _validate_work(self, samples):
        p = self.parameters
        rows, cols = samples.shape[:2]
        if p["shift_y"] >= rows or p["shift_x"] >= cols:
            raise ValidationError(
                "Cycle-spin shifts must be smaller than the image axes", "shift_y", "shift_x"
            )
        count = (p["shift_y"] // p["step_y"] + 1) * (p["shift_x"] // p["step_x"] + 1)
        work = count * samples.size
        if count > 25 or work > 25_000_000:
            raise ValidationError("Cycle-spin work exceeds the limit. Reduce shifts or image size")
        if min(count, p["workers"]) * samples.size > 8_000_000:
            raise ValidationError(
                "Cycle-spin workspace exceeds the limit. Reduce workers or image size"
            )
        if p["denoiser"] == "tv_chambolle" and work * p["tv_iterations"] > 400_000_000:
            raise ValidationError(
                "Cycle-spin TV work exceeds the limit. Reduce shifts or iterations"
            )

    def _solve(self, image, scale, channel_axis, encoding):
        p = self.parameters
        restoration = _restoration_module()
        if p["denoiser"] == "wavelet":
            solve = self._wavelet_solver(image, scale, channel_axis, encoding)
        else:
            solve = partial(
                restoration.denoise_tv_chambolle,
                weight=float(p["tv_weight"]),
                eps=float(p["tv_tolerance"]),
                max_num_iter=int(p["tv_iterations"]),
                channel_axis=channel_axis,
            )

        def checked_solve(shifted):
            if self._cancelled():
                raise InterruptedError("Cycle-spin denoising cancelled")
            return solve(shifted)

        maximum = (int(p["shift_y"]), int(p["shift_x"]))
        steps = (int(p["step_y"]), int(p["step_x"]))
        workers = int(p["workers"])
        if workers == 1:
            return restoration.cycle_spin(
                image,
                func=checked_solve,
                max_shifts=maximum,
                shift_steps=steps,
                workers=1,
                channel_axis=channel_axis,
            )

        # Keep both thread count and outstanding image results bounded, without
        # changing a Dask scheduler shared by the rest of the application.
        axes = (0, 1)
        shifts = list(product(*(range(0, end + 1, step) for end, step in zip(maximum, steps))))

        def shifted_result(shift):
            shifted = np.roll(image, shift, axis=axes)
            return np.roll(checked_solve(shifted), tuple(-value for value in shift), axis=axes)

        total = np.zeros_like(image)
        with ThreadPoolExecutor(max_workers=min(workers, len(shifts))) as executor:
            for batch in batched(shifts, workers):
                for output in executor.map(shifted_result, batch):
                    total += output
        total /= len(shifts)
        return total
