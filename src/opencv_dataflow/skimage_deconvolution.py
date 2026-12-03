"""Bounded scikit-image deconvolution with the shared centered PSF contract."""

from abc import abstractmethod
from math import prod

import numpy as np

from .core import Block, Port, Result
from .deblur import _PointSpread
from .images import ImageArray, image_format
from .parameter_validation import NumericRange, ValidationError
from .processing import image_value
from .selection import RegionalOperation
from .skimage_restoration import _restoration_module

PSF = Port("psf", "data", required=False, required_when_connected=True)
REGULARIZER = Port("regularizer", "data", required=False, required_when_connected=True)


class _Deconvolve(_PointSpread, RegionalOperation, Block):
    category = block_type = "Image processing"
    subtype = "Restoration"
    inputs = (
        Port("image"),
        Port("mask", required=False, required_when_connected=True),
        Port("region", "data", required=False, required_when_connected=True),
        PSF,
    )
    outputs = (Port("image"), Port("psf", "data"))
    parallel_safe = preview_safe = True
    defaults = {**_PointSpread.psf_defaults, "clip": False, "output_depth": "preserve"}
    parameter_choices = {
        **_PointSpread.psf_choices,
        "output_depth": ("preserve", "float64"),
    }
    parameter_ranges = _PointSpread.psf_ranges
    parameter_help = {
        **_PointSpread.psf_help,
        "clip": "Clip the solver output to [-1, 1] in internal units. Integers are scaled "
        "by their dtype maximum. Floating input uses its original scale.",
        "output_depth": "Preserve input pixel depth or return float64 in original intensity units.",
    }
    input_help = {
        "image": "Grayscale or RGB/BGR(A) image. Color planes are deconvolved independently.",
        "mask": "Replace selected pixels after restoration using the full source image.",
        "region": "Select pixels to replace and intersect with a wired mask.",
        "psf": "An optional odd-sized, centered nonnegative kernel. Overrides the configured PSF.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if type(p["clip"]) is not bool:
            raise ValidationError("Clip must be on or off", "clip")

    def process(self, inputs):
        source = inputs["image"]
        rows, cols = source.shape[:2]
        if min(rows, cols) < 3 or max(rows, cols) > 16384 or rows * cols > 2_100_000:
            raise ValidationError("Deconvolution requires at least 3×3 and at most 2.1M pixels")
        array = image_value(source)
        encoding = image_format(source)
        if array.ndim == 3 and encoding not in ("rgb", "bgr", "rgba", "bgra"):
            raise ValidationError("Convert HSV/Lab to grayscale or RGB/BGR before deconvolution")
        kernel = self.point_spread(inputs)
        if kernel.shape[0] > rows or kernel.shape[1] > cols:
            raise ValidationError("The PSF must fit inside the image", "custom_psf")
        planes = [array] if array.ndim == 2 else [array[..., index] for index in range(3)]
        limits = np.iinfo(array.dtype) if array.dtype.kind in "iu" else None
        scale = float(limits.max) if limits is not None else 1.0
        solve = self._solver(_restoration_module(), inputs, kernel, len(planes), scale)
        restored, diagnostics = [], []
        for index, plane in enumerate(planes):
            if self._cancelled():
                raise InterruptedError("Deconvolution cancelled")
            if limits is None and np.max(np.abs(plane)) > 1e6:
                raise ValidationError("Float deconvolution intensities must be within +/-1e6")
            result, chain = solve(plane.astype(np.float64) / scale, index)
            result *= scale
            if not np.isfinite(result).all():
                raise ValidationError("Deconvolution did not produce finite samples")
            restored.append(result)
            diagnostics.append(chain)
        if array.ndim == 3 and array.shape[2] == 4:
            restored.append(array[..., 3])
        output = restored[0] if array.ndim == 2 else np.stack(restored, axis=-1)
        if self.parameters["output_depth"] == "preserve":
            if limits is not None:
                output = np.rint(output).clip(limits.min, limits.max)
            output = output.astype(array.dtype, copy=False)
            if not np.isfinite(output).all():
                raise ValidationError("Restored samples exceed the requested depth")
        outputs = {"image": ImageArray(output, encoding), "psf": kernel.tolist()}
        payloads = {"psf": {}}
        if diagnostics[0] is not None:
            channels = "gray" if len(planes) == 1 else encoding[:3]
            names = ("gray",) if channels == "gray" else tuple(channels)
            outputs["chains"] = dict(zip(names, diagnostics, strict=True))
            payloads["chains"] = {}
        return Result(outputs, payloads=payloads, message=f"Restored {cols}×{rows} pixels")

    @abstractmethod
    def _solver(self, restoration, inputs, kernel, channels, scale):
        raise NotImplementedError


class RichardsonLucy(_Deconvolve):
    type_id, title = "skimage.richardson_lucy", "Richardson–Lucy deconvolution"
    process_inputs_readonly = True
    defaults = {**_Deconvolve.defaults, "iterations": 20, "filter_epsilon": 0.0}
    parameter_ranges = {
        **_Deconvolve.parameter_ranges,
        "iterations": NumericRange(1, 200, whole=True),
        "filter_epsilon": NumericRange(0, 1e6),
    }
    parameter_help = {
        **_Deconvolve.parameter_help,
        "iterations": "More iterations can restore detail and amplify noise or ringing.",
        "filter_epsilon": "Zero disables the optional floor. Otherwise projected samples below "
        "this value in original intensity units contribute zero to the update.",
    }

    def _solver(self, restoration, inputs, kernel, channels, scale):
        p = self.parameters
        iterations = int(p["iterations"])
        extended = np.array(inputs["image"].shape[:2]) + np.array(kernel.shape) - 1
        if prod(extended) * channels * iterations > 120_000_000:
            raise ValidationError(
                "Richardson–Lucy work exceeds the limit. Reduce iterations or size"
            )
        epsilon = float(p["filter_epsilon"]) / scale or None

        def solve(plane, index):
            if np.min(plane) < 0:
                raise ValidationError("Richardson–Lucy requires nonnegative image intensities")
            output = restoration.richardson_lucy(
                plane, kernel, num_iter=iterations, clip=p["clip"], filter_epsilon=epsilon
            )
            return output, None

        return solve


class _WienerHunt(_Deconvolve):
    inputs = (*_Deconvolve.inputs, REGULARIZER)
    defaults = {
        **_Deconvolve.defaults,
        "regularizer_mode": "laplacian",
        "custom_regularizer": [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
    }
    parameter_choices = {
        **_Deconvolve.parameter_choices,
        "regularizer_mode": ("laplacian", "identity", "custom"),
    }
    parameter_help = {
        **_Deconvolve.parameter_help,
        "regularizer_mode": "Laplacian penalizes spatial variation. Identity penalizes the "
        "solution magnitude. A wired regularizer overrides the selected mode.",
        "custom_regularizer": "Centered, odd-sized signed spatial operator. Its scale determines "
        "the strength of its penalty.",
    }
    input_help = {
        **_Deconvolve.input_help,
        "regularizer": "Optional centered signed spatial kernel. Overrides regularizer mode.",
    }

    def _frequency_inputs(self, inputs, kernel):
        shape = inputs["image"].shape[:2]
        if kernel.shape == (shape[0], shape[1] // 2 + 1):
            # Native Wiener infers a transfer function from this shape. Center
            # the spatial PSF on the full grid to keep the convolution phase.
            left = shape[1] // 2 - kernel.shape[1] // 2
            kernel = np.pad(kernel, ((0, 0), (left, shape[1] - kernel.shape[1] - left)))
        p = self.parameters
        if "regularizer" not in inputs and p["regularizer_mode"] != "custom":
            regularizer = None if p["regularizer_mode"] == "laplacian" else np.ones((1, 1))
            return kernel, regularizer
        message = "Regularizer must be a nonzero, finite odd-sized spatial matrix fitting the image"
        try:
            table = np.asarray(inputs.get("regularizer", p["custom_regularizer"]))
            if np.iscomplexobj(table):
                raise ValueError(message)
            matrix = table.astype(np.float64, copy=False)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValidationError(message, "custom_regularizer") from exc
        if (
            matrix.ndim != 2
            or any(n % 2 == 0 or n > min(limit, 127) for n, limit in zip(matrix.shape, shape))
            or not np.isfinite(matrix).all()
            or not np.any(matrix)
            or np.max(np.abs(matrix)) > 1e6
        ):
            raise ValidationError(message, "custom_regularizer")
        from skimage.restoration.uft import ir2tf

        # Both solvers use |R|². Pass the magnitude as a complex transfer
        # function so native conversion to real retains an asymmetric prior.
        regularizer = np.abs(ir2tf(matrix, shape)).astype(np.complex128)
        return kernel, regularizer


class WienerHunt(_WienerHunt):
    type_id, title = "skimage.wiener", "Wiener–Hunt deconvolution"
    process_inputs_readonly = True
    defaults = {**_WienerHunt.defaults, "balance": 0.05}
    parameter_ranges = {**_WienerHunt.parameter_ranges, "balance": NumericRange(1e-12, 1e6)}
    parameter_help = {
        **_WienerHunt.parameter_help,
        "balance": "Higher values weight the regularizer more strongly relative to the data.",
    }

    def _solver(self, restoration, inputs, kernel, channels, scale):
        kernel, reg = self._frequency_inputs(inputs, kernel)
        p = self.parameters

        def solve(plane, index):
            with np.errstate(divide="ignore", invalid="ignore"):
                output = restoration.wiener(
                    plane, kernel, float(p["balance"]), reg=reg, clip=p["clip"]
                )
            return output, None

        return solve


class UnsupervisedWiener(_WienerHunt):
    type_id, title = "skimage.unsupervised_wiener", "Unsupervised Wiener–Hunt"
    process_inputs_readonly = True
    outputs = (*_WienerHunt.outputs, Port("chains", "data"))
    defaults = {
        **_WienerHunt.defaults,
        "tolerance": 1e-4,
        "burnin": 15,
        "minimum_iterations": 30,
        "maximum_iterations": 100,
        "seed": 0,
    }
    parameter_ranges = {
        **_WienerHunt.parameter_ranges,
        "tolerance": NumericRange(1e-12, 1),
        "burnin": NumericRange(0, 297, whole=True),
        "minimum_iterations": NumericRange(1, 300, whole=True),
        "maximum_iterations": NumericRange(3, 300, whole=True),
        "seed": NumericRange(0, 2**32 - 1, whole=True),
    }
    parameter_help = {
        **_WienerHunt.parameter_help,
        "tolerance": "Relative change in estimated posterior mean required to stop.",
        "burnin": "Initial sampler iterations excluded from the posterior estimate.",
        "minimum_iterations": "Delay the convergence check until after the requested iteration.",
        "maximum_iterations": "Hard limit on Gibbs sampling iterations.",
        "seed": "Reproducible RNG seed. Each stored color plane uses a separate stream.",
    }

    def validate_parameters(self, parameters=None):
        super().validate_parameters(parameters)
        p = self.parameters if parameters is None else parameters
        if p["minimum_iterations"] > p["maximum_iterations"]:
            raise ValidationError(
                "Minimum iterations exceed maximum", "minimum_iterations", "maximum_iterations"
            )
        if p["burnin"] + 3 > p["maximum_iterations"]:
            raise ValidationError(
                "Maximum iterations must exceed burn-in by at least three",
                "burnin",
                "maximum_iterations",
            )

    def _solver(self, restoration, inputs, kernel, channels, scale):
        p = self.parameters
        iterations = int(p["maximum_iterations"])
        if prod(inputs["image"].shape[:2]) * channels * iterations > 80_000_000:
            raise ValidationError(
                "Wiener sampling work exceeds the limit. Reduce iterations or size"
            )
        kernel, regularizer = self._frequency_inputs(inputs, kernel)

        def check_cancel(sample):
            if self._cancelled():
                raise InterruptedError("Wiener sampling cancelled")

        options = {
            "threshold": float(p["tolerance"]),
            "burnin": int(p["burnin"]),
            "min_num_iter": int(p["minimum_iterations"]),
            "max_num_iter": iterations,
            "callback": check_cancel,
        }

        def solve(plane, index):
            seed = int(p["seed"]) + index
            output, chains = restoration.unsupervised_wiener(
                plane, kernel, reg=regularizer, user_params=options, clip=p["clip"], rng=seed
            )
            noise = np.asarray(chains["noise"], dtype=np.float64)
            prior = np.asarray(chains["prior"], dtype=np.float64)
            if not np.isfinite(noise).all() or not np.isfinite(prior).all():
                raise ValidationError("Wiener sampling produced nonfinite precision estimates")
            return output, {
                "noise_precision": noise.tolist(),
                "prior_precision": prior.tolist(),
                "iterations": noise.size - 1,
                "seed": seed,
            }

        return solve
