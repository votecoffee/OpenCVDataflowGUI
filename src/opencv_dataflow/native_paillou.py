"""Optional bridge for the two C++ Paillou gradient bindings."""

import ctypes
import math
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .parameter_validation import ValidationError

BRIDGE_ENV = "OPENCV_DATAFLOW_PAILLOU_BRIDGE"
MAX_PADDED_PIXELS = 4_194_304


def _bind(library, name, result, *arguments):
    function = getattr(library, f"ocvdf_paillou_{name}")
    function.restype = result
    function.argtypes = list(arguments)
    return function


@lru_cache(maxsize=1)
def _load(path):
    if not path or not Path(path).is_absolute() or not Path(path).is_file():
        raise ValidationError(
            f"Set {BRIDGE_ENV} to the absolute path of the native Paillou bridge", "backend"
        )
    try:
        library = ctypes.CDLL(path)
        abi = _bind(library, "abi", ctypes.c_int)
        version = _bind(library, "opencv_version", ctypes.c_char_p)
        if abi() != 1 or version() != cv2.__version__.encode("ascii"):
            raise ValidationError("Native Paillou bridge ABI or OpenCV version differs", "backend")
        pointer, integer, real = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
        run = _bind(
            library, "run", integer, pointer, pointer, pointer,
            integer, integer, integer, real, real,
        )
        error = _bind(library, "error", ctypes.c_char_p)
    except (AttributeError, OSError) as exc:
        raise ValidationError(
            f"Could not load the native Paillou bridge and its OpenCV dependencies: {exc}",
            "backend",
        ) from exc
    return run, error


def _native_axes(padded, alpha, omega):
    api = getattr(cv2, "ximgproc", None)
    dx = getattr(api, "GradientPaillouX", None)
    dy = getattr(api, "GradientPaillouY", None)
    if dx is not None and dy is not None:
        return dx(padded, alpha, omega), dy(padded, alpha, omega)
    run, error = _load(os.environ.get(BRIDGE_ENV, ""))
    horizontal, vertical = np.empty_like(padded), np.empty_like(padded)
    rows, cols = padded.shape[:2]
    channels = 1 if padded.ndim == 2 else padded.shape[2]
    if not run(
        padded.ctypes.data, horizontal.ctypes.data, vertical.ctypes.data,
        rows, cols, channels, alpha, omega,
    ):
        detail = error().decode(errors="replace")
        raise ValidationError(f"Native Paillou failed: {detail}", "backend")
    return horizontal, vertical


def gradients(signal, alpha, omega):
    """Apply the native recurrences with constant continuation and rising-edge polarity."""
    height, width = signal.shape[:2]
    # The slow real pole controls how long native initialization remains visible.
    halo = max(2, math.ceil(20 / (alpha - omega)))
    if (height + 2 * halo) * (width + 2 * halo) > MAX_PADDED_PIXELS:
        raise ValidationError(
            "OpenCV Paillou padded workspace exceeds 4,194,304 pixels. "
            "Choose SciPy, crop, or increase the difference between Alpha and Omega.",
            "backend",
            "alpha",
            "omega",
        )
    padded = cv2.copyMakeBorder(
        np.ascontiguousarray(signal, dtype=np.float32),
        halo, halo, halo, halo, cv2.BORDER_REPLICATE,
    )
    horizontal, vertical = _native_axes(padded, alpha, omega)
    if horizontal.shape != padded.shape or vertical.shape != padded.shape:
        raise ValidationError("Native Paillou returned incorrect gradient dimensions", "backend")
    roi = np.s_[halo : halo + height, halo : halo + width]
    return -horizontal[roi], -vertical[roi]
