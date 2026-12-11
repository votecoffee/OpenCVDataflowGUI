"""Optional ABI for immutable, native Lucas–Kanade image and derivative pyramids."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path
from weakref import finalize

import cv2
import numpy as np

BRIDGE_ENV = "OPENCV_DATAFLOW_LK_BRIDGE"


def padded_bytes(shape, window, level):
    """Size of padded uint8 images plus two int16 derivatives per pixel."""
    height, width = shape[:2]
    total = 0
    for _ in range(level + 1):
        total += (height + 2 * window) * (width + 2 * window) * 5
        height, width = (height + 1) // 2, (width + 1) // 2
        if min(height, width) <= window:
            break
    return total


def _bind(library, name, result, *arguments):
    function = getattr(library, f"ocvdf_lk_{name}")
    function.restype = result
    function.argtypes = list(arguments)
    return function


@lru_cache(maxsize=1)
def _load(path):
    if not path or not Path(path).is_absolute() or not Path(path).is_file():
        raise ValueError(f"Set {BRIDGE_ENV} to the absolute path of the native LK bridge")
    try:
        library = ctypes.CDLL(path)
        abi = _bind(library, "abi", ctypes.c_int)
        version = _bind(library, "opencv_version", ctypes.c_char_p)
        if abi() != 1 or version() != cv2.__version__.encode("ascii"):
            raise ValueError("Native LK bridge ABI or OpenCV version does not match")
        pointer = ctypes.c_void_p
        integer = ctypes.c_int
        real = ctypes.c_double
        build = _bind(library, "build", pointer, pointer, integer, integer, integer, integer)
        track = _bind(
            library, "track", integer, pointer, pointer, pointer, integer,
            pointer, pointer, pointer, integer, real, real, integer,
        )
        release = _bind(library, "release", None, pointer)
        error = _bind(library, "error", ctypes.c_char_p)
    except (AttributeError, OSError) as exc:
        raise ValueError(
            f"Could not load the native LK bridge and its OpenCV dependencies: {exc}"
        ) from exc
    return build, track, release, error


class Pyramid:
    """Share a read-only allocation across temporal graph snapshots."""

    def __init__(self, image, window, level, path):
        self._api = _load(path)
        build, _, release, error = self._api
        pixels = np.ascontiguousarray(image, dtype=np.uint8)
        rows, cols = pixels.shape
        self.nbytes = padded_bytes(pixels.shape, window, level)
        self._handle = build(pixels.ctypes.data, rows, cols, window, level)
        if not self._handle:
            raise ValueError(error().decode(errors="replace"))
        finalize(self, release, self._handle)

    def __deepcopy__(self, memo):
        return self

    def track(self, current, points, criteria, flags, min_eigenvalue):
        if self._api is not current._api:
            raise ValueError("Native LK pyramids belong to different bridges")
        _, track, _, error = self._api
        points = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 1, 2)
        count = len(points)
        found = np.empty_like(points)
        valid = np.empty((count, 1), dtype=np.uint8)
        errors = np.zeros((count, 1), dtype=np.float32)
        _, iterations, epsilon = criteria
        if not track(
            self._handle, current._handle, points.ctypes.data, count, found.ctypes.data,
            valid.ctypes.data, errors.ctypes.data, iterations, epsilon, min_eigenvalue, flags,
        ):
            raise ValueError(error().decode(errors="replace"))
        return found, valid, errors


def bridge_path():
    return os.environ.get(BRIDGE_ENV, "")


def prepare_bridge():
    """Resolve and load before the sequence starts measuring frame gaps."""
    path = bridge_path()
    _load(path)
    return path
