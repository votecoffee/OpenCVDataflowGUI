"""Private child entry point for the native ScanSegment algorithm."""

import json
import math
import sys
from time import perf_counter

import cv2
import numpy as np


def main():
    settings = json.loads(sys.argv[1])
    image = np.load("image.npy", allow_pickle=False)
    height, width = image.shape[:2]
    target_count = int(settings["target_count"])
    slices = int(settings["slices"])
    if slices > 0:
        cv2.setNumThreads(slices)
    threads = slices if slices > 0 else cv2.getNumThreads()
    short = math.isqrt(threads)
    long = threads // short
    columns, rows = (long, short) if width > height else (short, long)
    if width // columns < 3 or height // rows < 3:
        raise ValueError("ScanSegment tiles need at least 3 × 3 pixels. Reduce slices.")
    cluster_size = math.ceil(1.1 * width * height / target_count)
    if (cluster_size + 1) * columns * rows * 16 > 256 * 1024**2:
        raise ValueError(
            "ScanSegment cluster workspace exceeds 256 MiB. Increase target count or reduce slices."
        )

    started = perf_counter()
    segmenter = cv2.ximgproc.createScanSegment(
        width,
        height,
        target_count,
        slices,
        settings["merge_small"],
    )
    # Iterate applies an in-place median filter. This Lab raster belongs to the worker.
    segmenter.iterate(image)
    labels = segmenter.getLabels()
    boundaries = segmenter.getLabelContourMask(thick_line=settings["thick_boundaries"])
    elapsed = (perf_counter() - started) * 1000
    np.savez(
        "result.npz",
        labels=labels,
        boundaries=boundaries,
        native_count=np.int64(segmenter.getNumberOfSuperpixels()),
        native_ms=np.float64(elapsed),
    )


if __name__ == "__main__":
    main()
