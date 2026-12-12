"""Private, isolated OpenCV SWT entry point."""

import sys

import cv2
import numpy as np


def main():
    polarities, maximum = sys.argv[1].split(","), int(sys.argv[2])
    patch = np.load("image.npy", allow_pickle=False)
    cv2.setNumThreads(1)
    outputs = {}
    for polarity in polarities:
        components, _, regions = cv2.text.detectTextSWT(patch, polarity == "dark")
        for key, rows in (("components", components), ("regions", regions)):
            if rows is not None and len(rows) > maximum:
                raise ValueError("Too many native text boxes. Reduce the working region.")
            outputs[f"{polarity}_{key}"] = (
                np.empty((0, 4), np.int32)
                if rows is None
                else np.asarray(rows, dtype=np.int32).reshape(-1, 4)
            )
    np.savez("result.npz", **outputs)


if __name__ == "__main__":
    main()
