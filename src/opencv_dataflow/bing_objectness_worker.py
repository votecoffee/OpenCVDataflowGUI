"""Private OpenCV worker. Native report files stay inside its temporary directory."""

import sys

import cv2
import numpy as np


def main():
    cv2.setNumThreads(1)
    image = np.load("image.npy", allow_pickle=False)
    detector = cv2.saliency.ObjectnessBING_create()
    detector.setTrainingPath("model")
    detector.setBBResDir("native")
    detector.setNSS(int(sys.argv[1]))
    ok, boxes = detector.computeSaliency(image)
    if not ok:
        raise ValueError("OpenCV did not compute BING objectness")
    scores = np.asarray(detector.getobjectnessValues(), dtype=np.float32)
    if boxes is None and scores.size == 0:
        boxes = np.empty((0, 4), dtype=np.int32)
    if boxes.ndim == 3 and boxes.shape[1:] == (1, 4):
        boxes = boxes[:, 0, :]
    np.savez("proposals.npz", boxes=boxes, scores=scores)


if __name__ == "__main__":
    main()
