"""Private native HMM process. OpenCV's masked binding prints path scores."""

import json
import sys

import cv2
import numpy as np


def main():
    model, alphabet = sys.argv[1:]
    cv2.setNumThreads(1)
    api = cv2.text
    classifier = api.loadOCRHMMClassifierNM(model)
    transitions = np.load("transitions.npy", allow_pickle=False)
    with np.load("masks.npz", allow_pickle=False) as masks:
        for index, key in enumerate(masks.files):
            image = masks[key]
            emission = np.eye(len(alphabet), dtype=np.float64)
            decoder = api.OCRHMMDecoder_create(classifier, alphabet, transitions.copy(), emission)
            text = decoder.run(image, image, 0, api.OCR_LEVEL_WORD)
            print("DATAFLOW_HMM_READ=" + json.dumps({"index": index, "text": text}), flush=True)


if __name__ == "__main__":
    main()
