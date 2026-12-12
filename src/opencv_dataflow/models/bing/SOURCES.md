# OpenCV BING training files

The nine gzip files are byte-for-byte copies of the MAXBGR, HSV and
intensity models from OpenCV Contrib 5.0.0, commit
`755e50675d97db9b7d449d8bd6b09888646f6c6e`. The OpenCV Contrib
[repository license](https://github.com/opencv/opencv_contrib/blob/755e50675d97db9b7d449d8bd6b09888646f6c6e/LICENSE)
is included alongside the files.
[Upstream model directory](https://github.com/opencv/opencv_contrib/tree/755e50675d97db9b7d449d8bd6b09888646f6c6e/modules/saliency/samples/ObjectnessTrainedModel)

The block checks the SHA-256 of each file before staging it for the
isolated worker. The pins are defined in
[`bing_objectness.py`](../../bing_objectness.py).
