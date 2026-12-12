# Sources

The word plate and reference bounds are original synthetic fixtures
covered by the repository license. The generator renders the labels,
calculates the reference bounds, and writes the saved projects.

`assets/OCRHMM_knn_model_data.xml.gz` is redistributed unchanged from the
OpenCV contrib text samples at commit
`755e50675d97db9b7d449d8bd6b09888646f6c6e`, tagged 5.0.0.
The source repository distributes this model under the
[Apache License 2.0](assets/LICENSE-APACHE-2.0.txt).
[OpenCV source model](https://github.com/opencv/opencv_contrib/blob/755e50675d97db9b7d449d8bd6b09888646f6c6e/modules/text/samples/OCRHMM_knn_model_data.xml.gz)

The model SHA-256 is
`bb23f7b84917963ae7e5133edf4ae2f6d9b3d1aa50a94c622ed6885bf058c290`.
The graphs generate their transition matrices from the saved lexicon and
smoothing setting. The pinned classifier and transition hashes are
checked before recognition.
