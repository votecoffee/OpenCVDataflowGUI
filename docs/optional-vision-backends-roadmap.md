# Optional vision backend roadmap

These five planned integrations extend the existing OCR, barcode, fiducial,
texture, and inference workflows. Qualify native runtimes on Windows x64 with
the project's Python 3.14 and NumPy environment. Load optional packages at
execution time, preserve existing project defaults, and report the backend and
version used in run receipts. Track these milestones independently of
[OpenCV coverage](vision-coverage-checklist.md) and
[scikit-image coverage](scikit-image-roadmap.md).

| ID | Backend | First deliverable |
| --- | --- | --- |
| VB-01 | `pytesseract` | Add an optional OCR adapter with word data, language discovery, and orientation/script detection. |
| VB-02 | `pyzbar` | Add a ZBar-backed alternative for QR and linear barcode decoding. |
| VB-03 | `pupil-apriltags` | Add native AprilTag detection and calibrated pose estimation. |
| VB-04 | `mahotas` | Add Zernike and parameter-free threshold adjacency statistics, then evaluate complementary Haralick and LBP modes. |
| VB-05 | `insightface` | Qualify local face detection, alignment, and pairwise comparison with explicitly licensed models. |

Start with OCR, barcode decoding, and fiducials. They can reuse existing result
contracts and fixtures. Each milestone needs a runnable project using the
registered blocks, a headless reference check, and contained errors for
unavailable runtimes. Use original fixtures or assets with documented reuse
rights.

## VB-01 — pytesseract

Reuse the crop, selection, word, confidence, and source-grid overlay contracts
from `cv.tesseract_ocr`. The current block invokes the Tesseract executable
directly. Add a selectable wrapper for `image_to_data`, language discovery,
and optional `image_to_osd` for orientation and script. Keep the external
executable and traineddata configuration visible. Isolate executable selection
and enforce a deadline so parallel OCR blocks can use independent settings.
Compare both adapters on the same executable and language data, including
rotated text, multiple languages, missing data, timeouts, and crop-to-image
coordinate mapping. [pytesseract documentation](https://github.com/madmaze/pytesseract)
· [Existing OCR workflow](ocr.md)

## VB-02 — pyzbar

Reuse the `codes` output and result graphics from the OpenCV and ZXing readers.
Expose ZBar's supported symbologies, preserve raw bytes and reported type, and
publish text, source-grid polygons, and orientation when the native library
returns it. Record the ZBar quality value as a backend-specific ranking field.
Qualify the actual Windows DLL and its dependencies. Upstream documents that
the DLLs bundled with its wheels can omit orientation. Review the native ZBar
LGPL terms separately from the MIT-licensed Python wrapper before bundling a
runtime. Compare QR, Code 128, UPC/EAN, binary payloads, and rotated or cropped
symbols with known truth and the existing [barcode readers](barcode-reading.md).
[pyzbar runtime, outputs, and licensing](https://github.com/NaturalHistoryMuseum/pyzbar/blob/master/README.rst)

## VB-03 — pupil-apriltags

Add an AprilTag 3 backend alongside `inspect.aruco_markers` and
`3d.aruco_pose`. Expose families, thread count, quad decimation and smoothing,
edge refinement, and decode sharpening. Emit tag ID, family, corners, center,
homography, Hamming distance, and decision margin. Pose uses a rectified image,
matching camera intrinsics, and a measured tag size in meters. Validate corner
ordering and tag-to-camera transform direction with rendered scenes, known
poses, multiple tags, and small or tilted tags. Qualify native library loading
and detector cleanup on the supported runtime.
[pupil-apriltags API](https://pupil-apriltags.readthedocs.io/en/stable/api.html)
· [AprilTag size convention](https://github.com/AprilRobotics/apriltag#pose-estimation)

## VB-04 — mahotas

Start with `zernike_moments` for shape descriptors and `pftas` for texture.
Evaluate `haralick` and `lbp` against the app's existing co-occurrence and
LBP blocks. Expose quantization, direction aggregation, radius, degree, or
other applicable parameters. Record descriptor names and ordering so feature
vectors remain comparable. Qualify the compiled extension against the pinned
Python and NumPy versions. Verify rotated shapes, known texture patterns,
and volume behavior where the selected operation supports it.
[Mahotas feature reference](https://mahotas.readthedocs.io/en/latest/features.html)
· [Mahotas source and license](https://github.com/luispedro/mahotas)

## VB-05 — insightface

Start with local detection and landmarks, then add alignment and optional
comparison of explicitly supplied face pairs. Reuse the
[landmark outputs](landmarks.md) and [model contracts](model-contracts.md).
Keep embeddings tied to the model and preprocessing revision. Qualify ONNX
Runtime CPU execution first and report the provider selected. Use a pinned
local model bundle and verify offline loading, crop-to-source geometry, and
pairwise metric behavior. Upstream licenses the Python code under MIT and
restricts its supplied pretrained models to non-commercial research. Plan
examples and distribution around model files with terms appropriate to the
intended use. [InsightFace Python and license](https://github.com/deepinsight/insightface/blob/master/python-package/README.md)
· [Model terms and custom models](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md)
