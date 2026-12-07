# Roadmap

Use the vision tool priorities to choose the next block or workflow. Editor
reliability, acquisition and production runtime have their own milestones and can
advance alongside the tool work. GitHub issues track acceptance criteria and
completion evidence.

Prioritize reusable inspection workflows, especially image acquisition,
processing, registration, and measurement. Add built-in blocks when their
inputs, parameters, and results fit a graph and recur across jobs. Numeric and
control-flow tools qualify when they support those workflows. Use Python
plugins for specialized operations with job-specific interfaces.

Application-facing [Demos](../examples/demos/README.md), applications and
industrial integration examples should prefer openly licensed real captures.
Keep source/creator/license/hash/change records and on-canvas attribution.
Use controlled synthetic inputs for focused tool examples and exact regression
fixtures. Image-dependent robot or conveyor claims need the corresponding
pose, calibration or encoder evidence. See the [example data policy](../examples/README.md#image-policy).

## Tool usage documentation milestone

Write or update a usage guide when implementing a tool. After the active
roadmap coverage items are complete, reconcile the guides with the shipping
block catalog and fill the gaps across the existing toolbox.

- Give each stable block type ID a discoverable guide or section. Explain the
  task it solves, when to use it, how to wire it, and what a successful run
  produces. Cover meaningful settings, accepted types and units, optional
  dependencies, and relevant training, state, pass/fail, and failure behavior.
  Link to a runnable example or include a minimal recipe with expected results.
- Index the guides by tool family, exact block ID, task terms, and applicable
  native function names. Link the human-readable index from the
  [documentation map](README.md#plan-build-and-review-an-application). Expose the
  same guide and example references through the machine-readable `catalog` and
  `describe` commands so chats can go from discovery to wiring and verification.
- Derive ports, defaults, choices, and limits from the live schema. Use
  shared guides for related tools where each block still has its own anchor.
  Cover core, optional backends, control flow, reusable ToolBlocks, and
  repository-maintained plugin tools. Track unavailable optional providers by ID
  without loading them during discovery.
- Close the milestone when a catalog audit reports no missing guides for the
  shipping tools, all guide and example references resolve, and a chat can
  find, wire, configure, and verify representative tools using only the
  documented discovery path.

## Validation cadence

Use targeted tests and a runnable example for each implementation increment.
Run a broader regression check after roughly 20 increments, or earlier when a
specific concern involves shared execution, persistence or plugin contracts.
The S3-82 checkpoint ran offscreen on committed source `bc03da70`.
It covered 77 test files across 3D geometry, the shared runtime, and the
desktop editor and plugins. Of **951 tests**, **947 passed** and **four
failed**. All four failed with matching errors on `711d3cb3`. One catalog
fixture leaves the classifier calibration classes empty, and three saved
3D result reviews reference old project paths. The geometry tests emitted
52 existing scikit-image/NumPy deprecation warnings. The installed
touching-faces example passed in debug and lean. This completes the cycle
through S3-82 at **20/20**. Robust plane and sphere fitting (S3-83)
starts the next cycle at **1/20**. Local cloud curvature and normal quality
(S3-84) advances it to **2/20**. OBJ point-cloud interchange (S3-85)
brings it to **3/20**. Triangle mesh interchange (S3-86) advances it to
**4/20**. Calibrated mesh projection (S3-87) advances it to **5/20**.
Cloud-to-cloud dimensional comparison (S3-88) brings it to **6/20**.
Scan-to-mesh inspection (S3-89) advances it to **7/20**.
ICP registration diagnostics (S3-90) advances it to **8/20**.
PPF hypothesis refinement and ranking (S3-91) advances it to **9/20**.
Registered scan merge (S3-92) advances it to **10/20**.
Colored TSDF fusion (S3-93) advances it to **11/20**.
Independently posed TSDF raycasting (S3-94) advances it to **12/20**.
Bounded HashTSDF growth (S3-95) advances it to **13/20**.
Binary and organized PCD interchange (S3-96) advances it to **14/20**.
Discontinuity-aware organized surface meshing (S3-97) advances it to **15/20**.
Oriented cloud extents and pose (S3-98) advances it to **16/20**.
Per-point inspection attributes (S3-99) advances it to **17/20**.
Organized multi-plane detection (S3-100) advances it to **18/20**.
Metric matched transforms (S3-101) advance it to **19/20**.
Registered camera texture baking (S3-102) closes the cycle at **20/20**.
The offscreen checkpoint on `7439ec9c` covered 97 geometry, runtime and
desktop test files. **1,142 of 1,146 tests passed**, including all 701
geometry checks. The four failures reproduced with matching messages on the
previous installed build (`ee76d081`): one classifier catalog fixture lacks
class settings and three 3D review fixtures refer to old project paths.
The geometry suite emitted 52 existing scikit-image deprecation warnings.
Tiled PLY radius filtering (S3-103) starts the next cycle at **1/20**.
Recorded point-cloud replay (S3-104) advances it to **2/20**.
Virtual point-cloud sections (S3-105) advance it to **3/20**.
Datum-relative surface measurement (S3-106) advances it to **4/20**.
Triangle mesh validity and measurement (S3-107) advances it to **5/20**.
Bounded mesh simplification (S3-108) advances it to **6/20**.
Refining calibration target geometry (S3-109) advances it to **7/20**.
Marked and oversized checkerboards (S3-110) advance it to **8/20**.
Reproducible perturbed cloud fixtures (S3-111) advance it to **9/20**.
Calibrated scanner range images (S3-112) advance it to **10/20**.
Registration of non-overlapping camera views (S3-113) advances it to **11/20**.
Three-camera collinear rectification (S3-114) advances it to **12/20**.
Point-cloud cylinder and bore measurement (S3-115) advances it to **13/20**.
Projector pattern inverse rectification (S3-116) advances it to **14/20**.
Camera projection matrix inspection (S3-117) advances it to **15/20**.
Planar camera motion from image pairs (S3-118) advances it to **16/20**.
Custom ArUco dictionary qualification (S3-119) advances it to **17/20**.
Partial ArUco board recovery (S3-120) advances it to **18/20**.
External stereo disparity filtering (S3-121) advances it to **19/20**.
Binary stereo cost diagnostics (S3-122) closes the targeted cycle at **20/20**.
The S3-122 checkpoint ran on committed source 5607832d across 123 geometry,
runtime and offscreen editor test files. **1,431 of 1,435 tests passed**,
including all **931 geometry checks**. The four failures reproduced on the
preceding installed build (504e0578) with matching errors. The classifier
catalog fixture lacks class settings, and three saved 3D review fixtures
refer to earlier project paths. Geometry emitted 52 existing scikit-image
deprecation warnings. Fixed-view deforming depth tracking (S3-123) starts
the next targeted cycle at **1/20**. Metric omnidirectional stereo (S3-124)
advances it to **2/20**. Bundler sparse reconstruction import (S3-125)
advances it to **3/20**. Random-pattern calibration targets (S3-126)
advance it to **4/20**. Calibration capture coverage and parameter stability
(S3-127) advance it to **5/20**. Calibrated measurement uncertainty (S3-128)
advances it to **6/20**. Native XYZ line fitting (S3-129) advances it to **7/20**.
Wide-angle object pose (S3-130) advances it to **8/20**. Independently calibrated relative pose (S3-131) advances it to **9/20**. Gradient-based image quality (S4-08) advances it to **10/20**. Color and radial perceptual hashes (S4-10) advance it to **11/20**. Gray-world white balance (S4-12) advances it to **12/20**. Fast global smoothing (S4-13) advances it to **13/20**. Joint bilateral filtering (S4-14) advances it to **14/20**. Rolling guidance filtering (S4-15) advances it to **15/20**. Extended inpainting (S4-16) advances it to **16/20**.
DCT denoising (S4-17) advances it to **17/20**, fast line detection (S4-18)
to **18/20**, and BRIEF/FREAK (S4-19) to **19/20**. DAISY descriptors (S4-20)
close the cycle at **20/20**. The checkpoint passed **1,084 tests** across
70 files covering the recent vision increments, runtime, project persistence,
plugins, and offscreen editor. The catalog fixture now supplies the class
settings required by confidence calibration.
Dual TV-L1 optical flow (S4-22) starts the next targeted cycle at **1/20**.
DeepFlow (S4-23) advances it to **2/20**, Dense RLOF (S4-24) to **3/20**,
WeChat QR (S4-25) to **4/20**, fast bilateral solver (S4-36) to **5/20**, and
adaptive manifold filtering (S4-37) to **6/20**, weighted median filtering
(S4-38) to **7/20**, anisotropic diffusion (S4-39) to **8/20**, and L0 image
smoothing (S4-40) to **9/20**, extended gradient operators (S4-41) to **10/20**,
contour ellipse detection (S4-42) to **11/20**, the Fast Hough line
transform (S4-43) to **12/20**, structured edge detection (S4-44) to **13/20**,
EdgeBoxes proposals (S4-45) to **14/20**, line feature descriptors and
matching (S4-46) to **15/20**, grid motion filtering (S4-47) to **16/20**,
additional binary patch descriptors (S4-48) to **17/20**, scale-aware
interest points (S4-49) to **18/20**, shape-context contour comparison
(S4-50) to **19/20**, and Hausdorff contour distance (S4-51) to **20/20**.

The S4-51 offscreen checkpoint on `6f9fb990` covered 93 modules and
1,290 tests across recent vision blocks, project persistence, scheduling,
plugins and the editor. It finished in 444.65 seconds with **1,284 passes**
and **5 skips**. The one failure reproduced on the previous commit and
came from Windows checkout line endings in a generated JSON fixture.
The comparison now normalizes line endings and still checks exact image
hashes. The corrected replay passed **26 tests** across the fixture and
Hausdorff test modules. The next targeted cycle starts at **0/20**.
Thin-plate spline registration (S4-52) advances it to **1/20** and static
saliency maps (S4-53) to **2/20**. Motion saliency (S4-54) advances it to **3/20**,
motion history and time surfaces (S4-55) to **4/20**, and adaptive foreground
models (S4-56) to **5/20**, sparse-to-dense flow (S4-57) to **6/20**, and
PCAFlow and SimpleFlow (S4-58) to **7/20**, followed by matched-point
interpolation (S4-59) at **8/20**, trimap matting (S4-60) at **9/20**, and
Retina contrast and motion (S4-61) at **10/20**, followed by BM3D
denoising (S4-62) at **11/20** and Durand HDR tone mapping (S4-63)
at **12/20**. Local histogram texture smoothing (S4-64) advances it to
**13/20**. Percentile white balance (S4-65) advances it to **14/20** and
learned white balance (S4-66) to **15/20**. Native text component detection
(S4-67) advances it to **16/20**. Tesseract OCR (S4-68) advances it to
**17/20**, Pei–Lin shape normalization (S4-69) to **18/20**, and fuzzy
restoration (S4-70) to **19/20**. Hierarchical feature-selection segmentation
(S4-71) closes the cycle at **20/20**.

The offscreen checkpoint on `f0684948` covered **72 test files** across the
recent vision blocks, runtime, persistence, plugins, and editor. **989 passed**
and **2 skipped**. Both skips require a native BM3D-enabled OpenCV build.
The published HFS example passed in the installed package in Debug and Lean.
The next targeted cycle starts at **0/20**. Multiscale image registration
(S4-72) advances it to **1/20**. Low-light enhancement (S4-73) advances it
to **2/20**, boosted descriptors (S4-74) to **3/20**, local texture
descriptors (S4-75) to **4/20**, synthetic background sequences (S4-76)
to **5/20**, robust correspondence interpolation (S4-77) to **6/20**, and
variance-adaptive smoothing (S4-78) to **7/20**. Edge Drawing (S4-79)
advances the cycle to **8/20**, tree-based Morse regions (S4-80) to **9/20**,
classical multi-frame super-resolution (S4-81) to **10/20**, Fourier contour
alignment (S4-82) to **11/20**, run-length binary morphology (S4-83)
to **12/20**, sparse RLOF tracking (S4-84) to **13/20**, and joint color template
correlation (S4-85) to **14/20**. Multiscale local-contrast edges (S4-86)
advance it to **15/20**, angular projection profiles (S4-87) to **16/20**,
bilateral texture smoothing (S4-88) to **17/20**, and scan-based superpixels
(S4-89) to **18/20**, and spatial texture covariance (S4-90) to **19/20**.
Seeded PCT texture comparison (S4-91) reaches **20/20**.

The offscreen checkpoint covered **92 test files** across the last twenty
increments, existing vision blocks, runtime, persistence, plugins, and
the editor. The run-length morphology kernel editor now uses the shared
kernel builder. After replaying the shard with an intermittent Shift Map
pixel-parity failure, the checkpoint recorded **1,239 passed** and
**4 skipped**. The skips require native BIMEF or BM3D support. The Shift
Map check also passed on the previously published branch. The next
targeted cycle starts at **0/20** and LOGOS visual-word verification
(S4-92) advances it to **1/20** and stroke-width text detection (S4-93)
reaches **2/20**. Native HMM OCR (S4-94) advances it to **3/20**, and
appearance-assisted contour matching (S4-95) advances it to **4/20**.
Saved image hash catalogs (S4-96) advance it to **5/20** and BING objectness
proposals (S4-97) advance it to **6/20**. Single-frame Retina tone mapping
(S4-98) advances it to **7/20**. Registration from matched lines (S4-99)
advances it to **8/20**. Masked fuzzy restoration with a support mask
(S4-100) advances it to **9/20**. Measured color reference spaces
(S4-101) advance it to **10/20**. Independent CCM verification (S4-102)
advances it to **11/20**. Native LK pyramid reuse (S1-155) advances it to **12/20**.
OpenEXR and floating-point TIFF verification (S1-125) advances it to **13/20**.
Native fast bilateral solver qualification (S4-36) advances it to **14/20**.
L0 smoothing with OpenCV cosine transforms (S4-40) advances it to **15/20**.
Native Paillou gradients (S4-41) advance it to **16/20**.
Editor autosave recovery advances it to **17/20**.
Editor undo and redo advance it to **18/20**.
Versioned project migration advances it to **19/20**.
Promoted ToolBlock parameters close the targeted cycle at **20/20**.

This cycle's offscreen checkpoint recorded **856 passed** and **10 skipped**
across the editor, project persistence, runtime, plugin API, and recent vision
work. Optional local examples were excluded. A focused follow-up covered
Save As with promoted names that resemble asset fields.

A full-suite checkpoint ran on committed source `9b3f11dc` in four
offscreen workers. It completed all **10,066 collected tests** in
**997.17 seconds** with **9,965 passes, 36 skips, 65 failures, and 64
warnings**. All 65 failure cases replayed on archived pre-mesh source
`2851b0c9` with matching error messages after normalizing test scratch paths.
They include 53 file-not-found results in legacy example tests, exact fixture
regeneration failures, DNN test stubs and classifier calibration defaults.
All four new mesh checks passed in the checkpoint, and the installed example
passed headlessly. The checkout stayed clean and all 61 installed package
versions stayed unchanged. This checkpoint completed the twenty-increment
cycle through S3-27. Phase-shift structured light (S3-29) starts the next
targeted cycle at **1/20**. Camera/projector calibration and reconstruction
(S3-30) advances it to **2/20** and fixed-camera/robot-world calibration
(S3-32) to **3/20**. Sparse multi-view reconstruction (S3-33) brings it to **4/20**
and planar fiducial target generation (S3-37) to **5/20**. Planar pose
hypotheses (S3-42) brings it to **6/20** and epipolar match refinement
(S3-43) to **7/20**. Uncalibrated stereo rectification (S3-44) brings it to **8/20**
and stereo calibration residuals (S3-45) to **9/20**. Stereo disparity
search and support (S3-46) brings it to **10/20** and disparity speckle
removal (S3-47) to **11/20**. Stereo disparity evaluation (S3-48) brings it
to **12/20**, camera depth evaluation (S3-53) to **13/20** and multi-camera
calibration (S3-54) to **14/20**. Depth-backed region reprojection (S3-55)
advances it to **15/20**, registered depth fusion (S3-56) to **16/20** and
depth component measurement (S3-57) to **17/20**. Local cloud feature
registration (S3-58) advances the cycle to **18/20**, and binary stereo
correspondence (S3-61) to **19/20**. Recorded RGB-D pairing and registration
(S3-62) complete the cycle at **20/20**. The S3-62 checkpoint covered
71 files across geometry, runtime and offscreen desktop tests. It passed
**1,158 tests** and replayed the single classifier-catalog failure on the
preceding commit `57e80492` with the same validation message. Geometry
also emitted 52 existing scikit-image/NumPy deprecation warnings. Stereo
exposure and color correction (S3-63) starts the next targeted cycle at
**1/20**. Calibrated depth silhouette measurement (S3-64) advances it to
**2/20**, metric scene-scale recovery (S3-65) to **3/20**, and stereo depth
consistency across baselines (S3-66) to **4/20**. Measured-fringe phase
unwrapping (S3-67) advances it to **5/20**, and silhouette pose tracking
(S3-68) advances it to **6/20**. RGB-D template pose (S3-69) advances
it to **7/20**. Coded target rig calibration (S3-70) advances it to
**8/20**. Depth-fusion trajectory estimation (S3-71) advances it to
**9/20**. Quasi-dense stereo correspondence (S3-72) advances it to
**10/20**, time-of-flight depth cleanup (S3-73) to **11/20**, and sparse
pixel-to-point backprojection (S3-74) to **12/20**. Metric depth encoding
(S3-75) advances it to **13/20**. Registered RGB-D pose warping (S3-76)
advances it to **14/20**, and bounded point-cloud octree queries (S3-77)
bring it to **15/20**. Random and farthest-point sampling (S3-78) advances
it to **16/20**. Representative-point voxel sampling (S3-79) brings it to
**17/20**. Radius and statistical cloud outlier rejection (S3-80)
advances it to **18/20**. Euclidean cloud clustering (S3-81) brings it to
**19/20**. Normal-based cloud region growing (S3-82) reaches **20/20**.

The preceding broad checkpoint started on committed source `ce1e8542` and passed
**9,429 tests, with 36 expected skips and 12 existing warnings**, in 1,687.44
seconds offscreen (9,465 cases). All **400 runtime-module hashes** and **61
installed-package versions** stayed unchanged. A concurrent plugin-example
publication (`50136bf8`) changed two existing example files and added 55 paths;
all changes were accounted for and preserved. Its five newly added package
checks passed separately after collection. The expected skips remain 34 opt-in
native ROS cases and two unavailable EXR round trips. The warnings remain the
existing scikit-image/NumPy shape-assignment deprecations.

The checkpoint closes the twenty-increment cycle through S2-52. A subsequent
targeted measurement fix keeps tracked mask bounds, box area/aspect and mask
coverage consistent while retaining original/custom source metrics. It passed
**45 source checks and 45 installed checks**; all **400 release-source, wheel
and installed modules** match, with all **61 package versions** unchanged.
That fix started the next targeted cycle at **1/20**. Native ONNX LightGlue
(S2-53) now advances it to **2/20**, with 169 focused checks and 38 installed
checks, six original runnable projects and a separate pinned pretrained CPU pair.
All **401 release-source/wheel/installed modules** match and **61 package versions**
remain unchanged for that release. Native embedding-index execution (S2-54) now
advances the targeted cycle to **3/20**: 151 focused checks, 61 installed checks,
ten original projects, **402 matching source/wheel/installed modules** and **61
unchanged package versions**. Native DNN layer profiling (S2-55) advances the
targeted cycle to **4/20**, with 289 focused checks, 69 installed checks and thirteen
original projects. All **403 source/wheel/installed modules** match and **61
package versions** remain unchanged. Score-decay suppression (S2-56) advances the
targeted cycle to **5/20**, with **217 focused checks**, **77 installed checks**,
thirteen original projects, **404 matching source/wheel/installed modules** and
**61 unchanged package versions**. Quantized image inference (S2-57) advances the
targeted cycle to **6/20**, with **362 focused checks**, **80 installed checks**,
thirteen bundled controls and six prepared pretrained projects. All **405 runtime
modules** match frozen source/wheel/install and **61 package versions** remain
unchanged. Multi-output super-resolution (S2-58) advances the targeted cycle to
**7/20**, with **159 focused checks**, **66 installed checks**, thirteen projects,
**406 matching frozen-source/wheel/installed modules** and **61 unchanged package
versions**. Classifier confidence calibration (S2-59) advances the targeted
cycle to **8/20**. The saved examples fit on labeled calibration captures,
compare reliability on a separate set, and verify native ONNX acceptance and
abstention. One-class image anomaly training (S2-60) advances the targeted
cycle to **9/20**, with native score parity, sealed model reuse and controlled
held-out image checks. HOG detector training (S2-61) advances the targeted
cycle to **10/20**, spatial vote grouping (S2-62) to **11/20**, and trained
SuperPoint v6 extraction (S2-15) to **12/20**. Fisheye intrinsics (S3-04)
advance the cycle to **13/20**, omnidirectional fitting (S3-05) to **14/20**,
camera/rig revisions (S3-08) to **15/20**, wide-angle stereo (S3-14) to
**16/20**, confidence-weighted depth smoothing (S3-19) to **17/20**, and
support-plane separation (S3-23) to **18/20**. Calibrated cloud projection
and visibility (S3-24 and S3-52) advance it to **19/20**. Fused-depth mesh
extraction (S3-27) brings it to **20/20**. These are offline software checks.

The preceding audit used committed source `9c9d6a7`: **8,034 passed, 36 skipped,
six failed** in 872.37 seconds offscreen (8,076 cases). All **8,844 tracked-file
hashes** and **61 installed-package versions** matched before/after; source and
checkout stayed clean. The expected skips remain **34 opt-in native ROS cases**
and **two unavailable EXR round trips**. Twelve existing scikit-image/NumPy
shape-assignment deprecation warnings remain.

All six failures were example/maintenance checks, subsequently repaired:
31 detector-evaluation, instance and rotated saved graphs acquire the five
new optional SSD-head defaults without changing any existing values or assets;
the SimpleBinPicking README digest follows its committed documentation; the
3D preview test checks every discovered project while retaining its original
coverage floor; and example authoring reads its exact sibling preparation file
instead of a cached same-name helper from another example. Three new isolation
cases exercise that last fix explicitly. All **293 focused rechecks** across the
eight affected suites pass, including all six original failing cases and their
numeric/project/provenance checks. Those scoped repairs changed only examples,
authoring and maintenance tests; no image-processing/runtime code changed in
the repair increment.
The broad invocation was not repeated after those scoped repairs. Its initial
six failures and the successful focused follow-up are reported separately.

That checkpoint closed the twenty-increment cycle through S2-33. The following
completed targeted cycle included constrained OCR decoding, learned single-image
super-resolution,
restoration, monocular depth (S2-34 through S2-37), the optional-input plugin
snapshot repair, learned stereo disparity (S2-38) and learned optical flow
(S2-39), learned video tracking (S2-40), image-descriptor PCA (S2-41),
image mixtures (S2-42), image-feature outliers (S2-43) and visual-word retrieval
(S2-44), model-specific landmark skeletons (S2-45) and HOG sliding-window
detection (S2-46), cascade-based image detection (S2-47) and rotated crop
classification (S2-48), image-based regression (S2-49) and local anomaly maps
(S2-50), input-shift evaluation (S2-51) and instance-mask tracking (S2-52).
That cycle and its broad checkpoint are complete. The current targeted cycle is
**7/20** after the measurement follow-up, native ONNX LightGlue, native image
retrieval, DNN layer profiling, score-decay suppression, quantized image inference
and multi-output super-resolution.
Python 3.14.3/OpenCV 5.0.0
contrib 5.0.0.93 remain unchanged.

The previous broad checkpoint was `2a66fc8`: **6,986 passed, 36 skipped** in
602.21 seconds with the offscreen suite, Python 3.14.3, OpenCV 5.0.0 contrib
5.0.0.93, NumPy 2.5.4 and PySide6 6.12.0. All **6,879 tracked-file hashes**
and **61 installed-package versions** matched before and after. The committed
source stayed unchanged. Concurrent untracked example work was preserved outside
this publication; the whole checkout was therefore no longer clean at the end.
The audit wrapper's clean-checkout assertion flagged that concurrent work; pytest
itself returned zero. No source/package regression was found and no broad rerun
was needed for those untracked files.

The skips are **34 opt-in native ROS cases** and **two unavailable OpenEXR round
trips**. Twelve existing scikit-image/NumPy shape-assignment deprecation warnings
remain. Installed optional-plugin checks ran. This closes the twentieth increment
ending with instance segmentation (S2-11). Ordered landmarks (S2-12) and the
partial external SuperPoint interface (S2-15) advance the targeted cycle to
**20/20**, including qualified DISK (S2-16), ALIKED (S2-17), reusable clusters
(S2-19), K-nearest (S2-21), random forests (S2-22), classifier/detector
evaluation (S2-23), engine-dispatch reliability, pinned SSD/YOLOX exports (S2-25/S2-26)
and paired plugin-review snapshots with a separate read-only review action,
cross-tile box fusion (S2-27), appearance-aware detection tracking (S2-28) and
prompted segmentation (S2-29), tiled segmentation (S2-30) and pinned text
detection (S2-32) and batched region OCR (S2-33). The twentieth targeted increment
and its broad/focused maintenance audit are complete. S2-34 through S2-36 are
qualified below; learned monocular depth (S2-37) is also qualified and learned
stereo disparity (S2-38) and learned optical flow (S2-39) are also qualified;
learned video object tracking (S2-40) and image-descriptor PCA (S2-41) are
also qualified; texture/color mixture classification (S2-42) and image-feature
outlier detection (S2-43) and bag-of-visual-words retrieval (S2-44) are qualified.
Object landmarks with model-specific skeletons (S2-45) are qualified;
HOG sliding-window detection (S2-46) and cascade-based image detection (S2-47)
and rotated crop classification (S2-48) and image-based regression (S2-49) are
qualified; local anomaly maps (S2-50) and input-shift evaluation (S2-51) are
qualified; instance-mask tracking (S2-52) and its broader checkpoint are complete.
Native ONNX LightGlue (S2-53), native embedding retrieval (S2-54) and native DNN
layer profiling (S2-55) and score-decay suppression (S2-56) are qualified;
quantized image inference (S2-57) and multi-output super-resolution (S2-58) are also
qualified. Classifier confidence calibration (S2-59) is complete on controlled
images. One-class image anomaly training (S2-60) is qualified on controlled
normal and defective images. HOG detector training (S2-61) is qualified
with hard-negative mining and held-out full images. Spatial vote grouping
(S2-62) is qualified with native vote counts and stable member IDs.
Trained SuperPoint v6 extraction (S2-15) is qualified against upstream PyTorch
and with a controlled LightGlue registration. The ML/DNN checklist is complete
at **62/62** for its declared software scope.

The previous broad checkpoint was `e9b9aaf`: **5,949 passed, 36 skipped** in
349.62 seconds with the offscreen suite, Python 3.14.3, OpenCV 5.0.0 contrib
5.0.0.93, NumPy 2.5.4 and PySide6 6.12.0. All **5,880 tracked-file hashes**
and **61 installed-package versions** matched before and after; the checkout
stayed clean. The skips are **34 opt-in native ROS runtime cases** and **two
unavailable OpenEXR round trips**. Twelve scikit-image/NumPy shape-assignment
deprecation warnings remain. Optional installed-plugin checks ran, including
Simple3DMeasure 0.1.0.dev5, Simple3DLocate 0.1.0.dev19, SimpleBinPicking
0.1.0.dev3, SimplePathWidth 0.1.0.dev12, SimpleClassifier 0.3.1 and
SimpleReferenceInspect 0.1.0.dev3. This is software/offline acceptance, without
native ROS or physical equipment qualification.

The `e9b9aaf` checkpoint's first attempt identified three test failures: catalog fixtures
had not supplied the required TIFF path and camera/reference identities, and a
saved mosaic project lacked newer default fields. The catalog now uses explicit
required settings while separate tests retain rejection of unconfigured sources.
The mosaic project was refreshed without changing its images; regeneration now
runs in a temporary folder, compares normalized project text/exact image bytes,
and verifies the source collection stays untouched. **100 focused rechecks**
passed before that clean full rerun. It closed the cycle ending with S1-173.
The next completed cycle covered **20 targeted increments**: paced file
replay (S1-11), bounded live network acquisition (S1-12), media-time sampling
(S1-110), actual variable/unreliable video timing (S1-123), and whole
selections through nonlinear correction (S1-69), candidate visible support (S1-61),
HDR moving-region rejection (S1-150), unordered rotating views (S1-104), and
explicit camera refinement with reserved observations (S1-147), and review-only
stabilization border fills (S1-148), and controlled motion-kernel estimation (S1-84), and shared capture-setting negotiation/readback (S1-115), and controlled curved-QR decoding (S1-121), and image detection/decoding (S2-08), and complete named multi-input inference (S2-03), and ordered batched/dynamic-shape image inference (S2-04), and revisioned model/preprocessing/execution receipts (S2-05), and rotated detection/affine poses (S2-09), and source-grid semantic segmentation (S2-10), and independent instance masks (S2-11).

An earlier broad checkpoint was `1e1cccb`: **4,801 passed, 31 skipped** in
298.51 seconds with the offscreen suite, Python 3.14.3, OpenCV 5.0.0 and contrib
5.0.0.93. Before/after manifests matched for every tracked file and installed
package version. Installed optional-plugin checks ran, including Simple3DMeasure
0.1.0.dev5, Simple3DLocate 0.1.0.dev19, SimpleBinPicking 0.1.0.dev3,
SimplePathWidth 0.1.0.dev12 and SimpleReferenceInspect 0.1.0.dev3.
The skips are **29 opt-in native ROS runtime tests** and **two unavailable
OpenEXR round trips**. There were 12 scikit-image/NumPy shape-assignment
deprecation warnings in the skeleton fixtures. This checkpoint does not qualify
those skipped native paths or physical equipment.

That earlier checkpoint closed the cycle ending with run-linked contours (S1-152).
The subsequent completed cycle covered **20 targeted increments**: codec
availability/page inventory (S1-153), program lifecycle/managed ROS services,
optical-flow file round trips (S1-154), seeded MIL tracking (S1-156), bounded
encoded-video decoding (S1-157), indexed TIFF page access (S1-158), temporal
pixel statistics (S1-160), ArUco-backed QR reading (S1-161), and structured-append
QR recovery (S1-162), feature evaluation (S1-163), and stable calibrated mosaic
reuse (S1-164), registered-view replay (S1-165), and relative frequency response
(S1-166), saved motion trajectories (S1-167), neighbor restoration (S1-168),
rolling-shutter correction (S1-169), clean background references (S1-170),
image-track prediction (S1-54/S1-171, one increment), and periodic
detector refresh (S1-172), and common-pitch measured image profiles (S1-173).
The new checkpoint above closes this cycle. Program
lifecycle is application infrastructure and does not add OpenCV coverage. The
S1-155 pyramid binding audit records an unresolved consumer limit and adds no
capability completion. After
the frozen run, eight existing test files received syntax-tree/comment-preserving
formatting to resolve 33 line-length findings; their **108 focused checks passed**.
Full source/test Ruff checks were clean. That formatting follow-up did not change
application code or repeat the broad suite.

Previous broad checkpoints were `6cd14f3` (3,689 passed, two EXR skips, ending
with native QR generation and Save As changes) and `43afa2e` (2,859 passed,
13 skipped). Their pinned asset, recipe and persistence checks remain covered.

The subsequent `05d6be3` integration adds eight 3D line examples and a version-2
recipe Save As regression. Seventeen focused line/asset checks passed after that
integration; the broad suite was not repeated for these examples.

The completed 20-increment cycle covered:
animated image codec round trips (S1-111), large-radius smoothing (S1-159),
assistant application authoring with connected-input plugin captures, the
SimpleITK medical image/metadata foundation, optional ROS 2 Lyrical/Fast DDS
image/data integration, ROS PointCloud2 conversion/acquisition/publication,
ROS CameraInfo/per-acquisition registered RGB-D association, strict ROS
pose/TF conversion with run/reset acquisition identity, static CameraInfo reuse,
ordered timestamp pairing of ROS image streams, explicit CameraInfo intensity
rectification, source ROI/binning with independent rectified output grids,
conservative area-coverage mask resizing (S1-118), and paired differential exposure
compensation with defect residuals (S1-116), and frozen-reference camera health
monitoring with foreground suppression and trained fiducials, and independent
connection-health monitors with endpoint diagnostics, and dense/tiled multiband
mosaic composition (S1-117), typed in-memory multipage TIFF transport (S1-149),
signed-kernel binary hit-or-miss morphology (S1-151), and bounded run-linked
contour extraction (S1-152).
The animation increment's **108 targeted checks** cover
file/buffer, timing, format, provenance, XML, editor and saved examples.
All **12 installed Debug/Lean CLI runs** reproduced their expected outcomes,
including the deliberate GIF timing rejection. No broad suite was repeated.
The smoothing increment passed **76 targeted checks** for native/independent
references, data types, selections, payloads, controls, XML, examples and contained
failures. Its benchmark records native-call timing and noise/edge tradeoffs on a
1920x1080 float32 fixture; it excludes graph overhead and makes no speed guarantee.
All **10 installed Debug/Lean CLI runs** reproduced their expected outcomes,
including guarded native high-depth arithmetic. No broad suite was repeated.
The assistant increment passed **132 focused checks** for authoring, file revision
conflicts, replay bounds, nested graphs, plugin validation/captures, editor loading
and existing persistence contracts. All **17 installed CLI outcomes** matched,
including controlled pass/fail inspections under Debug, Balanced and Lean.
Two skill packages passed validation and were installed locally. No broad suite
was repeated and no OpenCV coverage row was added for this application API.
The SimpleITK increment passed **128 focused checks** for optional imports,
metadata/native buffer copies, scalar/vector types, oblique physical points,
OpenCV geometry/pyramids, image I/O, masks, labels, XML, toolbox/editor behavior
and API/path compatibility. All **24 installed Debug/Lean CLI outcomes** matched:
18 successful medical examples and six deliberate Dice-threshold failures.
The six original MRI/label asset hashes, deterministic project regeneration,
strict JSON and documentation links were verified. No broad suite was repeated.
Update the count as implementation continues. Example reorganizations and frozen
third-party reviews do not add vision capability completions.

The ROS 2 increment passed **70 focused offline/editor/industrial checks** and
**11 opt-in native localhost Fast DDS checks**, using the separate Lyrical
Python 3.12.3/rclpy 10.0.10 runtime. Exact color/high-depth/padded/endian image
bytes, structured pose/joint/clock/int64 data, subscriber matching, stale/latest
queues, ticket acquisition, simulated-clock stamping, worker cleanup, cancellation
and ambiguous publication handling were checked. All **eight installed Debug/Lean
CLI runs** matched the four public examples. The application was reinstalled;
no broad regression suite, simulator or robot operation was performed.

The PointCloud2 increment adds four ROS blocks, exact raw-message relay and a
typed XYZ/RGB/normals projection with units, endian, stride, field and finite-value
checks. Source pixel organization survives dropped points; canonical publication
uses meters and raw publication preserves all fields/bytes. Three additional
examples reuse real T-LESS RGB-D data and attribution. Focused verification covers
independent binary layouts, all eleven Lyrical field types, organized NaN holes,
raw packed-color NaN bits, ticket/payload/XML/editor behavior and native DDS
exchange. Point-cloud extras remain available in raw packets; remerging extras
after arbitrary point edits is a separate future feature.
Validation passed **114 focused offline/editor/industrial checks** and **five
native cloud checks**. The **eleven existing native DDS checks** also passed after
the worker extension. All **14 installed Debug/Lean CLI runs** matched the seven
public ROS examples, including the real T-LESS organized round trip. Source
assets and the original four examples stayed unchanged; text contracts, generated
controls, local links and Python 3.12 worker syntax were checked. The app was
reinstalled; no broad suite or robot/simulator operation was performed.

## Short-term focus

**Multi-output super-resolution (S2-58)** adds `ml.super_resolution_multi` using
the unchanged pinned Apache-2 LapSRN x8 export. One Classic CPU named DNN forward
delivers requested 2×/4×/8× heads. Ordered two/three-image groups, per-scale ports
and a largest-or-selected preview preserve independent pixel grids and source
ticket/recipe/pyramid/auxiliary context. Masks/regions choose learned pixels at
each scale with full model context and baseline elsewhere. Source color, depth
and interpolated alpha follow the existing explicit 8-bit working contract.

The native `upsampleMultioutput` Python binding returns None and no images on this
wheel; that binding remains unqualified. The tested named-output equivalent
matches separate native heads and native single-output 8× pixels for all qualified
encodings/depths. Native-compatible float conversion rounding is retained. No
production retry or extra diagnostic forward occurs. Aggregate output grids and
axes are bounded before inference/allocation; snapshot hashing/private imports,
cache rebinding, temporary cleanup and atomic later-head errors are checked.

[Thirteen projects](<../examples/opencv tools/multiscale_super_resolution/README.md>)
cover all scales, ordering/subsets, selection/empty selection, alpha/uint16/float,
noise, explicit node/budget errors and a CC0 coffee photograph. Each carries
source/model attribution; Save As retains weights and source/license documents.
The separate direct-native benchmark compares learned/linear/cubic results with
independently specified native-resolution truth. Clean learned disk-center errors
are about 0.59/0.16/0.23 original-reference pixels at 2×/4×/8×. The 8× learned
control erases 230 dark detail pixels in its crack ROI. These are nominal
reconstruction grids, not newly measured detail or calibrated physical metrology;
the model does not improve every localization/error criterion.

**159 focused checks** and **66 installed checks** pass; all **406 module files**
match frozen source/wheel/install and **61 package versions** remain unchanged.
ML/DNN is **57/62 (91.9%)**, overall **283/470 (60.2%)**, core **173/175 (98.9%)**.
Targeted cycle **7/20**, without a broad repeat. Existing single-image and pyramid
contracts, per-scale frames, native pixel parity, admission/recovery, JSON/XML,
exact asset/benchmark regeneration and cold offscreen worker teardown are covered.
See [contracts and limits](multiscale-super-resolution.md).

**Classifier confidence calibration (S2-59)** fits a temperature on a separate
labeled image-score split, retains a versioned class-order and scorer identity,
and withholds class labels when configured confidence or margin gates fail.
The test split compares raw and calibrated NLL, Brier score, ECE, and accepted
coverage. The native ONNX synthetic example accepts 20 of 40 known controls
with 90% conditional accuracy and abstains on all four ambiguous controls.
Held-out ECE falls from 0.129 to 0.060 on this controlled split. ML/DNN is
**58/62 (93.5%)**, overall **284/470 (60.4%)** at this increment. See
[workflow and limits](classifier-confidence.md).

**One-class image anomaly training (S2-60)** fits native RBF SVMs on known-good
HOG descriptors, preserves the declared preprocessing and cutoff in the
reloaded model, and reports native and inspection judgments separately.
Independent RBF calculations check signed margins. The synthetic normal
passes and a gouge fails. The tilted normal demonstrates a false rejection
outside the trained range. ML/DNN is **59/62 (95.2%)**, overall
**285/470 (60.6%)** at this increment. See [workflow and limits](one-class-svm.md).

**HOG detector training (S2-61)** learns a linear detector from labeled crops,
mines native full-frame false positives with their original context, and
refits once with distinct retained negatives. Baseline and refitted models
reload through the same portable detector block. The synthetic holdouts
retain four of four targets and remove three false detections after mining.
ML/DNN is **60/62 (96.8%)**, overall **286/470 (60.9%)** at this increment.
See [the training workflow](hog-detector-training.md).

**Spatial vote grouping (S2-62)** qualifies OpenCV integer representative
boxes and counts with recovered stable source IDs, class separation, explicit
singleton policy and adjacent-part controls. The six synthetic graphs cover
the main grouping policies, inspection failure and image-free execution.
ML/DNN is **61/62 (98.4%)**, overall **287/470 (61.1%)** at this increment.
See [spatial vote grouping](spatial-vote-grouping.md).

**Trained SuperPoint extraction (S2-15)** qualifies the independent MIT
SuperPoint v6 checkpoint through an explicit ONNX export and the OpenCV 5 CPU
engine. Four saved graphs cover repeatable keypoints and descriptors, a
resized source region, a blank control and planar LightGlue registration
against a scripted +8/+6-pixel shift. ML/DNN is **62/62 (100%)**, overall
**288/470 (61.3%)**. See [model preparation and extraction](local-features.md).

**Fisheye camera fitting (S3-04)** starts Stage 3 with native calibration
from grid images or ChArUco observations. A fitted profile connects to
held-out reprojection validation and rectification. Eight rendered training
views fit at 0.17 px RMS, and the ninth validates at 0.12 px RMS. The 3D stage
is **34/131 (26.0%)** and overall coverage is **289/470 (61.5%)**.
[Example](<../examples/opencv tools/fisheye_calibration/README.md>)

**Omnidirectional camera fitting (S3-05)** estimates the Mei camera matrix and
`xi` from observed grids. The fitter reports which views OpenCV selected and
which it excluded. Ten rendered training views fit at 0.26 px RMS. The
held-out left-edge target measures 0.19 px RMS, and the fitted profile
rectifies it to a perspective grid. Stage 3 is **35/131 (26.7%)** and overall
coverage is **290/470 (61.7%)**.
[Example](<../examples/opencv tools/omnidir_calibration/README.md>)

**Camera and rig profile revisions (S3-08)** add exact selection, checksummed
camera and stereo snapshots, and capture-side identity and pixel-grid checks.
Lens map archives and stereo disparity/Q retain the selected geometry. The
known synthetic stereo plane reconstructs at 3 m with r2. The same capture
is rejected when r1 is selected. Stage 3 is **36/131 (27.5%)** and overall
coverage is **291/470 (61.9%)**.
[Workflow and examples](calibration-revisions.md)

**Wide-angle stereo (S3-14)** fits fisheye and omnidirectional pairs from
matched target observations. Both produce metric perspective rectification
for the existing disparity and cloud blocks. The synthetic controls verify
held-out vertical alignment and Q depth, and reconstruct a separate textured
plane. Stage 3 is **37/131 (28.2%)** and overall coverage is **292/470
(62.1%)**. [Examples](<../examples/opencv tools/wide_angle_stereo/README.md>)

**Edge-aware depth smoothing (S3-19)** weights a depth-guided bilateral
estimate by sensor confidence and exports validity and rejection masks.
For 9,436 retained samples on the synthetic 1 m/2 m step, RMS error drops
from 21.0 mm to 3.8 mm and the maximum error next to the step is 15 mm.
The projected cloud omits the 114 existing holes and 50 rejected samples.
Stage 3 is **38/131 (29.0%)** and overall coverage is **293/470 (62.3%)**.
[Example](<../examples/opencv tools/depth_smoothing/README.md>)

**Depth plane and foreground separation (S3-23)** fits a dominant support
plane under clutter and classifies the whole calibrated grid. On the
synthetic tilted plane the fit has 0.78 mm RMS error. Foreground-only
depth produces a cloud with exactly 3,082 reference foreground pixels.
A rejected fit produces no foreground cloud. Stage 3 is **39/131 (29.8%)**
and overall coverage is **294/470 (62.6%)**.
[Example](<../examples/opencv tools/depth_plane/README.md>)

**Calibrated cloud projection and visibility (S3-24 and S3-52)** emit
nearest depth, coverage and color in a pinhole camera grid. The layered
synthetic example matches independent depth and mask truth at 2,508
covered pixels. It separates 2,370 visible, 608 occluded and 90 unverified
samples. Stage 3 is **41/131 (31.3%)** and overall coverage is **296/470
(63.0%)**. [Example](<../examples/opencv tools/cloud_visibility/README.md>)

**Fused-depth mesh extraction (S3-27)** integrates posed depth into a bounded
distance field and extracts typed, metric triangles from observed cells.
The synthetic posed example yields 3,663 faces within 1.94 mm in world Z
and preserves an unobserved strip. Two-view fusion and bounded binary PLY
export are qualified independently. Stage 3 is **42/131 (32.1%)** and
overall coverage is **297/470 (63.2%)**.
[Example](<../examples/skimage tools/tsdf_mesh/README.md>)

**Phase-shift structured light (S3-29)** recovers subpixel absolute projector
X or Y using six captures. The two independent synthetic projects each
recover 7,167 coordinates within 0.001 projector pixel, reject the 510
low-signal samples and 99 inconsistent cycles, and preserve the shadow
gap. Native generation and ideal PSP/unwrap behavior are qualified on
OpenCV 5.0.0. Stage 3 is **43/131 (32.8%)**, with **298/470 (63.4%)**
overall. [Examples](<../examples/opencv tools/phase_shift/README.md>)

**Camera/projector calibration and reconstruction (S3-30)** fits separate
pinhole grids and triangulates sparse Gray-code or dense phase
correspondences. Fourteen training views recover a 138.6 mm baseline at
0.011 px RMS. A separate simulated step yields 16,789 valid points within
0.19 mm of ground truth and rejects all 72 bad correspondences. Stage 3
is **44/131 (33.6%)**, with **299/470 (63.6%)** overall.
[Example](<../examples/opencv tools/camera_projector/README.md>)

**Fixed-camera and joint robot-world calibration (S3-32)** recovers the mount
and station transforms in both mounting arrangements. Twelve image-derived
poses train each fit and four held-out ChArUco views verify independent closure.
The largest per-view reprojection RMS is 0.123 px for the fixed camera and
0.462 px for the robot-mounted camera. OpenCV 5.0.0's Python wheel lacks the
native joint solver, so the block initializes with Park and jointly refines both
transforms with SciPy. Stage 3 is **45/131 (34.4%)**, with **300/470 (63.8%)**
overall. [Examples](<../examples/opencv tools/robot_world/README.md>)

**Sparse multi-view reconstruction (S3-33)** triangulates supplied feature
tracks with missing observations and optionally refines camera extrinsics and
landmarks together against two fixed pose anchors. Across four rendered
ChArUco views all 35 landmarks retain their IDs, including 19 with missing
observations. Joint refinement reduces 3D error from 1.865 mm to 0.265 mm RMS
and held-out fifth-view reprojection from 0.662 px to 0.166 px RMS.
Stage 3 is **46/131 (35.1%)**, with **301/470 (64.0%)** overall.
[Example](<../examples/opencv tools/sparse_multiview/README.md>)

**Planar fiducial target generation (S3-37)** renders single ArUco markers,
ArUco grids and ChArUco boards using predefined dictionaries and integer
pixel geometry, with effective physical sizes for export and printing. The
saved graph decodes all intended IDs and corners. Fractional settings also
round-trip through a lossless PNG, and meters and millimeters produce the same
raster and equivalent geometry. Stage 3 is **47/131 (35.9%)**, with **302/470
(64.3%)** overall. [Example](<../examples/opencv tools/fiducial_targets/README.md>)

**Planar pose hypotheses (S3-42)** evaluates both native IPPE candidates
using distortion-aware reprojection and positive depth. A near-frontal
ChArUco view retains two candidates separated by 0.093 px RMS and 3.88°
and withholds the single pose. An oblique view separates the scores by
4.817 px and recovers the pose within 0.068 mm and 0.027° of render truth.
IPPE square is qualified with distorted points and the documented corner
order. Stage 3 is **48/131 (36.6%)**, with **303/470 (64.5%)** overall.
[Example](<../examples/opencv tools/planar_pose_hypotheses/README.md>)

**Epipolar match refinement (S3-43)** scores ordered matches using the
square root of Sampson distance and applies native optimal correction to
plausible pairs. The two-grid synthetic stereo example rejects all three
injected outliers and retains 29 pairs. Their Sampson RMS drops from 0.612 px
to below 10⁻⁹ px and position error against clean projections drops from
0.837 px to 0.717 px RMS. Stage 3 is **49/131 (37.4%)**, with **304/470
(64.7%)** overall. [Example](<../examples/opencv tools/epipolar_refinement/README.md>)

**Uncalibrated stereo rectification (S3-44)** estimates horizontal
scanline alignment from image matches and a fundamental matrix. The
saved graph uses 52 of 56 matches, rejects all four injected mismatches
and retains 87.55% shared raster support. Twenty held-out matches improve
from 22.23 px to 0.261 px vertical RMS. Stage 3 is **50/131 (38.2%)**,
with **305/470 (64.9%)** overall.
[Example](<../examples/opencv tools/uncalibrated_stereo/README.md>)

**Stereo calibration residuals (S3-45)** reports per-camera and per-capture
fit errors from OpenCV's extended pinhole solver. The holdout block predicts
each camera from a pose recovered in the other using the fixed rig. The
synthetic example fits ten views at 0.089 px joint RMS and checks three
separate ChArUco image pairs at 0.071 px cross-camera RMS. A corrupted
training observation trips the view limit below the pooled limit, and a
2.5 mm baseline error fails the holdout. Stage 3 is **51/131 (38.9%)**,
with **306/470 (65.1%)** overall.
[Example](<../examples/opencv tools/stereo_calibration_quality/README.md>)

**Stereo disparity search and support (S3-46)** derives a signed range from
calibrated depth and checks full left and right matching footprints. The
synthetic stereo pair reduces the native search from 64 to 16 disparities.
With the same masks, support increases from 60.5% to 76.9%. Both branches
recover 8 px median disparity and the narrowed branch reprojects to 3 m.
[Example](<../examples/opencv tools/stereo_disparity_search/README.md>)

**Disparity speckle removal (S3-47)** handles signed float and raw fixed-point
disparity with explicit sample units and validity. Both saved branches remove
the same 34-pixel footprint while retaining a 60-pixel feature and excluding
383 preexisting invalid pixels from the removal mask.
[Example](<../examples/opencv tools/disparity_speckles/README.md>)

**Stereo disparity evaluation (S3-48)** reports reference coverage,
absolute errors and confidence slices with separate validity and selection
controls. The synthetic full-field and regional measurements reach 80%
and 100% coverage respectively, with mean absolute errors of 1.5 and 0.5
pixels. A native SGBM/WLS comparison recovers a known 8-pixel plane with
95% coverage and below 0.02-pixel mean absolute error.
[Example](<../examples/opencv tools/disparity_reference/README.md>)

**Camera depth evaluation (S3-53)** compares aligned meter and millimeter
depths. The saved two-plane example isolates a one-pixel step displacement
with a -500 mm residual, 80 missing estimates and 80 estimates
without reference. It reaches 99.21% coverage, with 1.79% of matched pixels
outside tolerance over the whole field and 25% in the step band. A focused
test scores native stereo reprojection against a known 3 m plane.
[Example](<../examples/opencv tools/depth_reference/README.md>)

**Multi-camera rig calibration (S3-54)** uses native OpenCV 5 with explicit
capture visibility. The saved pinhole chain jointly fits three cameras with
0.028 px RMS and scores six independent target captures at 0.035 px RMS.
Focused checks cover pinhole and fisheye optics, fitted and fixed intrinsics,
meter and millimeter translations, frame closure, and a shifted-pose failure.
[Example](<../examples/opencv tools/multicamera_rig/README.md>)

**Depth-backed region reprojection (S3-55)** transfers a metric selection
between pinhole, fisheye or omnidirectional cameras. The mixed-model fixture
matches analytic placement and target Z for 2,400 retained pixels. It
reports 1,138 colliding samples, 132 target pixels hidden by measured
foreground and 11 without target-depth agreement. A downstream region
measurement consumes the exact target-grid mask.
[Example](<../examples/opencv tools/depth_region_projection/README.md>)

**Registered depth fusion (S3-56)** weights aligned depth measurements
and keeps incompatible surfaces separate. The synthetic example retains
all 128 pixels of a thin foreground strip with background disagreement.
It fuses 13,804 of 13,824 pixels at 99.86% coverage, with 0.336 mm mean
absolute error against independent truth.
[Example](<../examples/opencv tools/registered_depth_fusion/README.md>)

**Depth component measurement (S3-57)** separates touching source-grid
parts with a local depth-step limit and backprojects their visible
footprints. The synthetic example measures widths of 160, 200 and 81 mm.
A 190 mm width filter reconstructs the exact 832-pixel mask of the
widest part.
[Example](<../examples/opencv tools/depth_components/README.md>)

**Local cloud feature registration (S3-58)** matches metric neighborhoods
and fits a robust proper rigid pose. Two noisy synthetic scans have
55.6% and 57.0% in-threshold overlap, with 441 inlier pairs at 0.372 mm
RMS. The pose recovers the known translation within 0.074 mm. A
separate depth-to-cloud control checks correspondence pixels after an
exact optical-axis rotation.
[Example](<../examples/opencv tools/cloud_feature_registration/README.md>)

**Binary stereo correspondence (S3-61)** uses integer Census/Hamming
matching on the pinned OpenCV 5 build, which exposes binary matcher
constants only. A known 8-pixel shift under monotonic exposure change
is recovered exactly at 14,040 pixels using the reverse check. Native
SGBM retains 14,684 pixels with 0.000115 px MAE. Stage 3 is **61/131
(46.6%)**, with **316/470 (67.2%)** overall.
[Example](<../examples/opencv tools/binary_stereo/README.md>)

**Synchronized recorded RGB-D (S3-62)** pairs two timestamp streams on one
declared clock. The fixture finds three pairs at +2, +3 and +1 ms and skips
one unmatched frame from each stream. Metric registration maps 48 × 32 depth
into 80 × 48 color across a 40 mm baseline. The nearest surface retains its
own confidence. Each pair rejects 72 low-confidence pixels and produces a
cloud of 1,334, 1,348 or 1,348 colored points. Stage 3 is **62/131 (47.3%)**,
with **317/470 (67.4%)** overall.
[Example](<../examples/opencv tools/recorded_rgbd/README.md>)

**Stereo exposure and color consistency (S3-63)** fits a right-to-left
photometric transform using matched samples from only the top of an ideal
calibrated pair. On 9,540 held-out pixels, StereoBM coverage rises from
95.24% to 98.11% and disparity MAE falls from 0.0851 px to 0.0356 px.
Both runs use identical search parameters and support masks. Stage 3 is
**63/131 (48.1%)**, with **318/470 (67.7%)** overall.
[Example](<../examples/opencv tools/stereo_color/README.md>)

**Calibrated depth silhouette measurement (S3-64)** fits a metric rectangle
on a tilted support plane and measures the median perpendicular height.
The two analytic parts have length and width errors below 1 mm. All 57
removed boundary pixels are flagged, and low boundary coverage withholds
dimensions. Stage 3 is **64/131 (48.9%)**, with **319/470 (67.9%)** overall.
[Example](<../examples/opencv tools/depth_silhouette/README.md>)

**Metric scene-scale recovery (S3-65)** aligns the four-view unitless
reconstruction to a surveyed frame with a proper similarity transform.
The recovered scale is 0.179974 m per reconstruction unit versus 0.180000 m
known. Nine of ten training anchors agree. Eight independent targets have
0.740 mm RMS and 1.234 mm maximum error. Rescaled camera poses preserve
reprojections. Stage 3 is **65/131 (49.6%)**, with **320/470 (68.1%)** overall.
[Example](<../examples/opencv tools/scene_scale/README.md>)

**Stereo depth consistency across baselines (S3-66)** restores raw
left-camera coordinates from each rectification and compares registered
depths by consensus. Three calibrated baselines retain 15,944 reference
pixels, with zero error in the synthetic control. Consensus recovers
72 additional pixels relative to Nearest and withholds 36 equal votes.
Stage 3 is **66/131 (50.4%)**, with **321/470 (68.3%)** overall.
[Example](<../examples/opencv tools/multi_baseline_depth/README.md>)

**Measured-fringe phase unwrapping (S3-67)** uses the native OpenCV
histogram and inverse-reliability bindings. Two regions separated by
shadows recover independent offsets of −3 and +4 cycles. All 8,127
illuminated pixels agree with the synthetic reference at 0.0000106 rad
RMS error. Stage 3 is **67/131 (51.1%)**, with **322/470 (68.5%)** overall.
[Example](<../examples/opencv tools/phase_unwrap/README.md>)

**Metric silhouette pose tracking (S3-68)** uses OpenCV RAPID edge
correspondences and a normal-direction reprojection fit. Across 12 decoded
frames the known object pose agrees within 0.99 mm and 0.34° with
0.13 px maximum reprojection RMS. A blank frame stops pose output and
the tracker resumes with a seed after reset. Stage 3 is **68/131 (51.9%)**,
with **323/470 (68.7%)** overall.
[Example](<../examples/opencv tools/silhouette_tracking/README.md>)

**Metric pose from RGB-D templates (S3-69)** trains two calibrated views
and selects the quarter-turn orientation in a separate capture with changed
position and lighting. All 41 metric anchors agree with 0.48 px reprojection
RMS and 0.43 mm translation error. Tests withhold poses on confidence failures
and reject mismatched calibration, registration and capture tickets. Stage 3
is **69/131 (52.7%)**, with **324/470 (68.9%)** overall.
[Example](<../examples/opencv tools/linemod_pose/README.md>)

**Coded target rig calibration (S3-70)** detects 28 training views of a
surveyed irregular ArUco layout. Synchronized camera pairs see complementary
IDs. Partial-view adjustment estimates the rig from the measured corners,
with 0.55 mm maximum translation error. Six independent target poses include
A-to-C closure and give 0.59 px held-out RMS over 12 predictions. Stage 3 is
**70/131 (53.4%)**, with **325/470 (69.1%)** overall.
[Example](<../examples/opencv tools/coded_multicamera_rig/README.md>)

**Depth-fusion trajectory estimation (S3-71)** composes depth odometry and
checks each proposed pose against a fixed TSDF surface before integrating.
The synthetic replay anchors the first valid exposure and tracks 9 of 10
frames, recovering after a missing exposure. Maximum translation error is
1.11 mm and rotation error is 0.17°. Stage 3 is **71/131 (54.2%)**, with
**326/470 (69.4%)** overall.
[Example](<../examples/opencv tools/depth_trajectory/README.md>)

**Quasi-dense stereo correspondence (S3-72)** propagates native feature
matches and applies signed disparity, footprint and reverse checks. Both
directions retain 22,384 correspondences per pair and 72.2% of the
reference-visible pixels. Three accepted pixels exceed 0.5 px disparity
error per direction. Both signed baselines recover 1.5 m and 3.0 m planes.
Stage 3 is **72/131 (55.0%)**, with **327/470 (69.6%)** overall.
[Examples](<../examples/opencv tools/quasi_dense_stereo/README.md>)

**Time-of-flight depth cleanup (S3-73)** rejects low confidence, flying-pixel
candidates and isolated depth outliers while keeping the original depth and
capture metadata. Across three synthetic recording frames it rejects 84
labeled artifacts, identifies 18 original holes and reconstructs 16,026
unchanged samples, including a real step and a supported narrow feature.
Stage 3 is **73/131 (55.7%)**, with **328/470 (69.8%)** overall.
[Example](<../examples/custom tools/tof_depth_cleanup/README.md>)

**Sparse pixel-to-point backprojection (S3-74)** lifts ordered pixels into
the optical frame of a calibrated depth camera. The report resolves each
request to its source pixel and XYZ or a rejection reason. The synthetic
step example recovers five points from seven requests, retains the duplicate
and flags the hole and out-of-frame request. Stage 3 is **74/131 (56.5%)**,
with **329/470 (70.0%)** overall.
[Example](<../examples/opencv tools/sparse_depth_backprojection/README.md>)

**Metric depth encoding (S3-75)** round-trips typed float and unsigned 16-bit
depth with explicit scale, invalid codes, and range policy. A six-band test
clamps 1,536 samples and decodes 3,840 valid depths. The in-range maximum
absolute error is 0.48828125 mm at a step of 0.9765625 mm.
Stage 3 is **75/131 (57.3%)**, with **330/470 (70.2%)** overall.
[Example](<../examples/opencv tools/metric_depth_encoding/README.md>)

**Registered RGB-D pose warping (S3-76)** transforms a registered frame into
a new optical frame with OpenCV's `warpFrame`. A synthetic two-depth view
checks destination Z, color, coverage and source pixel ownership, including
20 cells where the foreground occludes the background.
Stage 3 is **76/131 (58.0%)**, with **331/470 (70.4%)** overall.
[Example](<../examples/opencv tools/rgbd_pose_warp/README.md>)

**Point-cloud octree queries (S3-77)** return original row indices and metric
distances for KNN and inclusive radius queries. An imported colored PLY
checks both search modes, coincident samples and cube boundaries. A
16,000-point coincident cloud at depth 20 verifies 36 retained index bytes
per point. The deployed block uses the exact sparse implementation while the
native constructor and KNN provenance need separate qualification.
Stage 3 is **77/131 (58.8%)**, with **332/470 (70.6%)** overall.
[Example](<../examples/custom tools/cloud_octree_query/README.md>)

**Random and farthest-point cloud sampling (S3-78)** supplies seeded
selection with count or fraction limits, spacing controls and exact source
row provenance. On the colored PLY example, a 20-point farthest sample
reduces the maximum nearest-sample distance from 534.12 mm to 160 mm
compared with the equal-budget random sample at seed 71.
Stage 3 is **78/131 (59.5%)**, with **333/470 (70.9%)** overall.
[Example](<../examples/custom tools/cloud_sampling/README.md>)

**Representative-point voxel sampling (S3-79)** extends the existing voxel
block with X/Y/Z spacing and the nearest measured row to each group
centroid. The saved colored PLY checks 11 points in six voxels, boundary
coordinates, equal-distance ties and preserved source attributes.
Stage 3 is **79/131 (60.3%)**, with **334/470 (71.1%)** overall.
[Example](<../examples/custom tools/voxel_representatives/README.md>)

**Radius and statistical cloud outlier rejection (S3-80)** uses bounded
neighborhood batches with metric radius counts or nearest-neighbor
statistics. Both modes reject six known noise points in a 204-point PLY
and retain all 198 measured surface points, including the folded flange
and exposed corners. Stage 3 is **80/131 (61.1%)**, with **335/470 (71.3%)**
overall.
[Example](<../examples/custom tools/cloud_outlier_rejection/README.md>)

**Euclidean cloud clustering (S3-81)** groups original XYZ rows using
an inclusive metric radius and rejects components by point count or
longest XYZ axis extent. The tray PLY separates three pads, rejects two
stray points and a long edge, and preserves the row IDs and attributes.
Stage 3 is **81/131 (61.8%)**, with **336/470 (71.5%)** overall.
[Example](<../examples/custom tools/cloud_clustering/README.md>)

**Normal-based cloud region growing (S3-82)** segments touching surfaces
using radius links, unsigned normal angle and local PCA curvature. A 50-row
folded surface separates into two 25-row regions at 20°. Applying a 0.05
curvature limit leaves ten seam rows unassigned. The shipped block uses a
bounded fallback on the pinned wheel. Stage 3 is **82/131 (62.6%)**, with
**337/470 (71.7%)** overall.
[Example](<../examples/custom tools/cloud_region_growing/README.md>)

**Robust plane and sphere fitting (S3-83)** estimates one metric surface
using seeded, bounded RANSAC and refines the fit on its consensus. The two
PLYs recover 63 plane and 72 sphere inliers through labeled clutter. The
block reports coefficients, full-cloud residuals and original row IDs.
Stage 3 is **83/131 (63.4%)**, with **338/470 (71.9%)** overall.
[Example](<../examples/custom tools/cloud_model_fitting/README.md>)

**Local cloud normals and curvature (S3-84)** shares the bounded
neighborhood PCA used for region growing. The 321-row fixture verifies
zero curvature on a plane, positive curvature and outward normals on a
sphere, and eight unusable fits. The accepted cloud and aligned curvature
feed directly into region growing. Stage 3 is **84/131 (64.1%)**, with
**339/470 (72.1%)** overall.
[Example](<../examples/custom tools/cloud_surface_quality/README.md>)

**OBJ point-cloud interchange (S3-85)** adds ASCII OBJ to the existing
cloud file blocks. The profiled OBJ layout preserves ordered XYZ, aligned
unit normals, normalized RGB, units and frame. Native OpenCV exchange passes
for aligned OBJ and PLY. The app codec rejects malformed rows and preserves
float32 precision on export. Stage 3 is **85/131 (64.9%)**, with **340/470
(72.3%)** overall.
[Example](<../examples/custom tools/cloud_obj_interchange/README.md>)

**Triangle mesh interchange (S3-86)** loads and saves triangulated OBJ
and PLY while preserving face winding, normals, RGB, texture coordinates,
units and frame. Independently indexed OBJ attributes are aligned by
splitting vertices at seams. Native OpenCV reads both exported formats.
Stage 3 is **86/131 (65.6%)**, with **341/470 (72.6%)** overall.
[Example](<../examples/custom tools/mesh_interchange/README.md>)

**Calibrated mesh projection (S3-87)** uses native color and depth
rasterizers after frustum clipping on a rectified pinhole grid. The
saved overlapping triangles match independent ray intersections for
coverage, color, metric camera Z and winding. Stage 3 is **87/131
(66.4%)**, with **342/470 (72.8%)** overall.
[Example](<../examples/opencv tools/mesh_projection/README.md>)

**Cloud-to-cloud dimensional comparison (S3-88)** checks both ways
between aligned metric scans. It reports overlap, signed deviations
along reliable reference normals, and positive and negative tolerance
failures. The controlled scans share 30 matches and expose three
dimensional defects, two missing reference rows and one extra measured
row. Stage 3 is **88/131 (67.2%)**, with **343/470 (73.0%)** overall.
[Example](<../examples/custom tools/cloud_dimensional_comparison/README.md>)

**Scan-to-mesh inspection (S3-89)** measures exact closest points on
reference triangles. It distinguishes open boundaries, unsupported
measurements and signed deviations using reference winding. The
controlled scan verifies two defects, two boundary rows and one
unsupported row. Stage 3 is **89/131 (67.9%)**, with **344/470 (73.2%)**
overall.
[Example](<../examples/custom tools/scan_mesh_comparison/README.md>)

**ICP registration diagnostics (S3-90)** adds directional overlap, reciprocal
row pairs, Euclidean and point-to-plane errors, and a local pose constraint
check to the native refinement block. The controlled curved scans recover a
known pose from 288 shared points. A stricter overlap gate and a full-overlap
plane both withhold their poses. Stage 3 is **90/131 (68.7%)**, with
**345/470 (73.4%)** overall. Continue with ranking and deduplicating refined
PPF hypotheses (S3-91).
[Example](<../examples/opencv tools/icp_registration/README.md>)

**PPF hypothesis refinement and ranking (S3-91)** checks bounded native
candidates with local ICP and independent coverage and fit errors. Two
occluded panel instances were recovered in a cluttered scene and the fit
with more geometric support rose above the vote leader. Duplicate
suppression keeps the best-supported pose in each nearby group. Stage 3 is
**91/131 (69.5%)**, with **346/470 (73.6%)** overall. Next is merging
registered scans (S3-92).
[Example](<../examples/opencv tools/ppf_surface_ranking/README.md>)

**Registered scan merge (S3-92)** combines mixed-unit positioned clouds in
one named frame and rotates retained normals. Append preserves observations.
Overlap suppression gives priority to earlier scans and keeps per-scan
source rows, image grids and tickets accessible. The fixture verifies eight
retained rows from 11 measurements. Stage 3 is **92/131 (70.2%)**, with
**347/470 (73.8%)** overall. Next is colored TSDF fusion (S3-93).
[Example](<../examples/custom tools/cloud_scan_merge/README.md>)

**Colored TSDF fusion (S3-93)** packs registered color, depth, pose and
confidence into each view and integrates a bounded fixed color volume.
The painted panel fixture fuses three camera poses, excludes 802
low-confidence samples and recovers the known red, blue and black patches.
Over 99% of the points are within one 12.5 mm voxel of the analytic plane.
Stage 3 is **93/131 (71.0%)**, with **348/470 (74.0%)** overall. Next is
independently posed volume raycasts (S3-94).
[Example](<../examples/opencv tools/colored_tsdf_fusion/README.md>)

**Independently posed TSDF raycasting (S3-94)** renders depth, camera-axis
normals and validity into a supplied pinhole view. The color volume also
renders RGB. The analytic target fixture recovered 5,803 valid rays on a
separate 112×68 grid and matched its solid paint patches. Stage 3 is
**94/131 (71.8%)**, with **349/470 (74.3%)** overall. Next is bounded hashed
and growing volumes (S3-95).
[Example](<../examples/opencv tools/colored_tsdf_fusion/tsdf_target_raycast.json>)

**Bounded HashTSDF growth (S3-95)** reserves block envelopes before
integration and verifies extracted points against admitted measurements.
The six-view sweep extends the sampled plane to X = 2.22 m with 180
reserved blocks. Seed-only mode reaches X = 0.42 m, and a 160-block cap
rejects the final view while retaining earlier geometry. Stage 3 is
**95/131 (72.5%)**, with **350/470 (74.5%)** overall. Next is binary and
organized PCD interchange (S3-96).
[Example](<../examples/opencv tools/hash_tsdf_growth/README.md>)

**Binary and organized PCD interchange (S3-96)** preserves XYZ, aligned
RGB and normals, acquisition viewpoint and original pixel positions.
Export can rebuild the grid with NaN sentinels at missing pixels. PCL 1.15.1
read and wrote both ASCII and uncompressed binary in the exchange tests.
Stage 3 is **96/131 (73.3%)**, with **351/470 (74.7%)** overall.
Next is discontinuity-aware organized surface meshing (S3-97).
[Example](<../examples/custom tools/organized_pcd/README.md>)

**Discontinuity-aware organized surface meshing (S3-97)** builds local
triangles from calibrated depth or an organized cloud. The step fixture
keeps a missing oval open and removes 54 cross-step triangles with the
tight depth-jump limit. Source pixels remain recoverable from UV and the
reported grid dimensions. Stage 3 is **97/131 (74.0%)**, with
**352/470 (74.9%)** overall. Next is oriented cloud extents and pose (S3-98).
[Example](<../examples/custom tools/organized_depth_mesh/README.md>)

**Oriented cloud extents and pose (S3-98)** measures the XYZ box along
qualified PCA or supplied reference axes and emits a metric rigid pose.
The rotated cuboid recovers **82 × 34 × 13 mm**. Symmetric samples
withhold the PCA pose, while a fixture rotation gives valid cube extents.
Stage 3 is **98/131 (74.8%)**, with **353/470 (75.1%)** overall.
Next is typed per-point inspection attributes (S3-99).
[Example](<../examples/custom tools/oriented_cloud_extents/README.md>)

**Per-point inspection attributes (S3-99)** carries intensity,
confidence and original row IDs through PLY/PCD exchange, cloud
selection, sampling and scan merging. The two-scan example retains
three representatives, including one with missing intensity. PCL
1.15.1 preserved the values during ASCII and binary PCD conversion.
Stage 3 is **99/131 (75.6%)**, with **354/470 (75.3%)** overall.
Next is multi-plane detection on an organized depth grid (S3-100).
[Example](<../examples/custom tools/cloud_inspection_attributes/README.md>)

**Organized multi-plane detection (S3-100)** wraps OpenCV `findPlanes`
and verifies retained plane memberships against metric equations.
An analytic depth scan distinguishes frontal and tilted planes, a
curved foreground part, and invalid pixels.
Stage 3 is **100/131 (76.3%)**, with **355/470 (75.5%)** overall. Next is metric transforms
from matched 3D points (S3-101).
[Example](<../examples/opencv tools/organized_plane_detection/README.md>)

**Metric matched transforms (S3-101)** fit translation, rigid, similarity
and affine models from metric landmark pairs. A mixed-unit example verifies
21 matches per model and excludes five deliberately mismatched rows.
The block preserves frame and unit labels and reports verified geometric
residuals. Stage 3 is **101/131 (77.1%)**, with **356/470 (75.7%)** overall.
Next is registered texture projection on meshes (S3-102).
[Example](<../examples/opencv tools/matched_3d_transforms/README.md>)

**Registered camera texture baking (S3-102)** maps a calibrated image into
non-overlapping mesh UVs and validates source pixels against native camera
depth. The two-panel example verifies occlusion, perspective, and bilinear
support while preserving all mesh attributes. Stage 3 is **102/131 (77.9%)**,
with **357/470 (76.0%)** overall. Next is bounded tiled processing for large
inspection clouds (S3-103).
[Example](<../examples/opencv tools/mesh_texture/README.md>)

**Tiled PLY radius filtering (S3-103)** processes large scans using a
disk-backed index and metric halo windows. The filter streams neighborhood
reductions and preserves source order and IDs on binary PLY export. A
2,073,601-row analytic grid verified the exact global count and a peak
window of 1,331 points. Stage 3 is **103/131 (78.6%)**, with **358/470
(76.2%)** overall. Next is recorded point-cloud sequence replay (S3-104).
[Example](<../examples/custom tools/tiled_cloud_radius/README.md>)

**Recorded point-cloud replay (S3-104)** reads one scan at a time from a
bounded ordered manifest. The mixed-format example preserves exact capture
timestamps, frames, units, and source IDs through batching and unbatching.
Stage 3 is **104/131 (79.4%)**, with **359/470 (76.4%)** overall. Next is
virtual point-cloud sections and profiles (S3-105).
[Example](<../examples/custom tools/recorded_cloud_sequence/README.md>)

**Virtual point-cloud sections (S3-105)** select pose-aligned slabs and
report metric widths, signed distances and coverage. The rotated channel
example verifies two known sections, one with a missing bin, and traces
extrema to the original point rows. Stage 3 is **105/131 (80.2%)**, with
**360/470 (76.6%)** overall. Next is surface flatness and height against a
datum (S3-106).
[Example](<../examples/custom tools/cloud_sections/README.md>)

**Datum-relative surface measurement (S3-106)** evaluates signed heights,
datum-parallel peak-to-valley and coverage in a fixed metric footprint.
The controlled scans distinguish a 4 mm uniform lift from a 6 mm warp
with missing coverage. Stage 3 is **106/131 (80.9%)**, with **361/470
(76.8%)** overall. Next is triangle mesh validity and measurement (S3-107).
[Example](<../examples/custom tools/cloud_datum/README.md>)

**Triangle mesh validity and measurement (S3-107)** reports indexed topology
defects, triangle area and the qualified volume of a single convex shell.
Known fixtures check an 80 × 40 × 20 mm box, one missing lid and one
nonmanifold edge. Stage 3 is **107/131 (81.7%)**, with **362/470 (77.0%)**
overall. Next is mesh simplification for bounded review (S3-108).
[Example](<../examples/custom tools/mesh_validity/README.md>)

**Mesh simplification for bounded review (S3-108)** reduces an indexed mesh
under a two-way displacement bound, preserving free edges and retained vertex
attributes. The crowned panel falls from 544 to 220 faces and retains every
perimeter and cutout edge. Stage 3 is **108/131 (82.4%)**, with **363/470
(77.2%)** overall. Next is refining imperfect calibration-target geometry
(S3-109).
[Example](<../examples/custom tools/mesh_simplification/README.md>)

**Refine imperfect calibration-target geometry (S3-109)** fits shared
target coordinates and verifies held-out pixels outside the pose solve. In
the synthetic example, release reduces holdout RMS from 0.730 to 0.037 px
while retaining the measured 121.2 mm scale baseline. Stage 3 is
**109/131 (83.2%)**, with **364/470 (77.4%)** overall. Next is marker-aware
and oversized checkerboard detection (S3-110).
[Example](<../examples/opencv tools/refine_calibration_target/README.md>)

**Marker-aware and oversized checkerboard detection (S3-110)** recovers
the marked origin and signed physical IDs from complete and partial grids.
Independently projected corners verify the same identities across a crop,
rotation and perspective change. Stage 3 is **110/131 (84.0%)**, with
**365/470 (77.7%)** overall. Next is reproducible perturbed cloud fixtures
(S3-111).
[Example](<../examples/opencv tools/marked_checkerboard/README.md>)

**Reproducible perturbed cloud fixtures (S3-111)** emit the exact rigid
pose and point correspondences alongside clean and noisy scans. The
example recovers the generated pose within 0.20 mm and 0.030 degrees,
traces sampled rows and verifies pass and fail tolerances. Stage 3 is
**111/131 (84.7%)**, with **366/470 (77.9%)** overall. Next is organizing
an angular scanner cloud into a range image (S3-112).
[Example](<../examples/custom tools/perturbed_cloud_fixture/README.md>)

**Calibrated scanner range images (S3-112)** bin metric radial distances
with intensity, source row IDs and return counts. A seam-crossing fixture
verifies a calibrated scanner pose, nonuniform elevation and three return
policies. Stage 3 is **112/131 (85.5%)**, with **367/470 (78.1%)** overall.
Next is registration of non-overlapping camera views (S3-113).
[Example](<../examples/custom tools/scanner_range_image/README.md>)

**Registration of non-overlapping camera views (S3-113)** fits fixed
camera pairs from different point subsets of a shared target. The
pinhole and mixed pinhole–fisheye branches achieve about 0.045 px RMS on
held-out captures. A 9 mm shift in the held-out mixed pair fails at 8.72 px.
Stage 3 is **113/131 (86.3%)**, with **368/470 (78.3%)** overall.
Next is three-camera collinear rectification (S3-114).
[Example](<../examples/opencv tools/nonoverlap_camera_registration/README.md>)

**Three-camera collinear rectification (S3-114)** aligns three calibrated
pinhole views to one horizontal grid and emits separate signed Q matrices.
The synthetic example verifies both baseline row fits and measures dense
depth at 24.6 mm and 13.7 mm RMSE on a 1.15 m plane. Stage 3 is
**114/131 (87.0%)**, with **369/470 (78.5%)** overall. Next is cylindrical
surface and bore measurement from a point cloud (S3-115).
[Example](<../examples/opencv tools/collinear_stereo/README.md>)

**Point-cloud cylinder and bore measurement (S3-115)** fits partial
walls, returns a metric axis pose, and separates supporting scan rows.
The original fixtures recover the 42 mm shaft and 25 mm bore within
0.04 mm and reject inadequate geometry. Stage 3 is **115/131 (87.8%)**,
with **370/470 (78.7%)** overall. Next is inverse rectification for
projector patterns (S3-116).
[Example](<../examples/custom tools/cloud_cylinder/README.md>)

**Projector pattern inverse rectification (S3-116)** maps the calibrated
projector raster into an ideal pattern with a validity mask and sampled
reprojection checks. Six synthetic fiducials land within 0.02 pixels
of expected positions on an independently modeled target. Stage 3 is
**116/131 (88.5%)**, with **371/470 (78.9%)** overall. Next is camera
projection matrix inspection (S3-117).
[Example](<../examples/opencv tools/projector_inverse_rectification/README.md>)

**Camera projection matrix inspection (S3-117)** recovers camera
intrinsics and pose from a scaled projection and checks independent image
points. The synthetic example returns the known camera center and field
of view with eight positive-depth checks below 2e-12 px RMS. Stage 3 is
**117/131 (89.3%)**, with **372/470 (79.1%)** overall. Next is planar
camera motion recovery from image pairs (S3-118).
[Example](<../examples/opencv tools/projection_matrix/README.md>)

**Planar camera motion from image pairs (S3-118)** retains the visible
alternatives of a calibrated homography. An anchored synthetic image
pair recovers one metric pose with 0.131 mm translation and 0.0047 degree
rotation error. Stage 3 is **118/131 (90.1%)**, with **373/470 (79.4%)**
overall. Next is custom ArUco dictionary creation and qualification (S3-119).
[Example](<../examples/opencv tools/planar_camera_motion/README.md>)

**Custom ArUco dictionary qualification (S3-119)** saves seeded marker
codewords, measures rotational Hamming distances and verifies the
correction budget. The example decodes an ordered grid and corrects
two flipped bits at the configured boundary. Stage 3 is
**119/131 (90.8%)**, with **374/470 (79.6%)** overall. Next is recovery
of partially visible ArUco boards (S3-120).
[Example](<../examples/opencv tools/custom_aruco_dictionary/README.md>)

**Partial ArUco board recovery (S3-120)** fits a calibrated pose from
directly decoded board IDs and checks rejected candidates against the
projected geometry and dictionary. The saved 6 × 6 dictionary fixture
matches five of six IDs after recovering marker 7. Foreign marker 42
covers marker 12 and is excluded. The five-marker fit has 0.240 px RMS
reprojection error and 0.262 mm translation error against synthetic truth.
3D coverage is **120/131 (91.6%)**, with **375/470 (79.8%)** overall.
Next is filtering independently supplied stereo disparity (S3-121).

**External stereo disparity filtering (S3-121)** smooths imported
fixed-point and float disparity with a rectified left guide and optional
right-view consistency. Missing samples are excluded from smoothing.
The synthetic 8-to-16 px disparity step has 0.0045 px mean absolute error
with guide-only filtering and 0.0092 px on accepted paired results.
The paired run excludes the occlusion and projected right-view hole.
3D coverage is **121/131 (92.4%)**, with **376/470 (80.0%)** overall.
Next is diagnosing binary stereo correspondence costs (S3-122).

**Binary stereo cost diagnostics (S3-122)** exposes the full disparity cost
curve at selected rectified pixels. The center descriptor matches the dense
matcher; mean, symmetric and star Census use the same footprint checks.
In the saved example, the textured probe has a unique zero-cost minimum
at 8 px, the flat probe ties across all 16 disparities, and the masked
occlusion leaves only four supported candidates and withholds a match.
3D coverage is **122/131 (93.1%)**, with **377/470 (80.2%)** overall.
Next is nonrigid depth reconstruction (S3-123).

**Fixed-view deforming depth tracking (S3-123)** uses registered guide
images and calibrated camera-Z to reconstruct visible material samples.
The synthetic sheet bends and moves sideways. The worst reconstructed
frame measures 0.55 mm RMS against the analytic XYZ reference. The drop
withholds the cloud, and the following frame recovers using the original
reference. Explicit reset captures a new reference and material grid.
3D coverage is **123/131 (93.9%)**, with **378/470 (80.4%)** overall.
Next is metric reconstruction from wide-angle stereo (S3-124).

**Metric omnidirectional stereo (S3-124)** runs OpenCV's native stereo
reconstruction for perspective and longitude/latitude grids. The block
checks remapped support in both views and triangulates metric XYZ from
the disparities in pixels. Both branches retain over 70,000 supported
samples at or below 15 px, with exact color links to the rectified left
image. On the synthetic background plane, the 90th-percentile XYZ errors
are 35 mm for perspective and 82 mm for longitude/latitude.
3D coverage is **124/131 (94.7%)**, with **379/470 (80.6%)** overall.
Next is external sparse reconstruction import (S3-125).

**Bundler sparse reconstruction import (S3-125)** reads camera models,
camera-to-world and world-to-camera poses, and colored points with their
original indices. The example scales four registered camera poses and
42 points from a measured 0.4 m baseline. All 42 points project to the
expected held-out pixels. The importer audits the 117 source observations
and reports malformed or unsupported inputs explicitly.
3D coverage is **125/131 (95.4%)**, with **380/470 (80.9%)** overall.
Next is random-pattern calibration targets (S3-126).

**Random-pattern calibration targets (S3-126)** render a repeatable planar
pattern at a known physical size. The detector uses SIFT, reciprocal matching
and a robust homography to identify visible landmarks. Its accepted point
connectors feed the existing calibrated pose block. The example verifies
stable labels across two cropped, partly covered views and independently
reprojects 24 target points hidden by the covers.
3D coverage is **126/131 (96.2%)**, with **381/470 (81.1%)** overall.
Next is calibration capture coverage and parameter stability (S3-127).

**Calibration capture coverage and parameter stability (S3-127)** adds
feature-center occupancy, target-normal and board-depth diversity to the
pinhole fit report. The audit compares independent fits on the same rays and
qualifies each on a held-out target. Both varied synthetic capture sets fill
48 cells, with held-out RMS below 0.06 pixels. The low-RMS near-frontal
control fills just six cells and fails the image, edge, tilt and depth checks.
3D coverage is **127/131 (96.9%)**, with **382/470 (81.3%)** overall.
Next is uncertainty for calibrated image measurements (S3-128).

**Calibrated measurement uncertainty (S3-128)** propagates correlated pixel,
pose and pinhole-lens uncertainty through projection derivatives. The block
reports planar endpoints, distance, endpoint covariance and a central
first-order interval. The nominal 95% interval covered 95.1% of 24,000
independent synthetic perturbations. Five held-out recorded chessboard
observations compare against nominal square spacing and document the limits
of the pixel-only model.
3D coverage is **128/131 (97.7%)**, with **383/470 (81.5%)** overall.
Next is the native spatial line fitting adapter (S3-129).

**Native XYZ line fitting (S3-129)** wraps all six OpenCV loss choices and
outputs radial support, projected segment endpoints and original row IDs.
A reference pose can resolve direction. The synthetic 179 mm control recovers
all 120 labeled support rows and excludes 22 clutter rows using Welsch.
The same data fail the support gate with least squares.
3D coverage is **129/131 (98.5%)**, with **384/470 (81.7%)** overall.
Next is wide-angle object pose (S3-130).

**Wide-angle object pose (S3-130)** uses native fisheye PnP and RANSAC
or a forward-ray Mei omnidirectional path. It verifies original pixel
residuals, reclassifies RANSAC proposals and refines with the source lens.
Both synthetic views recover all 54 true pairs, reject the eight injected
mismatches and omit the unsupported ray. Five withheld points per camera
reproject within 0.041 pixels.
3D coverage is **130/131 (99.2%)**, with **385/470 (81.9%)** overall.
**Independently calibrated relative pose (S3-131)** fits a native essential
matrix from separately unprojected camera rays and checks cheirality,
minimum parallax and reprojection in both original pixel grids. Saved
pinhole and mixed pinhole–fisheye projects recover exactly 84 and 83
known inliers out of 96 pairs each, with baseline direction error below
0.011 degrees in both cases. A measured baseline sets the units of the
translation and cloud. Otherwise both are unitless. Stage 3 is
**131/131 (100.0%)** complete, with **386/470 (82.1%)** overall. Next is
gradient-based image quality (S4-08).

**Gradient-based image quality (S4-08)** compares aligned 8-bit images
with the native GMSD operator. The block reports grayscale or per-channel
deviation and preserves the similarity map and its half-resolution
coordinates. A mask or region can limit the score. The example orders
identical (0.000), Gaussian-blurred (0.221) and noisy (0.340) images by
deviation. Selected contrib coverage is **21/102 (20.6%)**, with **387/470
(82.3%)** overall. Next is color and radial perceptual hashes (S4-10).

**Color and radial perceptual hashes (S4-10)** extend image hashing with
native color-moment float64 coefficients and radial-variance uint8
coefficients. The new comparator distinguishes a maximum distance from
a minimum similarity, verifies method and settings compatibility, and
rejects degenerate radial comparisons. Two saved projects check identical,
rotated, resampled and changed parts. Selected contrib coverage is
**22/102 (21.6%)**, with **388/470 (82.6%)** overall. Next is gray-world
white balance (S4-12).

**Gray-world white balance (S4-12)** wraps native xphoto correction and
preserves 8-bit and 16-bit color. Saturation filtering and a wired mask
or region limit gain estimation while the correction applies to the
whole image. Two saved projects recover equal channel values on
synthetic neutral patches when saturated objects are excluded. A failed
estimate with missing channel support emits no corrected image.
Selected contrib coverage is **23/102 (22.5%)**, with **389/470 (82.8%)**
overall. Next is fast global smoothing (S4-13).

**Fast global edge-preserving smoothing (S4-13)** adds a native solver
for source-guided or separately registered filtering, with typed output
and mask/region write selection. On the synthetic target, a registered
color guide reduces a noisy sample's RMS error from 10.953 to 0.000
and retains the 130-level step. Source-guided smoothing reduces RMS
error to 5.263. Selected contrib coverage is **24/102 (23.5%)**, with
**390/470 (83.0%)** overall. Next is joint bilateral filtering (S4-14).

**Joint bilateral filtering (S4-14)** adds native joint and self-guided
filtering with mixed input depths, a configurable border and selected
output writes. An 8-bit color guide reduces the RMS error of the
synthetic 16-bit target from 2,188.6 to 191.8 with step and stripe contrast errors of about 61 and 198 levels, respectively. Selected
contrib coverage is **25/102 (24.5%)**, with **391/470 (83.2%)**
overall. Next is rolling guidance filtering (S4-15).

**Rolling guidance filtering (S4-15)** wraps the native iterative
smoother with selected writes and typed output. For the constant border
mode, each pass uses explicit zero padding and filters the original
signal with the updated guide. In the synthetic plate fixture, four
passes reduce flat-area texture variation from 18.26 to 0.27 levels,
with measured outline and cutout contrasts of 118.04 and 93.08.
Selected contrib coverage is **26/102 (25.5%)**, with **392/470 (83.4%)**
overall. Next is extended inpainting (S4-16).

**Extended inpainting (S4-16)** adds FSR Fast, FSR Best and bounded
Shift Map through the native xphoto API. The block preserves alpha and
measured pixels and identifies synthesized pixels on a repair mask.
Both frequency profiles use 8-bit working samples and return the
source dtype. On the synthetic periodic surface, masked RMS error
falls from 115.19 to 1.03, 1.10 and 0.19 for the three methods.
Selected contrib coverage is **27/102 (26.5%)**, with **393/470 (83.6%)**
overall. Next is DCT denoising (S4-17).

**DCT denoising (S4-17)** exposes noise sigma and patch size with optional
region and mask writes. Overlapping tiles bound native patch storage and cover
the final row and column. The seeded color fixture reduces whole-image RMS
error from 12.04 to 4.03 and retains a 90.05-level measured step against a
90-level reference. Selected contrib coverage is **28/102 (27.5%)**, with
**394/470 (83.8%)** overall. Next is fast line detection (S4-18).

**Fast line detection (S4-18)** adds directed segments, reusable line
collections and drawable arrows. Both native Canny and precomputed-edge
modes recover the fixture's horizontal, vertical and diagonal edges while
preserving source pixels, frame, pyramid and ticket metadata. Selected contrib
coverage is **29/102 (28.4%)**, with **395/470 (84.0%)** overall. Next is
compact binary descriptors (S4-19).

**Compact binary descriptors (S4-19)** computes BRIEF and FREAK at wired
keypoints. Records preserve original row indices, tickets and spatial context
through native border filtering. The shared Hamming matcher found 50 correct
BRIEF matches and 40 correct FREAK matches on a translated and brightness-shifted
fixture. Selected contrib coverage is **30/102 (29.4%)**, with
**396/470 (84.3%)** overall. Next is dense local descriptors (S4-20).

**Dense local descriptors (S4-20)** adds DAISY sampling on a regular grid
or at wired keypoints. It preserves source image, ticket and spatial context,
with bounded descriptor and histogram sizes. The L2 matcher recovered all
63 translated lattice points with zero false matches in the fixture.
Selected contrib coverage is **31/102 (30.4%)**, with **397/470 (84.5%)**
overall. GSoC foreground (S4-21) is shipped. Next is Dual TV-L1 flow (S4-22).

**Dual TV-L1 optical flow (S4-22)** adds native solver controls, optional
initialization from the preceding forward field and independent reverse
estimation for confidence checks. Both Dual TV-L1 and Farneback recovered
the five-right, three-up patch motion with mean endpoint errors below 0.01
pixel on the selected interior. Selected contrib coverage is
**32/102 (31.4%)**, with **398/470 (84.7%)** overall. Next is DeepFlow (S4-23).

**DeepFlow (S4-23)** uses the pinned Python solver defaults and the
shared two-direction agreement outputs. On the final pair, mean endpoint
error was 0.0473 pixels across 406 visible points. All visible points
agreed at 0.05 pixels. The same check flagged 580 of 1,110 occluded
points, with 530 hidden points still marked consistent. Selected contrib
coverage is **33/102 (32.4%)**, with **399/470 (84.9%)** overall.
Next is Dense RLOF (S4-24).

**Dense RLOF (S4-24)** adds fixed and cross support, geodesic, EPIC and RIC
interpolation, and shared round-trip diagnostics. The replay moves a color
texture three pixels right and two pixels down. Mean endpoint error is 0.00140
pixels with fixed support and 0.00086 pixels with cross support. Both modes
agree on all 3,456 selected pixels within 0.10 pixel. Selected contrib coverage
is **34/102 (33.3%)**, with **400/470 (85.1%)** overall. Next is WeChat QR decoding
(S4-25).

**WeChat QR (S4-25)** provides a model-free path and optional detection and
super-resolution ONNX models pinned by SHA-256. The one-pixel and low-contrast
fixtures contain three distinct label instances over two images. The modeled
reader recovered all three, the model-free WeChat path recovered two, and the
standard QR multi-read recovered zero on this fixture. Selected contrib coverage
is **35/102 (34.3%)**, with **401/470 (85.3%)** overall. The next planned item is
the fast bilateral solver (S4-36).

**Fast bilateral solver (S4-36)** ships with a SciPy sparse backend because the
installed OpenCV 5.0.0 wheel omits Eigen. Its saved project reconstructs 9,216
pixels from 150 known samples, retains 4,608 unsupported pixels, and reports
support and convergence. An explicit dense system verifies the SciPy solution.
S4-36 remains partial pending a native run on an Eigen-enabled build. Overall
coverage remains **401/470 (85.3%)** complete. Next is adaptive manifold
filtering (S4-37).

**Adaptive manifold filtering (S4-37)** uses the OpenCV 5 Python factory and
its spatial, range and outlier settings. On a registered noisy 16-bit target,
RMSE is 113.9 intensity levels compared with 146.4 for the configured joint
bilateral baseline. The measured edge is 8,262 levels against an 8,200-level
truth. Region-limited output matches the full solve inside the region and
retains the source outside it. Uniform guides use spatial recursion. Selected
contrib coverage is **36/102 (35.3%)**, with **402/470 (85.5%)** complete overall.
Next is weighted median filtering (S4-38).

**Weighted median filtering (S4-38)** wraps six native weight choices and
accepts an independent sample mask alongside the output mask and region. In
the saved fixture, Gaussian weighting eliminated all 143 boundary errors from
the unweighted result. Excluding known damaged samples recovered the full
clean target. Weighted median calls serialize around OpenCV's shared scratch
state. Selected contrib coverage is **37/102 (36.3%)**, with **403/470 (85.7%)**
complete overall. Next is anisotropic diffusion (S4-39).

**Anisotropic diffusion (S4-39)** uses one native call per byte pass to refresh
replicated borders. An explicit update handles full-range byte images and
higher-depth images. On the seeded target, ten passes reduced RMSE from
11.43 to 1.75 and measured the known 121-level step at 120.90. A larger K
reduced the same step to 48.03. Selected contrib coverage is **38/102 (37.3%)**,
with **404/470 (86.0%)** complete overall. Next is L0 image smoothing (S4-40).

**L0 image smoothing (S4-40)** ships a SciPy solver with matching forward
and adjoint border differences. On the 16-bit texture fixture, lambda 0.001
reduces RMSE from 1,269.8 to 103.2 levels and retains the 27,900-level step at
27,893.6. The installed OpenCV 5.0.0 native filter returned zero for a simple
byte step, so the native item remains partial. Overall coverage remains
**404/470 (86.0%)** complete. Next are extended gradient operators (S4-41).

**Extended gradient operators (S4-41)** use native Deriche and a SciPy
Paillou recurrence. Both measure rising and falling edges on both axes within
0.5 pixels of the known boundary. The perpendicular response stays below
0.01 at each probe. The item remains partial pending native Paillou Python
support. Overall coverage remains **404/470 (86.0%)** complete. Next is
contour ellipse detection (S4-42).

**Contour ellipse detection (S4-42)** finds all three rotated ellipses on a
target with straight edges and a partial arc. The centers are within 2 pixels,
the full diameters within 4 pixels, and the angles within 2 degrees of their
known values. The example filters by axis ratio and uses the strongest fit to
make a region in the original frame. Selected contrib coverage is
**39/102 (38.2%)**, and overall coverage is **405/470 (86.2%)**. Next is the
fast Hough line transform (S4-43).

**Fast Hough line transform (S4-43)** matches OpenCV's accumulator for all
nine angle ranges in both raw and deskewed layouts. It recovers the three
known source lines and their signed offsets on the example, and preserves a
separate frame for the accumulator. Selected contrib coverage is
**40/102 (39.2%)**, and overall coverage is **406/470 (86.4%)**. Next is
structured edge detection (S4-44).

**Structured edge detection (S4-44)** verifies the OpenCV 5.0.0 reference
forest and preserves its native float responses, radians and thinning. On the
marked rectangle and circle, 459 of 460 detected pixels are within three pixels
per axis of the reference, and every reference pixel has a nearby detection.
Selected contrib coverage is **41/102 (40.2%)**, and overall coverage is
**407/470 (86.6%)**. Next is EdgeBoxes object proposals (S4-45).

**EdgeBoxes object proposals (S4-45)** verifies native scoring, source-frame
geometry, and center selection. The two highest-ranked proposals reach 0.919
and 0.859 IoU on the two part targets in the Canny/Sobel graph, and 0.836
and 0.810 with the structured-forest inputs. Selected contrib coverage is
**42/102 (41.2%)**, and overall coverage is **408/470 (86.8%)**. Next is
line feature descriptors and matching (S4-46).

**Line feature descriptors and matching (S4-46)** retrieves 22 mutually
consistent line pairs after a 3-degree rotation and translation, with a
maximum endpoint error of 2.80 pixels. Descriptor bytes and Hamming distances
are preserved, and the review block displays both line segments. Extraction
uses one native octave at the selected image level. Selected contrib coverage
is **43/102 (42.2%)**, and overall coverage is **409/470 (87.0%)**. Next is
grid motion statistics match filtering (S4-47).

**Grid motion statistics match filtering (S4-47)** uses nearest ORB pairs
with a known rotation, scale, shift and occlusion. GMS raises the correct-pair
fraction from 7.2% to 80.2%. The same 160-iteration affine RANSAC budget goes
from 261.13 to 0.48 pixels RMS on independent marks. Selected contrib coverage
is **44/102 (43.1%)**, and overall coverage is **410/470 (87.2%)**. Next is
additional binary patch descriptors (S4-48).

**Additional binary patch descriptors (S4-48)** verify native LATCH, BEBLID
and TEBLID bytes and geometry. At an identical 256-bit width and 48-bit
Hamming cutoff, the transformed fixture yields 85, 122 and 172 unique
correct matches respectively. The shared ORB keypoints have 70.8%
repeatability. Selected contrib coverage is **45/102 (44.1%)**, and overall
coverage is **411/470 (87.4%)**. Next is scale-aware interest points (S4-49).

**Scale-aware interest points (S4-49)** preserve Harris–Laplace size,
response, and octave in the source frame. The doubled image has 165
one-to-one pairs within 2.5 pixels, 93.2% repeatability, and a median 2.00×
diameter ratio. Selected contrib coverage is **46/102 (45.1%)**, and overall
coverage is **412/470 (87.7%)**. Next is shape context contour comparison (S4-50).

**Shape context contour comparison (S4-50)** wraps the native reference-to-sample
score with evenly sampled closed outlines, selectable histogram costs and spline
or affine alignment. The reference, deformed part and circle score 0.0148,
0.0281 and 0.0650, and a 0.05 limit rejects the circle. Selected contrib
coverage is **47/102 (46.1%)**, and overall coverage is **413/470 (87.9%)**.
Next is Hausdorff contour distance (S4-51), followed by the broad test checkpoint.

**Hausdorff contour distance (S4-51)** uses exact bidirectional nearest-point
queries and selects the rank independently in each direction, avoiding point-order
sensitivity in the OpenCV 5.0.0 extractor. The known (3,4) shift measures 5 px
with L2 and 7 px with L1. Full rank detects a 10-pixel tab, while rank 0.90
measures 0 px. Selected contrib coverage is **48/102 (47.1%)**, and overall
coverage is **414/470 (88.1%)**. Next is thin-plate spline registration (S4-52).

**Thin-plate spline registration (S4-52)** fits paired source and target landmarks,
then samples the source on the target pixel grid with the native spline. The
analytic fixture verifies **0.320 px RMS** across six held-out landmarks and mean
per-channel image error of **1.16 levels**, down from **12.24**. The raster
retains the target frame, and mapped sample points retain the source frame.
Selected contrib coverage is **49/102 (48.0%)**, and overall coverage is
**415/470 (88.3%)**. Next is static saliency (S4-53).

**Static saliency maps (S4-53)** return native spectral-residual and fine-grained
prominence on the source grid, with selected fixed, Otsu or percentile masks.
The controlled scene verifies foreground ranking AUC of **0.986** and **0.993**,
and mask IoU of **0.543** and **0.597** at a shared 94th-percentile cutoff.
Selected contrib coverage is **50/102 (49.0%)** and overall coverage is
**416/470 (88.5%)**. Next is motion saliency (S4-54).

**Motion saliency (S4-54)** uses the native Bin Wang and retina transient
models with per-stream warmup and reset. Bin Wang recovers all 484 part
pixels on each of 15 moving frames with zero extra pixels. Retina produces
0.415 IoU against the current and previous silhouettes at frame 77 and
clears one frame after the part exit response. Selected contrib coverage
is **51/102 (50.0%)** and overall coverage is **417/470 (88.7%)**.
Next is motion history and time surfaces (S4-55).

**Motion history and time surfaces (S4-55)** use capture timestamps to publish
pixel age and recency with motion gradients, dominant direction, and native
segmentation. The fixture verifies 0° rightward and 90° downward motion and
retains ages through the inclusive 250 ms limit. Focused checks cover clock
rewind, reset, region selection, and large timestamp precision. Selected
contrib coverage is **52/102 (51.0%)** and overall coverage is
**418/470 (88.9%)**. Next is additional adaptive foreground models (S4-56).

**Additional adaptive foreground models (S4-56)** add native MOG, GMG, and CNT
with bounded per-stream state, clean-scene warmup, and source-grid masks. The
27-frame conveyor replay verifies all 480 part pixels for MOG and CNT and 460
for GMG with the default median smoother, with zero extra pixels. Checks cover
selection, color and ticket preservation, model reset, and invalid settings.
Selected contrib coverage is **53/102 (52.0%)** and overall coverage is
**419/470 (89.1%)**. Next is sparse-to-dense flow interpolation (S4-57).

**Sparse-to-dense flow interpolation (S4-57)** uses native PyrLK and
edge-aware interpolation with a valid-match check between them. The
controlled replay verifies 4 px downward and 3 px upward motion with
about 0.08 px mean endpoint error on each side of the seam at the default
settings. The coarse grid without smoothing spreads the opposite flow
near the seam. Coverage is **54/102 (52.9%)** for selected contrib and
**420/470 (89.4%)** overall. Next is PCAFlow and SimpleFlow (S4-58).

**PCAFlow and SimpleFlow (S4-58)** use the shared dense flow contract with
mask/region selection and optional round-trip agreement. SimpleFlow exposes
the full native parameter list. The Python PCAFlow factory uses fixed defaults.
Interior mean endpoint error on a controlled (3, -2) px translation is 0.030 px
for PCAFlow and 0.001 px for SimpleFlow. Coverage is **55/102 (53.9%)**
for selected contrib and **421/470 (89.6%)** overall. Next is edge-aware
interpolation of image matches (S4-59).

**Edge-aware interpolation of image matches (S4-59)** turns point pairs into a
source-grid flow with optional external costs and checks match context and distinct
seed support. Mean analytic error in the dark strip next to the fixture's motion
seam is about 0.08 px with native edge weighting and 2.90 px at zero edge weight.
Selected contrib coverage is **56/102 (54.9%)**, overall **422/470 (89.8%)**.
Next is trimap-based image matting (S4-60).

**Trimap alpha matting (S4-60)** uses a bounded closed-form SciPy solve
with hard trimap constraints. The synthetic gasket preserves known opacity
exactly and measures 0.00071 mean absolute alpha error on 3,908 unknown pixels.
The pinned OpenCV wheel lacks the native Eigen-enabled information-flow module.
Selected contrib coverage is **57/102 (55.9%)**, overall **423/470 (90.0%)**.
Next is retina contrast and motion preprocessing (S4-61).

**Retina contrast and motion preprocessing (S4-61)** adds native Parvo and
Magno with configurable temporal/spatial filters and per-stream warmup. On
the timed fixture, a 45-level exposure increase raises mean raw Magno to
56.82. After adaptation it drops to 0.019, and the moving part produces
a localized response. Color and raw output checks cover masked publication
and reset. Coverage is **58/102 (56.9%)** for selected contrib and
**424/470 (90.2%)** overall. Next is block-matching 3D denoising (S4-62).

**Block-matching 3D denoising (S4-62)** supports hard thresholding and
Wiener refinement. The portable DCT backend runs on the stock wheel and
reduces seeded RMSE from 13.08 to 2.46 levels on the grayscale fixture,
retaining 91.2 levels of the 92-level step. The isolated enabled OpenCV
5.0.0 build verifies native stage parity and RMSE of 3.34 for uint8 L2
and 2.58 for uint16 L1 on the same 8-bit scale. Selected contrib coverage
is **59/102 (57.8%)** and overall coverage is **425/470 (90.4%)**. Next is
Durand HDR tone mapping (S4-63).

**Durand HDR tone mapping (S4-63)** compares local and global display
mapping on a lossless float32 image with three bands of known radiance.
The portable backend on the stock wheel raises the shadow stripe difference
from 0.00116 to 0.01060. An isolated enabled OpenCV 5.0.0 build verifies
exact native output after clipping. Selected contrib coverage is
**60/102 (58.8%)** and overall coverage is **426/470 (90.6%)**. Next is
texture smoothing with `xphoto.oilPainting` (S4-64).
[Example](<../examples/opencv tools/durand_tonemap/README.md>)

**Local histogram texture smoothing (S4-64)** qualifies native oil painting
with gray-intensity grouping while computing Lab lightness and HSV hue modes
separately for deterministic results. On the textured color part, the native
filter and Gaussian baseline both reduce interior standard deviation from
9.81 to zero. The largest one-pixel edge rise is 86 levels for the native
filter and 18 for Gaussian blur. The native filter shifts the edge one pixel.
Selected contrib coverage is **61/102 (59.8%)** and overall coverage is
**427/470 (90.9%)**. Next is percentile white balance (S4-65).
[Example](<../examples/opencv tools/oil_painting/README.md>)

**Percentile white balance (S4-65)** fits independent channel stretches.
Both the exact ranks and native OpenCV histograms neutralize all four cast
gray steps after trimming 2% per tail. The exact branch maps the steps to
16, 89, 162 and 235. The native branch maps them to 16, 88, 161 and 233.
Both clip the outlier rows to 16 and 235. The exact method also fits from
masks and regions in uint16 images. Selected contrib coverage is
**62/102 (60.8%)** and overall coverage is **428/470 (91.1%)**. Next is
learned white balance (S4-66).
[Example](<../examples/opencv tools/percentile_white_balance/README.md>)

**Learned white balance (S4-66)** qualifies native uint8 and uint16
correction, records the embedded OpenCV reference revision and verifies
local YAML model hashes. The warm and cool test casts reduce neutral-ramp
spread from 59.2% to 11.5% and 49.0% to 20.0%. The green-deficit fixture
increases from 22.9% to 60.1%. Under-populated palettes return a failed
estimate without a corrected image. Selected contrib coverage is
**63/102 (61.8%)** and overall coverage is **429/470 (91.3%)**. Next is
native text component detection (S4-67).
[Example](<../examples/opencv tools/learned_white_balance/README.md>)

**Native text component detection (S4-67)** qualifies extremal components
and horizontal grouping using the bundled revision of the OpenCV NM1/NM2
cascade. The contrast-varied fixture yields 25 components and three grouped
regions with greater than 0.90 IoU against the marked glyphs. The regions
carry source geometry and ticket information for OCR. OpenCV 5.0.0 reports
arbitrary-angle grouping as unsupported. Selected contrib coverage is
**64/102 (62.7%)** and overall coverage is **430/470 (91.5%)**. Next is
native Tesseract OCR qualification (S4-68).
[Example](<../examples/opencv tools/native_text_regions/README.md>)

**Tesseract OCR (S4-68)** qualifies the OpenCV 5.0.0 C++ adapter linked
against Tesseract 5.5.1 on three detected label crops. The saved app graph
uses Tesseract TSV with the stock OpenCV wheel. Both paths read all six
words and return identical boxes. Normalized confidences agree within
1e-7, and source box IoU is 96.9–100% against the labeled glyphs. The
example pins its English language model. Selected contrib coverage is
**65/102 (63.7%)** and overall coverage is **431/470 (91.7%)**. Next is
Pei–Lin image normalization (S4-69).
[Example](<../examples/Optional packages/Tesseract/README.md>)

**Pei–Lin shape normalization (S4-69)** estimates spatial moments from
intensity or a selected silhouette and publishes forward and inverse affine
transforms. Known transformed shapes improve from 38.9% to 97.7% IoU on a
shared canvas. The block reports ambiguous orientation for symmetric
support and uses stable moment calculations when needed. Selected contrib
coverage is **66/102 (64.7%)** and overall coverage is **432/470 (91.9%)**.
Next is fuzzy image smoothing and inpainting (S4-70).
[Example](<../examples/opencv tools/peilin_normalization/README.md>)

**Fuzzy restoration (S4-70)** qualifies native smoothing, native one-step
repair and bounded multi-step and iterative repair. The noisy ramp improves
from 7.06 to 1.41 intensity levels RMSE. Iterative repair improves the
7 × 7 hole from 99.92 to 0.94 levels RMSE and preserves the measured pixels.
Selected contrib coverage is **67/102 (65.7%)** and overall coverage is
**433/470 (92.1%)**. Next is hierarchical feature-selection segmentation
(S4-71).
[Example](<../examples/opencv tools/fuzzy_restoration/README.md>)

**Hierarchical feature-selection segmentation (S4-71)** qualifies the OpenCV CPU
path, preserving region IDs on the source grid for downstream measurements.
The two-panel fixture yields three regions with 99.986% pixel agreement after
matching IDs to ground truth. The wrapper exposes both graph merge stages,
spatial weight, and the initial grid spacing. Selection clips the outputs and
the superpixel count is bounded before native allocation. Selected contrib
coverage is **68/102 (66.7%)** and overall coverage is **434/470 (92.3%)**.
Next is mapper-based multiscale registration (S4-72).
[Example](<../examples/opencv tools/hfs_segmentation/README.md>)

**Multiscale image registration (S4-72)** qualifies translation, Euclidean,
similarity, affine, and projective motion using the OpenCV gradient pyramid.
Known correspondences check both transform directions. Coarse seeds prealign
the moving image, and refinement composes the residual in sampling order.
The saved similarity example reduces normalized RMSE from 15.11% to 1.10%
over the same 25,315 valid pixels.
Aligned images, coverage, and residuals use the reference grid with the
moving image's ticket. Selected contrib coverage is **69/102 (67.6%)** and
overall coverage is **435/470 (92.6%)**. Next is low-light enhancement (S4-73).
[Example](<../examples/opencv tools/mapper_registration/README.md>)

**Low-light enhancement (S4-73)** adds automatic and explicit BIMEF exposure
with native dispatch on 8-bit Eigen builds and a portable SciPy backend.
On the noisy chart, explicit exposure raises shadow contrast from 8.09 to
15.12 levels and keeps upper saturation at 5.91%. Automatic exposure reaches
16.53 levels with 9.63% saturation. Both amplify noise in the dark patch.
The installed wheel lacks Eigen and runs the portable backend.
An isolated OpenCV 5.0.0 build with Eigen passed exact wrapper-to-native
comparisons for both modes. On the chart, the native and portable outputs
differ by 0.99 intensity levels per channel in automatic mode and 0.76 in
explicit mode on average. Selected contrib coverage is **70/102 (68.6%)**
and overall coverage is **436/470 (92.8%)**. Next is boosted binary
image descriptors (S4-74).
[Example](<../examples/opencv tools/low_light_enhancement/README.md>)

**BoostDesc (S4-74)** qualifies all seven native descriptor variants on
OpenCV 5.0.0. The radius matcher and evaluator use Hamming for the binary
variants and L2 for LBGM, retaining the variant and sampling settings for
compatibility checks. On the transformed and relit fixture, BinBoost 256
recovers 189 of 201 correspondences with 100% precision. BGM Bilinear
has 182 correct out of 183 accepted matches, and LBGM has 169 out of 169.
Selected contrib coverage is **71/102 (69.6%)** and overall coverage is
**437/470 (93.0%)**. Next is local texture descriptors (S4-75).
[Example](<../examples/opencv tools/boost_descriptors/README.md>)

**Local texture descriptors (S4-75)** qualify all four compiled VGG models
with both float and byte output and native LUCID color samples. The radius
matcher uses L2 for both VGG formats and Hamming for LUCID. On the shifted
and locally relit fixture, float VGG, byte VGG, and LUCID recover 207, 214,
and 213 of 229 known correspondences, each with 100% precision at its saved
cutoff. Selected contrib coverage is **72/102 (70.6%)** and overall coverage
is **438/470 (93.2%)**. Next is synthetic background sequences (S4-76).
[Example](<../examples/opencv tools/texture_descriptors/README.md>)

**Synthetic background sequences (S4-76)** add a replay source for controlled
foreground validation. Each ticket carries the native color frame and exact
rectangle mask, with bounds and nominal sample time. Rewinds, loops and cursor
restores reproduce the native trajectory. The bundled threshold comparison
has IoU 1.0 and zero missing pixels, extra pixels and boundary error on all
24 frames. Selected contrib coverage is **73/102 (71.6%)** and overall
coverage is **439/470 (93.4%)**. Next is robust correspondence interpolation
(S4-77).

**Robust correspondence interpolation (S4-77)** fits piecewise affine flow
from sparse matches using OpenCV RIC. The worker runs with one OpenCV thread
and a deadline. Optional distance from a match limits the support mask used by
downstream warping. On the saved 206-match fixture with 12 outliers and a
13-pixel motion seam, the maximum displacement error is below 0.001 px across
16,603 supported pixels. Selected contrib coverage is **74/102 (72.5%)** and
overall coverage is **440/470 (93.6%)**. Next is variance-adaptive
edge-preserving smoothing (S4-78).

**Variance-adaptive smoothing (S4-78)** wraps OpenCV's native low-variation
window filter with region-limited writes and preserved 8-bit encoding and
straight alpha. On a seeded color step, flat-area RMSE drops from 11.14 to
1.24 sample levels. The filter preserves 99.0% of adjacent-column edge
contrast and keeps the measured center within 0.02 px of the intended edge.
Selected contrib coverage is **75/102 (73.5%)** and overall coverage is
**441/470 (93.8%)**. Next is Edge Drawing segments and primitives (S4-79).
[Example](<../examples/opencv tools/variance_smoothing/README.md>)

**Edge Drawing (S4-79)** publishes ordered native paths, edge and gradient
images, and typed shape collections from an isolated worker. Line records
carry their original path IDs. The saved plate recovers three paths, two
long edges, a circle within 0.62 px of the drawn radius and an ellipse within
0.23° of the drawn angle. Selected contrib coverage is **76/102 (74.5%)**
and overall coverage is **442/470 (94.0%)**. Next is tree-based image regions
(S4-80).
[Example](<../examples/opencv tools/edge_drawing/README.md>)

**Tree-based Morse regions (S4-80)** publish native centers and major axes
using explicit source-grid mapping for each detector level. The new keypoint
evaluation block compares geometric repeatability and sizes without
descriptors. On the saved 1.5× target, TBMR pairs 24 of 24 centers with a
median size ratio of 1.516. MSER pairs 8 of 13 eligible centers with a
median ratio of 1.508. Selected contrib coverage is **77/102 (75.5%)**
and overall coverage is **443/470 (94.3%)**. Next is classical multi-frame
video super-resolution (S4-81).
[Example](<../examples/opencv tools/tbmr_repeatability/README.md>)

**Classical multi-frame super-resolution (S4-81)** reconstructs a translated
burst with OpenCV alignment and robust CPU backprojection over a separable
box-aperture model. The pinned wheel lacks Python BTV-L1 bindings. On the
five-frame synthetic plate, estimated-shift reconstruction reduces interior
RMS error from 20.74 to 2.99 intensity levels. The exact-shift example
reports 3.09 levels. The block preserves the anchor ticket and reports
geometric footprint coverage. Selected contrib coverage is **78/102 (76.5%)**
and overall coverage is **444/470 (94.5%)**. Next is Fourier contour
descriptors and alignment (S4-82).
[Example](<../examples/custom tools/multi_frame_super_resolution/README.md>)

**Fourier contour alignment (S4-82)** provides periodic contour samples,
reusable full or compact Fourier descriptors, and gated sample-to-reference
similarity fits. On the saved rasterized plate the fitted rotation is
−23.62° and scale 0.8078×, with 1.33 px RMS error. A changed notch raises the
residual to 6.08 px and withholds the transform. Selected contrib coverage
is **79/102 (77.5%)** and overall coverage is **445/470 (94.7%)**. Next is
run-length encoded binary morphology (S4-83).
[Example](<../examples/opencv tools/fourier_contours/README.md>)

**Run-length binary morphology (S4-83)** adds binary mask encoding, seven
sparse operations with a kernel editor, and bounded uint8 decoding. The saved
plate example matches dense OpenCV with zero pixel error. A separate sparse
opening on a 16,384 × 16,384 virtual grid peaks at 1.58 MiB in Python
allocation tracing. Selected contrib coverage is **80/102 (78.4%)** and
overall coverage is **446/470 (94.9%)**. Next is sparse RLOF (S4-84).
[Example](<../examples/custom tools/run_length_morphology/README.md>)

**Sparse RLOF correspondence (S4-84)** tracks wired source points with fixed or
cross support, separate source and target coordinates, and rejection by motion
and round-trip error. The saved translation matches all 36 points at a median
of [5.00, −3.00] px. Occlusion reduces acceptance to 20 points and fails the
28-point requirement. Selected contrib coverage is **81/102 (79.4%)** and
overall coverage is **447/470 (95.1%)**. Next is joint color template
correlation (S4-85).
[Example](<../examples/opencv tools/sparse_rlof/README.md>)

**Joint color template correlation (S4-85)** localizes native quaternion peaks
in source coordinates with typed color and a gated pose. The saved comparison
finds the warm insert at [149, 67] with peak 0.3946. An equal-luminance
distractor-only image peaks at 0.3017 and fails the 0.35 minimum while its
grayscale match passes. Selected contrib coverage is **82/102 (80.4%)**
and overall coverage is **448/470 (95.3%)**. Next is multiscale local-contrast
edge maps (S4-86).
[Example](<../examples/opencv tools/color_template/README.md>)

**Multiscale local-contrast edges (S4-86)** uses broad illumination
subtraction and derivative Canny to trace faint boundaries. The saved
fixture produces two continuous outlines with 100% precision and recall
at 1.5 px tolerance inside the selected region. Selected contrib coverage
is **83/102 (81.4%)** and overall coverage is **449/470 (95.5%)**. Next
is angular projection profiles (S4-87).
[Example](<../examples/opencv tools/local_contrast_edges/README.md>)

**Angular projection profiles (S4-87)** retain native Radon sums with angle
and signed-distance axes. Three saved stripes recover a 38° normal at
0 and ±22 px. The tilted-edge project recovers a 123° normal at +9 px
using a descending sweep and center-circle crop. Selected contrib coverage
is **84/102 (82.4%)** and overall coverage is **450/470 (95.7%)**. Next is
structure-preserving texture smoothing (S4-88).
[Example](<../examples/opencv tools/radon_projection/README.md>)

**Bilateral texture smoothing (S4-88)** exposes all native filter controls
with source-grid mask and region writes. The saved textured step reduces
surface deviation from 8.54 to 0.80 intensity levels and locates the
smoothed boundary within 0.1 px of its known position. Selected contrib
coverage is **85/102 (83.3%)** and overall coverage is **451/470 (96.0%)**.
Next is scan-based superpixels (S4-89).
[Example](<../examples/opencv tools/bilateral_texture/README.md>)

**Scan-based superpixels (S4-89)** adds isolated native Lab segmentation
with stable source-grid label and boundary maps. The saved panel gives 151
superpixels for 160 requested and 100% boundary recall at 2 px. Label
measurement and filtering rebuild a 20,564-pixel mask. Selected contrib
coverage is **86/102 (84.3%)** and overall coverage is **452/470 (96.2%)**.
Next is spatial texture covariance (S4-90).
[Example](<../examples/opencv tools/scan_superpixels/README.md>)

**Spatial texture covariance (S4-90)** uses bounded patch products with exact
selection support and float64 real or complex covariance. The installed
native function left 22 of 36 cells unwritten on a controlled patch check.
The saved comparison measures a relative distance of 0.0152 for an exposure
shift and 1.3782 for a change in texture direction. Selected contrib coverage
is **87/102 (85.3%)** and overall coverage is **453/470 (96.4%)**. Next is
texture signatures and SQFD (S4-91).
[Examples](<../examples/custom tools/spatial_texture_covariance/README.md>)

**PCT texture signatures and SQFD (S4-91)** add seed-controlled native patch
signatures, selected neighborhoods, and a ticketed distance gate. The saved
normal patch scores 0.2070 and the defect scores 1.1283 at a limit of 0.50.
The comparator doubles precision for near-zero distances and uses symmetric
Chebyshev for that mode. Selected contrib coverage is **88/102 (86.3%)**,
and overall coverage is **454/470 (96.6%)**. Next is visual-word spatial
verification with LOGOS (S4-92).
[Examples](<../examples/opencv tools/pct_texture_signatures/README.md>)

**LOGOS visual-word verification (S4-92)** adds size and orientation to
visual features and uses a shared pinned codebook. On the repeated-part
fixture, pair precision rises from 3.9% to 95.2% and the fit
recovers the shift to 0.01 px. The separate look-alike panel retains four
pairs and fails the ticket judgment. Selected contrib coverage is
**89/102 (87.3%)** and overall coverage is **455/470 (96.8%)**. Next is
text detection by stroke width (S4-93).
[Examples](<../examples/opencv tools/logos_visual_words/README.md>)

**Stroke-width text detection (S4-93)** returns native character and group
boxes in the source coordinate frame. The saved plate recovers exact bounds
for dark CODE 314 and bright PORT, and its isolated-stroke control returns
zero groups. It normalizes the native inclusive box extents, rejects invalid
boxes, and bounds detector execution in a cancellable worker. Selected contrib
coverage is **90/102 (88.2%)**, and overall coverage is **456/470 (97.0%)**.
Next is text recognition with native HMM or beam search (S4-94).
[Examples](<../examples/opencv tools/stroke_width_text/README.md>)

**Native HMM OCR (S4-94)** reads one word per crop with the pinned OpenCV
KNN classifier, fixed class alphabet, and saved transition prior. The example
reads PORT as poRT with uniform transitions and as PORT with a case-sensitive
lexicon, reads bright LOT5, and rejects the out-of-lexicon ZEBRA crop. Each
read retains the native Viterbi path score, method, and source bounds. Selected
contrib coverage is **91/102 (89.2%)** and overall coverage is
**457/470 (97.2%)**. Next is appearance-assisted contour matching (S4-95).
[Examples](<../examples/opencv tools/native_hmm_ocr/README.md>)

**Appearance-assisted contour matching (S4-95)** combines native shape
context with a local squared-intensity cost after alignment. The matching
and altered markings share a 0.03546 geometry score. Their combined scores
are 0.05592 and 0.10047 at a 0.08 limit. Direct native parity covers
OpenCV's byte cost, and normalized scoring verifies both contrast directions
and available image support. Selected contrib coverage is **92/102 (90.2%)**
and overall coverage is **458/470 (97.4%)**. Next is the saved image hash
catalog (S4-96).
[Examples](<../examples/opencv tools/shape_context_appearance/README.md>)

**Saved image hash catalogs (S4-96)** build reference sets, save and
validate their revisions, and search them with stable image IDs. All six
hash methods recover the JPEG of the known bracket, including both Block
Mean modes. Independent checks verify the score direction, threshold
boundaries, and rejection of an unrelated image. Selected contrib
coverage is **93/102 (91.2%)** and overall coverage is **459/470 (97.7%)**.
Next is ranked objectness proposals (S4-97).
[Examples](<../examples/opencv tools/image_hash_catalog/README.md>)

**BING objectness proposals (S4-97)** report clipped source rectangles
with their native scores and original ranks. On the three-part fixture,
model order finds a proposal for each part at 0.50 IoU within 128 windows.
The optional raw-score order produces lower overlap on this fixture.
The block verifies all nine bundled OpenCV model files and confines
native execution and temporary reports to a bounded worker.
Selected contrib coverage is **94/102 (92.2%)** and overall coverage is
**460/470 (97.9%)**. Next is fast Retina tone mapping (S4-98).
[Example](<../examples/opencv tools/bing_objectness/README.md>)

**Fast Retina tone mapping (S4-98)** uses the single-frame native
`Retina.applyFastToneMapping` method. Against linear byte conversion,
the 16-bit plate's shadow-mark contrast rises from 6 to 7 levels and
the bright-mark contrast falls from 80 to 49. Neither result clips or
creates a step of 5 levels in the known clean windows. Tests verify native
gray and color outputs and mask/region writes. Selected contrib coverage
is **95/102 (93.1%)** and overall coverage is **461/470 (98.1%)**.
Next is line-based registration (S4-99).
[Example](<../examples/opencv tools/retina_tonemap/README.md>)

**Registration from matched lines (S4-99)** fits a Query-to-Train affine
map using perpendicular distances in both images. Annotated, disjoint
fragments recover the known map, including a rectangle with two parallel
families. The saved view pair rejects three false matches and transfers
five held-out marks within 0.15 pixels. Parallel-only and concurrent
line sets withhold the transform.
Selected contrib coverage is **96/102 (94.1%)** and overall coverage is
**462/470 (98.3%)**. Next is masked fuzzy restoration with an output
support mask (S4-100).
[Example](<../examples/opencv tools/line_registration/README.md>)

**Masked fuzzy restoration (S4-100)** exports known and repaired support,
remaining holes, and the pass that supplied each repaired value. The
49-pixel fixture restores 14 pixels on the first pass and hands the
remaining 35 to a second block. Adaptive repair also reports a bounded
stop and preserves the input where support is unavailable.
Selected contrib coverage is **97/102 (95.1%)** and overall coverage is
**463/470 (98.5%)**. Next is measured reference spaces for camera color
correction (S4-101).
[Example](<../examples/opencv tools/fuzzy_support/README.md>)

**Measured color reference spaces (S4-101)** qualify D50 and D65 Lab,
Adobe RGB and BT.2020 against the native CCM. A file loader keeps
encoding and patch IDs explicit. The fit reports gamut and patch
exclusions, and fingerprints the ordered reference. The simulated
camera example reduces mean error on six held-out colors from 7.83 to
0.18 ΔE00 using either D50 Lab or linear Adobe RGB. Selected contrib
coverage is **98/102 (96.1%)** and overall coverage is **464/470 (98.7%)**.
Next is independent verification of a saved color correction profile
(S4-102).
[Example](<../examples/opencv tools/measured_color_reference/README.md>)

**Independent CCM verification (S4-102)** compares before-and-after
patch errors against the same reference and reports the exact saved
profile revision. Of 24 patches in each synthetic capture, 20 are
included, one is manually excluded and three are clipped. With the same
profile, the stable capture passes at 0.15 mean ΔE00 and the drifted
capture fails at 8.76. The fit image and mismatched chart records are
rejected when capture fingerprints identify them. Selected contrib
coverage is **99/102 (97.1%)** and overall coverage is **465/470 (98.9%)**.
[Examples](<../examples/opencv tools/verify_color_profile/README.md>)

**Native LK pyramid reuse (S1-155)** adds an opt-in backend to Track
points. The cached OpenCV 5.0.0 CPU pyramids match direct tracking
and reduced median forward/backward time from 13.54 ms to 5.56 ms
on the 1080p, four-thread test. Stored pyramids count toward each
block's sequence memory budget. See [bridge setup](optical-flow-pyramid-audit.md).
Core coverage is **174/175 (99.4%)**, with **466/470 (99.1%)** overall.

**OpenEXR and floating TIFF (S1-125)** completes the core checklist. An
EXR-enabled OpenCV 5.0.0 build passed 120 cross-reader round trips, and
an optional OpenEXR backend enables the same file and buffer tools on the
standard contrib wheel. Independent TIFF readback verifies straight alpha
on floating-point RGBA pages. See [setup and qualification](openexr-codecs.md).
Core coverage is **175/175 (100%)**, with **467/470 (99.4%)** overall.

**Native fast bilateral solver (S4-36)** qualifies OpenCV 5.0.0 with
Eigen 3.4.1. Native and SciPy recover the same two intensity bands and
preserve the unobserved band. The Eigen solve uses internal anchors for
disconnected unobserved bins and keeps those pixels out of the output mask.
See [the example and qualification](<../examples/opencv tools/fast_bilateral_solver/README.md>).
Selected contrib coverage is **100/102 (98.0%)**, with **468/470 (99.6%)** overall.

**L0 smoothing with OpenCV cosine transforms (S4-40)** adds a native
transform backend to the qualified zero-outward-boundary solver. It
matches independent dense systems and agrees within two levels with
SciPy on the 16-bit texture fixture across two OpenCV 5.0.0 builds. The
direct ximgproc implementation still fails the grayscale step fixture.
See [the backend comparison](<../examples/custom tools/l0_smoothing/README.md>).
Selected contrib coverage is **101/102 (99.0%)**, with **469/470 (99.8%)** overall.

**Native Paillou gradients (S4-41)** adds an optional OpenCV 5.0.0
C++ bridge with matched rising-edge signs and constant continuation.
The native and SciPy paths agree on signed-axis responses, including
borders and singleton axes. Both localize the example's four edges
within 0.5 pixels. See [setup and qualification](<../examples/opencv tools/recursive_gradients/README.md>).
The scoped image, video and point-cloud checklist is **470/470 (100%)**.
Core is **175/175**, ML/DNN **62/62**, 3D **131/131**, and selected
contrib **102/102**.

**Quantized image inference (S2-57)** qualifies pinned Q/DQ and QOperator exports
through existing image/multi-input/batch inference contracts. Selected raw int8/
uint8 terminal outputs now reject instead of being cast and labelled dequantized
float tensors. Float DequantizeLinear model boundaries remain usable; unselected
raw diagnostic outputs do not block retained float outputs. Empty native imports
report model/engine support before input binding, and recovery clears native state.
Engine availability fallback does not silently replace unsupported operators.

`ml.compare_image_tensors` supplies bounded same-image numeric/class qualification:
explicit tensor names/shapes, absolute/reference-relative tolerances, MAE/RMSE/bias,
raw value hashes, independent top-class/top-k criteria and optional signed bars/
source-image graphics. Known ticket/grid/root/recipe/pyramid conflicts reject.
Model identity remains the responsibility of upstream pinned execution receipts.
Raw/softmax classification and generic tensors have explicit distinct contracts.

[Thirteen bundled controls and six pretrained projects](<../examples/opencv tools/quantized_inference/README.md>)
cover signed/unsigned nonzero zero points, per-output-channel weights, clipping,
ROI/high-depth inputs, sealed portability and explicit failure cases. A close
class decision flips despite small numeric error, while excessive scaling and
zero tolerance fail independently. Unmodified Apache-2 MobileNetV2-12 FP32/QDQ/
QOperator models are hash-pinned and explicitly prepared in ignored local bundles.
All Classic/New/requested Auto quantized pairs retain coffee top class 967;
top-five overlap is 0.6..1.0 and maximum logit difference about 1.80..2.28, against
declared limits of 0.6 overlap and 2.5 error. This is one-image fidelity, not a
production/ImageNet accuracy or performance result. Native layer-type inspection
records Int8 types without claiming actual per-layer hardware placement.

The pinned native build rounds shifted half-tie values differently from the ONNX
reference for odd zero points. Signed/unsigned binary-scale controls retain the
measured one-code discrepancy under every selected CPU engine; exact half-tie
conformance remains unqualified. Off-tie values/clipping match; normal CNN scores
match independent arithmetic within 3e-6. The deliberately saturated nonbinary
control permits 0.001 aggregate rounding discrepancy and still fails its fidelity
criterion. The limitation is explicit instead of replacing ONNX reference results.

**362 focused checks** and **80 installed checks** pass; all **405 module files**
match frozen source/wheel/install and **61 package versions** remain unchanged.
ML/DNN is **56/62 (90.3%)**, overall **282/470 (60.0%)**, core **173/175 (98.9%)**.
Targeted cycle **6/20**, without a broad repeat. Existing SSD integer-index paths,
model contracts, batch/multi-input inference, profiling, JSON/XML/Save As and cold
offscreen shutdown are covered. Its next item, **S2-58 multi-output super-resolution**,
is qualified above.
See [contracts and native limits](quantized-inference.md).

**Score-decay suppression (S2-56)** adds `ml.soft_nms` for existing detection
collections. Native Linear/Gaussian updates, class-aware/agnostic groups, an
accepted-class filter, retained Top k and hard/disabled comparisons preserve
source indices, item/class IDs and decayed score alignment. Original geometry,
custom fields, primary image pixels/depth and current ticket/frame/recipe/pyramid
context remain inspectable. Feed unsuppressed decoder proposals; earlier removals
cannot be recovered. Native/independent scalar references qualify ranking and
score decay, threshold equality, ties and Gaussian sigma/IoU behavior.

The native Soft-NMS binding accepts integer rectangles. Explicit Cover/Nearest
edge rounding and full-versus-visible box selection record the actual overlap
geometry while retaining fractional output coordinates. Collapsed/oversized
integer boxes reject; pairwise area arithmetic stays within the native int range.
Gaussian ignores IoU cutoff; Soft keeps threshold equality while native Hard
does not. The Hard comparison applies Top k after suppression to share the
block's retained-cap contract. Removed final scores remain null because native
Soft-NMS does not expose them; no inferred zero or exact rejection reason is used.

[Thirteen original projects](<../examples/opencv tools/soft_nms/README.md>)
use an image-dependent ONNX proposal head and known synthetic parts. Default
linear decay retains six proposals versus five with hard suppression. Debug/Lean
filmstrip overlays, class grouping, rounding/border controls, ROI selection,
uint16 inputs, trace omission and deliberate empty/count failures are checked.
Bounded work, metadata conflicts, rejected-input history, native error recovery,
JSON/XML relocation, exact asset/project regeneration and a cold offscreen worker
are covered. These are CPU postprocessing controls, not learned industrial accuracy.

**217 focused checks** and **77 installed checks** pass; **404 module files** match
source/wheel/install and **61 package versions** remain unchanged. ML/DNN is
**55/62 (88.7%)**, overall **281/470 (59.8%)**, core **173/175 (98.9%)**. The
targeted cycle is **5/20**, without a broad repeat. Rotated/instance-mask overlap
and production accuracy retain their separate scope. Its next item, **S2-57
quantized image model inference**, is qualified above. See [contracts and limits](soft-nms.md).

**DNN layer profiling (S2-55)** adds opt-in single-image, multi-input and batched
ONNX variants. They collect bounded native layer timings immediately after the
same forward, with model hashes, input/output shapes, cache reuse and requested/
selected engine/backend/target/fusion settings. Existing inference types retain
their execution path and parameters. Native forward wall time, per-layer ticks
and whole-block execution time have separate scopes; no second inference is run.

[Thirteen original projects](<../examples/opencv tools/dnn_profiling/README.md>)
qualify Classic/New/requested Auto on CPU using image-dependent 1×1 CNNs. Direct
native readings match the same-forward report, while independent image arithmetic
verifies the scores. Actual native layer IDs align timing slots across Classic's
one-based and New's zero-based layouts. Classic fusion on/off exposes a zero-tick
control without assuming every zero means fusion or free work. Invalid/ambiguous
or unavailable timing is explicit, never replaced with a fabricated zero.

Optional mode retains inference on unavailable timing; Required fails atomically
and clears native state. The per-activation budget spans all batch calls; partial
measurement keeps the full native total null and reports only a labelled measured
sum. Off skips added timers/queries/charts. Graphics/Lean and receipt controls are
independent. Failed-input admission, CPU fallback metadata, high-depth primary
pixels, two-input rebinding, 2/1 batch tails, sealed Save As/XML and cold offscreen
workers are checked. Profiling changes do not invalidate a sealed algorithm revision.

**289 focused checks** and **69 installed checks** pass; **403 module files** match
source/wheel/install and **61 package versions** remain unchanged. ML/DNN is
**54/62 (87.1%)**, overall **280/470 (59.6%)**, core **173/175 (98.9%)**. The
targeted cycle is **4/20**; no broad repeat. Selected CPU timing is qualified;
accelerators, alternate timing overloads and actual per-layer placement remain
unqualified. Off does not disable native engine internal tick bookkeeping.
Its next item, **S2-56 score-decay suppression**, is qualified above.
See [contracts and limits](dnn-profiling.md).

**Native image embedding retrieval (S2-54)** adds build/search/save/load blocks
using OpenCV's built-in ANNIndex. Stable image IDs/labels, exact retained rows,
normalization and preprocessing contracts travel with checked self-contained
native bundles. Both RAM and on-disk build paths are qualified; private mmap
ownership, native byte/ABI/hash checks and cache/reset/error cleanup are explicit.
Queries retain current image/ticket/frame context, optional result graphics,
candidate diagnostics and scalar-ID withholding for unknown or batch results.

[Ten original projects](<../examples/opencv tools/native_embedding_index/README.md>)
use six named HOG/hash gallery images and separate held-out queries. All five
metrics match independent scalar/image-derived references when retrieving the
gallery. Native candidate recall remains approximate; exact reranking is limited
to returned candidates. Threshold rejection, wrong preprocessing, L2 normalization,
full 256-bit Hamming, native file reloads, stable IDs after row reorder, JSON/XML,
Save As, failed-input history and a cold Run All worker are checked.

Direct native byte-Hamming returned incorrect zero distances on the installed
Windows build. The supported Hamming path uses native Euclidean on unpacked bits,
with exact bit differences of 0/128/256 verified; the direct binding remains
unqualified. Tiny galleries can gain reported roots after save/load, so bundles
retain actual reloaded counts. Conservative build bytes, expanded dimensions,
query comparisons/effort and native/JSON size budgets reject excess work.
The full source matrix is still required; this is not streaming acquisition.

**151 focused checks** and **61 installed checks** pass; **402 module files** match
source/wheel/install and **61 package versions** remain unchanged. ML/DNN is
**53/62 (85.5%)**, overall **279/470 (59.4%)**, core **173/175 (98.9%)**. The
targeted cycle is **3/20**; no broad repeat. Cross-build binary compatibility,
large-gallery recall/speed and industrial accuracy remain separate work.
Its next item, **S2-55 native DNN layer profiling**, is qualified above.
See [contracts and limits](native-embedding-index.md).

**Native ONNX feature matching (S2-53)** adds `ml.native_aliked_features` and
`ml.native_lightglue` under OpenCV's Features Framework. Local ONNX files use
bounded hashed snapshots and content-based caches. Source-center masks/regions,
pixel/depth/encoding preservation, declared descriptor families, current-image
ticket/grid checks and feature/attention budgets remain explicit. Every match
sets and clears native point/image context. Thresholded candidates and scores,
geometric inliers, drawable accepted/rejected markers and a passing-only planar
pose remain inspectable. Existing PyTorch projects retain their settings.

[Six original projects](<../examples/opencv tools/native_lightglue/README.md>)
use untrained image/descriptor/context-dependent native ONNX models. They verify
known 2.007843-pixel translation, score rejection, selected/empty centers, RGB
uint16 and explicit attention-budget failure. The separate opt-in local-only
pretrained pair produces **1,000 features per image, 211 matches and 207 inliers**.
Independent direct ONNX preparation agrees within 1e-4 pixels, 1e-5
descriptor units and 1e-6 score units, with an identical homography. The
external exports/images are hash-pinned and not redistributed; their export
repository lacks an explicit license file. The public arithmetic fixtures are MIT.

**169 focused checks** pass, with **38 final installed checks**, cold worker and
independent native parity. All **401 module files** match source/wheel/install;
**61 package versions** remain unchanged. CPU ALIKED is qualified for the stated
pair, not every family/export, accelerator, 3D pose or industrial accuracy.
ML/DNN is **52/62 (83.9%)**, overall **278/470 (59.1%)**, core **173/175 (98.9%)**.
That release advanced the targeted cycle to **2/20**; native embedding retrieval
(S2-54) is now qualified above. See [contracts and limits](native-lightglue.md).

**Instance-mask tracking (S2-52)** adds `sequence.track_instances` on the shared
serial sequence runtime. Current mask centroids/overlap, constant-velocity
predictions and optional masked HSV/gray appearance feed the shared gated global
assignment. Model/preprocessing identity, known tickets/frames/recipes, monotonic
clocks, state/geometry/work budgets, confirmation, ambiguity and expiry are explicit.
Only confirmed observed masks are emitted; missing/ambiguous centers remain clearly
labelled predictions in Report. Existing mask selection works with temporal IDs.

[Eight original MIT projects](<../examples/opencv tools/instance_tracking/README.md>)
use a **671-byte** image-dependent channel-mask ONNX model and four FFV1 clips
containing **38 exact native frames**. Crossing, short occlusion, gray appearance
and uint16 controls retain IDs with **zero switches** and **pixel IoU 1.0**. Expiry
intentionally creates one switch on re-entry. Confirmation withholds two initial
visible masks; identical transparent overlap withholds two ambiguous visible
masks, with no invented current mask through the gap. A budget control has nine
explicit errors. This qualifies reusable CPU segmentation/association, not a
pretrained video-segmentation backbone or physical identity under general occlusion.

Direct native inference and independent authored visible masks agree exactly.
Independent mask/ID scoring retains every frame and deliberate miss/error.
All **seven asset pins** regenerate exactly. **190 focused checks** pass across
tracking, segmentation, sequence/parameter/catalog behavior, current masks, IDs,
overlap, memory/identity/clock limits, reset/copy, Debug/Lean, high depth,
JSON/XML/Save As, failed-input history and cold Run All. **44 installed checks**
pass; **400 source/wheel/installed modules** match and **61 package versions**
remain unchanged. ML/DNN is **51/62 (82.3%)**, overall **277/470 (58.9%)**, core
**173/175 (98.9%)**. That initial publication completed the **20/20** cycle;
the subsequent broad checkpoint passed **9,429 tests**, with 36 expected skips.
The box-measurement follow-up passed **45 source and 45 installed checks** and
started the next cycle at **1/20**. Native ONNX LightGlue is now qualified above. See [contracts and limits](instance-tracking.md).

**Inspection input-shift evaluation (S2-51)** adds three reusable blocks for
controlled exposure/blur/affine views, current inspection observations and paired
robustness reports. Original tickets, pixel/truth/support hashes, known transforms
and spatial/pyramid maps remain explicit. Synthetic borders are excluded from both
inspection and evaluation. Model/decision revisions, exact variant membership and
truth/shared-support retention are checked before comparisons.

[Eleven original MIT projects](<../examples/opencv tools/input_shift_evaluation/README.md>)
reuse the raw-patch ONNX/reference controls. Stable dark-defect and uint16 pairs
retain **64-pixel truth** and **IoU 1.0** after a two-pixel pose shift and small
exposure change. Three sensitive clean controls reveal exposure, blur and odd-phase
pose false rejects: **50% overall**, **100% for the shifted view**. A loose threshold
has **100% false accepts** on labelled defects. Missing variants, mixed valid
reference revisions and cropped-away truth are explicit errors. These paired
synthetic views are correlated and are not independent physical camera captures.

Reports retain raw scores/deltas or explicitly declared probabilities, judgment
changes, source-grid truth IoU and mapped-baseline agreement on shared support.
Empty IoU unions and absent label populations remain null. Per-variant rates and
means separate sensitivity from the baseline. Independent NumPy translation,
separable Gaussian, exhaustive patch distances and mask arithmetic match graph
results within **3e-7**; native ONNX patch extraction agrees exactly.
All **10 asset pins** regenerate exactly.

**139 focused checks** and **59 installed checks** pass, including 90-degree pose
truth/pixels, high depth, parameter/identity/retention/budget guards, Debug/Lean,
JSON/XML/Save As, failed-input history and cold Run All teardown. All **399
source/wheel/installed modules** match; **61 package versions** remain unchanged.
ML/DNN is **50/62 (80.6%)**, overall **276/470 (58.7%)**, core **173/175 (98.9%)**.
Targeted cycle **19/20**, without a broad repeat. Next: **S2-52 learned instance
tracking masks**. See the [contract and qualification limits](input-shifts.md).

**Local image-model anomaly maps (S2-50)** add five blocks for explicit ONNX
feature grids, known-good reference training, source-grid inspection and sealed
reference save/load. NCHW/NHWC cell geometry, normalization, model/preprocessing
revisions and source pixel/ticket/frame identity are checked. Native Euclidean or
Manhattan nearest-reference search has explicit work/memory bounds; source-grid
distance, support and anomaly masks remain separate. Inclusive distance/area
decisions retain reference/threshold revisions without inventing confidence.

[Twelve original MIT projects](<../examples/opencv tools/local_anomaly/README.md>)
use a **268-byte** ONNX patch encoder and **768 reference vectors** from three
known-good synthetic surfaces. Held-out dark and missing-texture defects localize
to exactly **64 pixels**, matching independent truth. The normal maximum distance
is about **0.00555**. A weak one-pixel defect at **0.1098** is deliberately missed
by threshold 0.2, while a structural-defect-free brightness shift rejects all
**1024 pixels**. These raw pixel embeddings are controlled integration evidence,
not pretrained industrial-backbone accuracy or physical acceptance. Global bank
matching can miss rearranged known textures. Even-stride reduction is explicit;
it is not a representative coreset or a PatchCore reproduction.

Independent native ONNX patch extraction agrees exactly with NumPy, and native
distances match exhaustive float64 references within **2e-7**. All **15 asset
pins** regenerate exactly. **202 focused checks** pass, including Debug/Lean,
layouts, padding/selection, identities, model I/O, limits, high depth, failure
controls, JSON/XML/Save As, failed-input gating and cold Run All shutdown.
**58 installed checks** pass; **398 source/wheel/installed modules** match, with
**61 package versions** unchanged. ML/DNN is **49/62 (79.0%)**, overall **275/470
(58.5%)**, core **173/175 (98.9%)**. Targeted cycle **18/20**, no broad repeat.
Next: **S2-51 image-model evaluation under input shifts**. See the
[contract and limits](local-anomaly.md).

**Image-based regression (S2-49)** adds `ml.decode_regression` and
`ml.regression_metrics` around existing inference/receipts. Explicit vector or
NCHW scalar heads become named continuous values with units and scale/offset;
references yield signed residuals and optional value/error judgments. Model and
decoder/preprocessing revisions, source image/ticket/frame context and batch-row
identity remain recorded. Detailed single-image tensor hashes are checked; source
pixel hashes and capture independence are explicitly unverified. Aggregate reports
retain all residuals, MAE/RMSE/bias/max error and R², with unit/revision/dedup guards.

[Fifteen original MIT projects](<../examples/opencv tools/image_regression/README.md>)
fit seven synthetic widths with a native linear EPS-SVR and export a **298-byte**
ONNX mean-intensity width proxy. Graph-native SVR training is not part of this
increment. Three disjoint held-out widths have **MAE 0.000594 mm**, **RMSE 0.000710
mm**, maximum error 0.001065 mm under an assumed 0.1 mm/pixel scale. The dim control
has residual **-0.46366 mm**; the corresponding report has **MAE 0.1551 mm** and
fails. This exposes the trained lighting/area assumption; it is not physical
calibration, geometric bead measurement or production accuracy evidence.

Independent native SVR/ONNX and NumPy calculations agree within **2e-5** output
units for ONNX and **2e-7** for SVR. All **30 asset pins** reproduce exactly.
**184 focused checks** pass across decoding, receipts, reference/identity gates,
metrics, existing inference/batch/model/catalog contracts, Debug/Lean, high depth,
valid failures and invalid heads/models, row receipts, JSON/XML/Save As, failed
inputs and cold one-/three-image Run All teardown. **67 installed checks** pass;
all **397 release-source/wheel/installed modules** match, with **61 package versions**
unchanged. ML/DNN advances to **48/62 (77.4%)**, overall **274/470 (58.3%)**, core
**173/175 (98.9%)**. Targeted cycle **17/20**, without a broad repeat. Next:
**S2-50 image-model anomaly maps**. See the [contract](image-regression.md).

**Rotated crop classification (S2-48)** adds the reusable `cv.crop_pose` primitive,
then composes existing blob poses, DNN/class decoding and bounded parallel
inspection ToolBlocks. Affine pose scale/shear and half-pixel crop geometry remain
explicit. Masks/regions/alpha define measured support; strict rejects unsupported
samples, while Pad reports coverage and a normal judgment. Crop encoding/depth,
spatial/pyramid transforms, child tickets and parent/feature references remain
intact. An annotation-only step now emits a completed empty layer when graphics
are disabled, avoiding false unfinished-buffer errors in Lean per-part graphs.

[Eleven original MIT projects](<../examples/opencv tools/rotated_crop_classification/README.md>)
use analytically drawn rotated parts and a **4,313-byte** native-trained linear-SVM
ONNX classifier. Twenty-four canonical noisy windows train the model; held-out
scene seeds differ. Measured blob moments provide an unoriented 180-degree axis,
which does not change either local stripe class. Five textured parts pass at the
illustrative 0.9 threshold (minimum about **0.9966**); an unmarked part scores
**0.5014** and fails. No-alignment has zero passes; all-known has six; horizontal-
only acceptance has three passes/three failures. Serial/parallel results agree.
These related controls do not establish industrial accuracy, calibrated confidence
or general unknown-class rejection. All **33 asset pins** and source records remain.

Independent moment/coordinate/bilinear and native/NumPy logit references differ
by less than **0.501 uint8 code units** and **5.4e-7 logits**. **173 focused
checks** pass, including relevant existing crop/pose/annotation/parallel contracts,
Debug/Lean, high depth, masks, gates, strict/padded failures, exact regeneration,
nested JSON/XML/Save As and cold one-image worker teardown. **53 installed
checks** pass; all **396 release-source/wheel/installed modules** match and **61
package versions** remain unchanged. One existing editor check initially hit its run-time limit; its isolated
recheck and the remaining affected checks passed.
ML/DNN advances to **47/62 (75.8%)**, overall **273/470 (58.1%)**, core
**173/175 (98.9%)**. Targeted cycle **16/20**, without a broad repeat. Next:
**S2-49 image-based regression**. See the [contract](pose-crop-classification.md).

**Cascade-based image detection (S2-47)** adds `ml.cascade_detect`: bounded,
optionally SHA-pinned modern HAAR/LBP XML, native boxes/weights/neighbors modes,
scale/size/group controls, working equalization and box-center/coverage selection.
Negative stage weights remain intact unless their explicit filter is enabled;
neighbor counts remain separate. Native nearest-scale fallback is reported and
optional strict size filtering enforces requested bounds. Source pixels/depth/
encoding, ticket/frame payloads, graphics policies and shared failure handling
remain unchanged. The CPU scope is shared with HOG and restores thread preference.

[Fifteen projects](<../examples/opencv tools/cascade_detection/README.md>) include
unchanged OpenCV 4.13.0 model XML qualified under OpenCV 5, the public-domain NASA
portrait, a two-size composition and valid empty/count/weight/model-pin controls.
The HAAR portrait box is **[176,65,97,97]**, with weight about **5.82965** or **37
neighbors**; LBP returns [170,63,107,107]. Both overlap the coarse manual ROI above
0.7 IoU; the composed view yields two faces. Ungrouped HAAR returns 40 windows,
including extras with negative margins. A 97×97 request selects native 100×100;
strict size rejects it. These are bounded CPU integration controls, not face or
industrial accuracy evidence. Source terms, six asset pins and license are retained.

**151 focused checks** pass across native references, parameter/catalog contracts,
Debug/Lean, uint16/encoding/payloads, selections and resource bounds, invalid model/
native exception recovery, exact regeneration, JSON/XML/Save As, input gates and
cold Run All/parallel/preview teardown; existing HOG, KCF and native context checks
remain passing. All **45 installed checks** pass. The wheel matches all
**395 release-source modules**, with **61 package versions** unchanged. ML/DNN
advances to **46/62 (74.2%)**, overall **272/470 (57.9%)**, core **173/175 (98.9%)**.
Targeted cycle **15/20**, without a broad repeat. Next: **S2-48 rotated crop
classification**. See the [contract](cascade-detection.md).

**HOG sliding-window detection (S2-46)** adds four reusable blocks: model
configuration, native detection and strict detector save/load. Native people
presets, explicit float32 coefficients and binary linear HOG-SVM conversion share
a revisioned geometry/weights contract. Search exposes scale/stride/padding,
native grouping, mask/region filtering, raw margins and independent IoU suppression.
Source pixels, encoding, depth, ticket/frame context and graphics policy remain
shared; count failures are distinct from model/native exceptions.

[Thirteen projects](<../examples/opencv tools/hog_detection/README.md>) use original
MIT synthetic parts with two exact boxes, separate query noise and 23 pinned
assets. At threshold 0.5 both one/three-level searches retain the two known parts;
at zero, suppression retains six results including four extras. An independent
501-window descriptor-dot-product reference agrees on all native candidate boxes,
with maximum margin difference below **3.3e-8**. Native stock people presets are
checked only on blank images. This qualifies CPU integration, not general
industrial/pedestrian accuracy, calibrated confidence or a speed improvement.

Cold Qt worker testing reproduced a native OpenCL device-release abort. Native
context preparation now occurs before short-lived workers, including nested
ToolBlocks/parallel inspections; HOG CPU search restores its calling-thread OpenCL
preference. The existing KCF startup safeguard remains covered. Project loading
stays inert. Search-work/resource limits reject excess work before native search
and suppression, without silently truncating detections.

**188 focused checks** pass, including independent native references,
Debug/Lean, strict model failures, uint16 and payload preservation, input gates,
JSON/XML/Save As and cold Run All/parallel/preview teardown. All **39 installed
example/native-runtime checks** pass. The installed wheel matches all **394
release-source modules**, with **61 package versions** unchanged.
ML/DNN advances to **45/62 (72.6%)**, overall **271/470 (57.7%)**; core remains
**173/175 (98.9%)**. Targeted cycle **14/20**, without a broad repeat. Next:
**S2-47 cascade-based image detection**. See the [contract](hog-detection.md).

**Object landmarks with model-specific skeletons (S2-45)** extend the existing
decoder instead of adding a person-specific wrapper. Configurable row columns,
flat exports, separate visibility/presence activation and score aggregation,
an independent scalar object gate and explicit scaled-index geometry support
additional landmark heads. Named/reordered identities remain stable; absent
points and their incident links can be hidden. Current image pixels/context,
preview, diagnostics, parameter validation and failure behavior remain shared.

The [contract](object-landmarks.md) and
[nine projects](<../examples/opencv tools/object_landmarks/README.md>) reuse
existing NHWC preparation and sealed inference with an unchanged **5,557,238-byte**
OpenCV Zoo MediaPipe Pose model and an attributed public-domain NASA portrait.
The selected 33-point skeleton excludes six auxiliary rows and world coordinates.
At minimum visibility/presence 0.8, **28/33 points and 28/35 links** remain;
indices **16,18,19,20,22** are suppressed. Presence alone accepts all 33.
Blank input has object score about **7.3e-12** and no accepted points. Missing
right wrist produces no pose. Independent direct native and NumPy mapping/score/
topology references match within **0.0002 source pixels** and **1e-6 score**,
with exact accepted identities/links. The supplied cropped portrait nevertheless
produces confident unsupported body predictions. These are configured-adapter
controls, not annotated localization/visibility accuracy or physical pose proof.

**159 focused checks** pass across the existing decoder and twelve original
graphs, generic score/column/layout/origin controls, parameter/resource bounds,
native examples and catalog/reference contracts. All **23 installed example
checks** pass, including exact assets/regeneration, JSON/XML/Save As, pinned
model/preprocessing integrity, input gates and cold one-image Run All teardown.
Only eight optional default fields were added to the original twelve graphs;
their existing values, connections, images and models remain unchanged.
All **392 release-source/wheel/installed modules** match and **61 package versions**
remain unchanged. The release includes the committed FoundationPose example
publication; unrelated ongoing plugin work is preserved. ML/DNN is
**44/62 (71.0%)**, overall **270/470 (57.4%)**, core **173/175 (98.9%)**.
Targeted cycle **13/20**, without a broad repeat. Next: **S2-46 HOG sliding-window
object detection**. Real SuperPoint, EXR, useful LK-pyramid reuse and accelerator
qualification remain open.

**Visual-word image retrieval (S2-44)** adds seven reusable feature, vocabulary,
signature, gallery, ranking and portable model I/O blocks under OpenCV → ml.
SIFT uses deterministic initialization and native Euclidean k-means; ORB retains
actual farthest-first binary representative words and uses Hamming/Hamming2.
Saved active detector settings, codebook revisions, normalization and assignment
thresholds prevent incompatible signatures from sharing a gallery. Exact ranking
exposes four metrics, inclusive thresholds, stable ties and explicit empty results.
Current images remain unchanged; optional drawable centers/labels and histogram
plots reach existing review/filmstrip tools. Lean preserves numeric decisions.

The [contract](visual-words.md) and
[twelve projects](<../examples/opencv tools/visual_words/README.md>) train only on
six original MIT part-like motif views. Three held-out rotated/noisy/darker queries
rank the intended label first with SIFT, ORB and Hellinger signatures. Raw-frequency
cosine distances are **0.0119/0.0321/0.0396** for SIFT and
**0.0057/0.0158/0.0871** for ORB. Independent native extraction and NumPy
Euclidean/bit-count assignment have no differing word IDs; SIFT roundoff is below
**2.8e-5**, ORB distances agree exactly and saved pipelines match the reference
signatures/ranks. A shuffled-quadrant image still ranks as washers: spatial layout,
pose and pickability are not verified. An intentionally strict threshold rejects
a known view. These controlled results do not establish production accuracy.

**148 focused checks** pass across native/reference words and metrics, WTA 2/3/4,
selection/alpha/depth, active identities, model integrity, input gates, failures,
resource bounds, shared descriptor/PCA helpers and catalog/reference contracts.
All **29 installed example checks** pass, including exact regeneration, portable
JSON/XML/Save As and cold three-frame Run All teardown. All **392 release-source/
wheel/installed modules** match; **61 package versions** remain unchanged. The
release includes the committed GDRNPP worker fix and excludes another chat's
unfinished FoundationPose example work. ML/DNN is **43/62 (69.4%)**, overall
**269/470 (57.2%)**, core **173/175 (98.9%)**. Targeted cycle **12/20**, without
a broad repeat. Next: **S2-45 object landmarks with model-specific skeletons**.
Real SuperPoint, EXR, useful LK-pyramid reuse and accelerator qualification remain open.

**Image-feature outlier inspection (S2-43)** extends the native covariance and
Mahalanobis tools to image descriptor batches with exact preprocessing/PCA
identity, saved row normalization, float64 fitting, explicit sample/population
and fixed-center policies, regularization and portable model save/load. Current
review images retain their pixels/ticket/grid and receive drawable window-level
judgment outlines. The outline does not localize defects; Lean omits graphics.

The [contract](feature-outliers.md) and
[thirteen projects](<../examples/opencv tools/feature_outliers/README.md>) use
nine original known-good training images and separate held-out controls. Raw
known-good distances are **2.41–2.53**, versus **17.09** for the crack and **29.63**
for the missing arc at the illustrative limit **4**. The subtle edit scores
**2.53 and passes**: this is a documented miss, not a sensitivity claim. Independent
NumPy covariance/quadratic-form and native references agree within **3e-14**.
L2, singular/no-ridge, changed descriptor and same-size wrong PCA revision cases
expose normalization and compatibility limits. Default 324-value HOG also works
directly; PCA is optional under the configured work/workspace bounds.

**141 focused checks** pass across covariance, examples, shared descriptor/PCA
helpers, catalog and references. All **32 installed example checks** pass, with
exact regeneration/assets, JSON/XML, portable Save As, input gates and a cold
three-frame Run All worker. All **391 release-source/wheel/installed modules**
match and **61 package versions** remain unchanged. The release includes the
other chat's committed GDRNPP review; its unfinished FoundationPose example work
is preserved outside this increment. ML/DNN is **42/62 (67.7%)**, overall
**268/470 (57.0%)**, core **173/175 (98.9%)**. Targeted cycle **11/20**, without
a broad repeat. Next: **S2-44 bag-of-visual-words image retrieval**, with a trained
codebook, image-level histograms and held-out ranking. Real SuperPoint, EXR,
useful LK-pyramid reuse and accelerator qualification remain open.

**Image color/texture mixtures (S2-42)** add four native EM training,
classification and portable model I/O tools under OpenCV → ml. Normalized color
or selected local mean/std features expose model-specific components, native
posteriors, absolute density, accepted/unknown/support masks and explicit judgment
limits. Auto and manual Gaussian-responsibility starts, covariance structures,
regularization and bounded work are configurable. Spherical fits use equivalent
diagonal prediction; native multidimensional trainE binding remains unqualified.

The [contract](image-mixtures.md) and
[thirteen projects](<../examples/opencv tools/image_mixtures/README.md>) include
original MIT surfaces with separate training/query noise and independent edit
masks. The color example rejects exactly **120 edited pixels**, with no extras or
misses, even though every winning posterior is **1**. Disabling density intentionally
accepts the edit. Independent native predict2 and Gaussian references agree within
**2.3e-13**. Texture has **3,400 supported centers** from **4,480 selected pixels**;
it flags **192 of 256 edited pixels**, misses **64** at mixed neighborhoods and adds
none. These controls expose limits rather than establish production sensitivity.

**93 distinct focused checks** pass for native/reference fitting and scoring,
all covariance structures, encoding/depth/alpha, support/region/ticket/pyramid
contracts, bounded failures/recovery, model integrity, catalog and saved projects.
All **31 installed example checks** pass, including exact regeneration, JSON/XML,
portable Save As and a cold one-image Run All worker with clean shutdown.
All **387 release-source/wheel/installed modules** match; **61 package versions**
are unchanged. The release copy excludes another chat's unfinished pose-plugin
changes, which remain untouched in the shared checkout. ML/DNN is **41/62 (66.1%)**,
overall **267/470 (56.8%)**, core **173/175 (98.9%)**. Current targeted cycle
**10/20**, without a broad repeat. Next: **S2-43 image-feature outlier detection**,
qualifying the existing covariance/Mahalanobis tools on known-good variation and
held-out image defects. Real SuperPoint, EXR, useful LK-pyramid reuse and accelerator
qualification remain open.

**Image-descriptor PCA (S2-41)** qualifies the existing native fit/project
tools on image descriptors and adds portable model save/load. Bounded row groups,
source preprocessing, exact mean/basis revisions, count/variance/L2/fixed-center
controls and per-row reconstruction errors support matching downstream classifiers.
Changed HOG settings and a different valid same-size PCA model are rejected.
Explicit dimensions-only operation is unverified and gets a distinct output
contract. Reconstructed features also keep a distinct identity, including L2 units.
Legacy numeric models and the existing table project remain compatible.

The [contract](descriptor-pca.md) and
[ten projects](<../examples/opencv tools/descriptor_pca/README.md>) use original
MIT stripe windows: six for fitting and three with disjoint pixel hashes for
held-out checks. Native HOG has **324 values**; **two PCA components** retain
**99.9764%** training variance. Both known held-out orientations retain their raw
nearest-neighbor labels. Their reconstruction RMSE is **0.00407/0.01636**, versus
**0.14491** for the diagonal control, above the chosen **0.03** demonstration
limit. The unguarded classifier still assigns the diagonal to a known class.
An independent native HOG/NumPy SVD reference checks the saved subspaces and
labels. These controls establish neither general accuracy nor a speed benefit.

**138 distinct focused checks** pass across native/SVD parity, contracts,
float64/fixed-center and L2 behavior, strict/bounded models, failures/recovery,
graphics/provenance, existing numeric and K-nearest behavior, catalog and references.
All **26 installed example checks** pass, including exact regeneration, portable
Save As/XML and a cold two-frame Run All worker with clean shutdown. All
**386 source/wheel/installed modules** match; **61 package versions** are unchanged.
ML/DNN is **40/62 (64.5%)**, overall **266/470 (56.6%)**, core **173/175 (98.9%)**.
Current targeted cycle **9/20**, without a broad repeat. Next: **S2-42 texture and
color mixture classification**, using persisted native EM models and held-out image
samples. Real SuperPoint, EXR, useful LK-pyramid reuse and accelerator qualification
remain open. Concurrent completed Deflectometry examples are indexed from their
owner-reported publication; this increment does not repeat their validation.

**Learned video box tracking (S2-40)** adds `sequence.track_vit` through the
existing seeded native sequence lifecycle. The small unchanged Apache ViTTrack
model is included with exact publisher hash/notice, so all nine projects run
offline. Native mean/std, response threshold and DNN controls are exposed; explicit
Classic/New CPU import, immutable snapshots and sealed settings/preparation are
recorded. Changed model bytes cannot silently reuse the old native state.

The [contract](learned-tracking.md) and
[nine projects](<../examples/opencv tools/learned_tracking/README.md>) qualify
warm-up, score/contrast/jump/selection gates, loss/expiry, explicit detector
reseed, reset/stream/context changes, independent/editor handle ownership and
bounded crop/model allowance. Current image/status and a current native score
remain available while unready/lost boxes and poses are withheld. Score is a
window-weighted response, not a probability; pose angle follows image axes.
Lean skips graphics while preserving native state/acceptance.

Independent native evaluation on artificial translations of licensed public
T-LESS imagery gives minimum box **IoU 0.93284** and maximum center error
**1.11804 pixels** across six updates. A blank frame has score **0.09838**, below
the configured **0.2** threshold. This is controlled clip/box evidence, not
recorded camera motion, segmentation ground truth or physical part pose.

**104 focused checks** pass across native behavior, all projects, model contracts,
registry and documentation. **23 installed example checks** and a cold installed
Run All worker pass, with seven frame events for seven inputs and clean teardown.
Sealed Save As/XML starts fresh native state and retains exact weights/notices.
All **386 source/wheel/installed modules** match; **61 package versions** are
unchanged. ML/DNN is **39/62 (62.9%)**, overall **265/470 (56.4%)**, core
**173/175 (98.9%)**. Current targeted cycle **8/20**, without a broad repeat.
Next: **S2-41 image-descriptor dimensionality reduction**: qualify the existing
PCA tools in a persisted descriptor pipeline on held-out images and retain the
feature model revision. Real recorded tracking/occlusions, real SuperPoint,
native EXR, useful LK-pyramid reuse and accelerators remain open.

**Learned optical flow (S2-39)** adds `ml.optical_flow` over shared ONNX
snapshots/contracts/receipts. Two named or concatenated frames expose explicit
layouts, normalization, xy/yx order, fixed component affine rules and independent
head/network/source-pixel scaling. Output vectors index the original first grid
and map first to second. Both tickets/grids/recipes/pyramids survive; consecutive
frames need not share a ticket. Padded/invalid contributors and fractional endpoint
masks reduce support rather than clipping vectors. Optional content-bound image
and field manifests let existing motion consumers reject wrong directions/images.

The [contract](learned-flow.md) and
[twelve projects](<../examples/opencv tools/learned_flow/README.md>) qualify nine
arithmetic controls and three unchanged pinned BSD/MIT RAFT Classic/CPU paths.
The full-size output is selected by name because native terminal order differs
between engines. Independent source-grid references on artificial translations
of licensed public T-LESS texture report mean endpoint errors **0.01861**,
**0.01457** and **0.00297 source pixels** for positive/negative/zero motion.
All three retain the fixed evaluation interior; this is not recorded optical
motion, physical displacement or occlusion qualification. Supported ramp warps
and NaN-preserving native flow-file round trips provide separate consumer evidence.

Drawable arrows reference the first image, with a bounded sampling stride.
Lean/graphics-off skips previews, drawings and unexposed magnitude/angle maps
without changing numerical vectors/support. Empty selections skip model I/O;
native/shape exceptions clear the cache without a new output event.

**148 focused checks** pass across quantities, pairing, consumers, saved examples,
shared model contracts, registry and reference documentation. **29 installed
example checks** and a cold installed native worker pass, including sealed Save
As/XML and clean teardown. All **385 source/wheel/installed modules** match;
**61 package versions** are unchanged. ML/DNN is **38/62 (61.3%)**, overall
**264/470 (56.2%)**, core **173/175 (98.9%)**. Current targeted cycle **7/20**,
without a broad repeat. Next: **S2-40 learned video object tracking**, with pinned
assets and annotated init/update/loss/reset evidence. Real SuperPoint, native
EXR, useful LK-pyramid reuse and accelerator qualification remain open.

**Learned stereo disparity (S2-38)** adds `ml.stereo_disparity` over shared
ONNX model contracts/receipts. Two named or concatenated views expose explicit
layouts, normalization, head/network/source pixel units and affine/sign conversion.
Disparity stays on the original left grid as `x_left - x_right`; rounded-letterbox
padding, raw invalid contributors and predicted right-view mask/boundary support
remain invalid rather than clipped. Ticket policy, both camera frames, recipe and
pyramid references are retained; rectification is caller-supplied, not inferred.

The [contract](learned-stereo.md) and
[twelve projects](<../examples/opencv tools/learned_stereo/README.md>) qualify nine
original arithmetic controls and three unchanged pinned Apache HITNET ETH3D
New/CPU controls. The exact artifact imports/executes with New; Classic rejects
GatherND, so its engine is selected explicitly without silent retry. A known
3-pixel plane and 0.1 m baseline reproject to independently calculated camera rays
at 8/3 m depth. Native pairs use artificial shifts of a licensed public T-LESS
image, not physical stereo captures or those objects' measured depths.

Independent direct-native source-grid references report **0.03025/0.03049 source
pixel MAE** for 8/16-pixel shifts with full interior retained support. The zero
plane has **0.20038 pixel MAE** over the full evaluation region and **94.12%**
retained support under nonnegative-contributor/correspondence gating. Metrics
and support are reported separately; coverage is not matching confidence.

**144 focused checks** pass across quantity/geometry, saved examples, shared model
contracts, registry and documentation. **29 installed example checks** and a cold
installed native worker pass, including sealed Save As/XML, Debug/Lean and exact
artifact/preparation evidence. All **384 source/wheel/installed modules** match;
**61 package versions** remain unchanged. ML/DNN is **37/62 (59.7%)**, overall
**263/470 (56.0%)**, core **173/175 (98.9%)**. Current targeted cycle **6/20**,
without a broad repeat. Next: **S2-39 learned optical flow**, with explicit paired
frame direction, displacement scale, source support and known motion. Physical
stereo/occlusion accuracy, real SuperPoint, native EXR, useful LK-pyramid reuse and
accelerator qualification remain open.

**Optional-input completed plugin review** now accepts an explicit
`snapshot_processed_execution(input_ports=(), ...)` after a valid Debug
completion that consumed no wired inputs, such as a file/manifest-driven tool.
The result/report packets retain executed evidence and private copy isolation;
capture never inserts an input, executes processing or invokes training.
Required-input, owner-thread, active/closed, exception and missing-output guards
remain. An internal per-completion input-retention marker prevents a profile
switch or restored snapshot from recreating discarded history. Default and
input-only captures retain their previous availability checks. See
[plugin review contracts](plugin-dialogs.md#review-one-completed-execution-without-rerunning).

**104 focused checks** pass across paired/connected/input/cloud captures, review
dialogs and run profiles, including nine new optional-input/retention cases.
The installed wheel passes all **27 paired snapshot checks** plus **28 monocular
example checks**; all **383 source/wheel/installed modules** match and **61 package
versions** are unchanged. This shared-contract repair was checked against the
affected suites without repeating the broad audit. It is outside the vision
denominator; current targeted cycle **5/20**. Next remains **S2-38 learned stereo
disparity**.

**Learned monocular depth (S2-37)** adds `ml.monocular_depth` over shared
ONNX contracts and receipts. Fixed affine head values, explicit relative/metric
and inverse conventions, m/mm, output layout, normalization, resize and bounds
are exposed. Relative maps use a data port and never emit physical Depth.
Metric conventions are caller declarations with `metric_validated: false`.
Source-center resampling conservatively rejects padded/invalid contributors;
selection gates output while preserving source context, tickets and coordinates.
Coverage judgments are separate from model confidence and diagnostic display.

The [contract](monocular-depth.md) and
[eleven projects](<../examples/opencv tools/monocular_depth/README.md>) qualify
nine arithmetic controls, exact metric camera-ray XYZ and two explicitly
prepared unchanged MIT MiDaS v2.1 Small Classic/CPU paths. The real CC BY 4.0
T-LESS capture has 387,684 positive reference depth pixels; reference depth is
never supplied to inference. Independent native/bilinear samples agree, and
near/far ordering is **97.20%** on 3,609 eligible pairs. An evaluation-only
inverse-depth fit on the left half gives **51.36 mm** RMSE on the right half,
worse than the **40.70 mm** constant-depth baseline. This is one acquisition,
not independent metric calibration; MiDaS output remains relative.

**124 focused checks** pass across quantity/geometry contracts, all saved
examples, model contracts, registry persistence and reference documentation.
Sealed Save As/XML, ignored pinned model preparation, Debug/Lean and cold native
background teardown are checked. **28 installed example checks** and an installed
cold worker pass; all **383 source/wheel/installed modules** match and **61 package
versions** remain unchanged. ML/DNN is **36/62 (58.1%)**, overall **262/470 (55.7%)**,
core **173/175 (98.9%)**. Current targeted cycle **4/20**, without a broad repeat.
Next: **S2-38 learned stereo disparity** with paired-image preparation, known
disparity, source masks/frames and explicit pixel units. Real SuperPoint, native
EXR, useful LK-pyramid reuse and accelerator qualification remain open.

**Learned image restoration (S2-36)** adds `ml.restore_image` over shared ONNX
inference, model snapshots and revisioned receipts. Same-grid direct/residual
heads expose normalization, NCHW/NHWC, depth/color/alpha and source selection.
Whole-image or bounded context-tile processing writes disjoint cores without
resizing or moving source coordinates. Empty selections/blend zero skip model
I/O; native/shape errors reset the model and emit no new output event.

The [contract](learned-restoration.md) and
[thirteen projects](<../examples/opencv tools/learned_restoration/README.md>)
qualify nine original arithmetic controls and four explicitly prepared native
DnCNN-25 paths. The MIT source weights remain unchanged; a deterministic
dynamic-shape ONNX export agrees with independent source tensor arithmetic
within 2.2352e-6 normalized units. No training or remote Python code runs, and
application inference uses OpenCV. Private local preparation retains exact
source/export hashes and sealed settings; authoring packages are not new runtime
dependencies.

Independent clean/degraded references report Gaussian/median/learned errors,
flat/texture behavior, false/erased crack pixels and tile seams. Learned MSE
improves from 628.3195 to 14.4515 on the noisy control, but erases all 29 faint
crack pixels. On low-noise input MSE worsens from 4.1516 to 11.8902. A 17-pixel
context matches whole inference within 2e-6 normalized units on these controls;
zero context differs by up to 30 integer samples. Deliberate fidelity and seam
checks fail independently of successful inference. Other/nonlocal models need
their own tile and defect-sensitivity qualification.

**128 focused checks** pass across restoration, saved examples, model contracts,
registry persistence and offline documentation. **31 installed example checks**
and a cold background worker pass, including nine current native context calls
and clean process exit. All **382 source/wheel/installed modules** match;
**61 package versions** are unchanged. Python 3.14.3/OpenCV 5.0.0 contrib 5.0.0.93
remain in use. ML/DNN is **35/62 (56.5%)**, overall **261/470 (55.5%)**, core
**173/175 (98.9%)**. Current targeted cycle **3/20**, without a broad repeat.
Next: S2-37 learned monocular depth with explicit relative/metric conventions
and known depth imagery. Real SuperPoint, native EXR, useful LK-pyramid reuse
and accelerator qualification remain open.

**Learned single-image super-resolution (S2-35)** adds `ml.super_resolution`
over native `dnn_superres`, with an unchanged pinned Apache FSRCNN x2 CPU model.
The [contract](super-resolution.md) and
[eight projects](<../examples/opencv tools/super_resolution/README.md>) qualify
exact native pixels, source color/alpha, explicit high-depth quantization,
mask/region output selection, nominal spatial/pyramid mapping and byte-preserving
model assets. A bounded per-block native cache imports private hashed snapshots;
source bytes are verified every inference activation. Independent instances can
execute concurrently, and native creation is guarded around layer registration.

The independent retained benchmark compares learned, linear, cubic and Lanczos
results against original known pixels, feature sizes and flat-field noise.
Learned output lowers clean-control MAE (1.1711 versus cubic's 1.7218), but still
loses the one-pixel crack, shrinks a thresholded circle from 73x73 to 71x71,
erases 27 dark-detail pixels versus cubic's 26, and changes 30 initially uniform
samples. On noisy input its flat standard deviation exceeds linear's. These
controls expose reconstruction changes, not added measured resolution or physical
dimensional accuracy. Other exports/scales/devices and multi-output S2-58 remain
separate qualification.

**76 focused checks** pass across native contracts/examples, registry persistence
and offline reference documentation. Fresh-process background checks caught and
fixed an unnecessary CPU device-enumeration path that initialized OpenCL on a
worker and failed during driver teardown. CPU execution now avoids that query;
the cold worker and installed example suite exit cleanly. No global OpenCL
setting was changed. The installed package passes **21 example checks**;
all **381 source/wheel/installed modules** match, and all **61 package versions**
are unchanged. Python 3.14.3/OpenCV 5.0.0 contrib 5.0.0.93 remain in use.

The S2-35 checkpoint reached ML/DNN **34/62 (54.8%)**, overall **260/470 (55.3%)**,
core **173/175 (98.9%)**, targeted cycle **2/20**, without a broad repeat.
The separately owned
[SimpleBinPicking completed Results review](<../examples/Simple Plugins/bin_picking/dev/completed_runtime/README.md>)
is indexed; its plugin/native validation is owner-reported. The next item was S2-36 learned
image restoration. Real SuperPoint, native EXR, useful LK-pyramid consumption
and accelerator qualification remain open.

**Constrained OCR decoding (S2-34)** adds `ml.recognize_constrained_text`
without changing existing greedy OCR defaults or sealed projects. Alphabet and
optional exact-word constraints support raw greedy verification or bounded
label-prefix beam search. Retained sequences receive exact log-domain CTC
forward rescoring; ranking keeps original model mass, never dictionary-normalized
confidence. Optional alternatives, selected Viterbi time-step evidence, pruning
counts and lexicon identity remain inspectable. Blank-dominance and optional
greedy-relative gates expose/reject forced dictionary reads.

The [contract](constrained-ocr.md) and
[eleven projects](<../examples/opencv tools/constrained_ocr/README.md>) qualify
independent exhaustive alignment references, image-dependent native probability
and logit controls, explicit rejection cases and an unchanged pinned Apache CRNN
reading three printed labels. **166 focused checks** pass across new decoding,
native examples, existing batch OCR and model contracts. They cover repeats,
nonzero blanks, multi-character labels, extreme/zero probabilities, finite search
limits, resource recovery, Debug/Lean, source tickets/pixels, pinned lexicon files
and JSON/XML relocation. Finite beam search has no global-optimum guarantee;
exact label-sequence scores are not calibrated correctness or a sum over all
tokenizations of the same text. Character spans are model steps, not pixel boxes.

The S2-34 checkpoint reached ML/DNN **33/62 (53.2%)**, overall **259/470 (55.1%)**,
core **173/175 (98.9%)**, targeted cycle **1/20**. At that checkpoint all **380
source/wheel/installed modules** matched; **61 package versions** were unchanged.
The installed package passes **25 new example checks** and a cold background
worker returns three native reads in one acquisition. Python 3.14.3/OpenCV 5.0.0
contrib 5.0.0.93 remain in use. The separately owned
[Simple3DMeasure completed Results review](<../examples/Simple Plugins/3d_measure/dev/completed_runtime/README.md>)
is indexed; its plugin/native validation is owner-reported. The next item was S2-35 learned
single-image super-resolution; real SuperPoint, native EXR and usable LK-pyramid
consumption remain open. No broad rerun was needed for this targeted increment.

**Batched region OCR (S2-33)** adds `ml.recognize_text_batch` over the existing
native batch preparation/inference path. Explicit TNC/NTC heads normalize to
ordered per-region CTC rows. Source quads/IDs/tickets/recipes, crop homographies,
raw texts, token step spans, local blank/confidence/skipped status and accepted
aggregate reads remain inspectable. A shared output-axis extension leaves
ordinary image inference on its original axis-zero contract. The older
single-region recognizer now uses the engine-preserving snapshot loader.

The [contract](batch-ocr.md) and
[eight projects](<../examples/opencv tools/ocr_batch/README.md>) qualify original
MIT dynamic arithmetic models on N=3 and variable/padded tails, independently
matching single-crop paths/confidence. An unchanged hash-pinned Apache CRNN
reads `lot2048`, `pnax12`, `pass`, agrees with the separate recognizer and
explicitly remains fixed N=1; unsupported batch declarations do not silently
fall back. **145 focused checks** pass across the new OCR, existing batch/model
contract and single-region OCR suites. They cover glyph/CTC references,
Debug/Lean, RGB/uint16 preservation, metadata conflicts, vocabulary digest,
limits/recovery and JSON/XML relocation. Confidence is the geometric mean of
emitted run peaks, not a calibrated string probability or summed CTC posterior.
The block handles multiple regions of one acquisition, not multi-ticket input
collection. Lexicon/prefix decoding is separately qualified by S2-34 above.

ML/DNN is **32/62 (51.6%)**, overall **258/470 (54.9%)**, core
**173/175 (98.9%)**. The twenty-increment cycle is closed by the broad audit and **293** scoped
rechecks above; the next targeted cycle began at **0/20**. At that checkpoint all **378 source/wheel/installed modules** matched,
and all **61 package versions** remain unchanged. The installed package passes
**20 example checks** and a cold background worker returns three current native
reads from one acquisition. Python 3.14.3/OpenCV 5.0.0 contrib 5.0.0.93 remain
in use. The separately owned
[Simple3DLocate completed Results review](<../examples/Simple Plugins/3d_locate/dev/completed_runtime/README.md>)
is indexed; its native/plugin validation is owner-reported. The next item was S2-34
constrained OCR decoding, while real SuperPoint, native EXR and useful
LK-pyramid consumption remain open.


**Pinned text detection (S2-32)** qualifies the Apache-2.0 PP-OCRv3 English
model through existing DNN inference and `ml.text_regions`. Preparation verifies
the exact 2,423,490-byte artifact, seals BGR normalization/white-letterbox/CPU
settings and remains explicitly offline once prepared. The observable 736x736
map feeds external-contour scoring, optional DB-style rectangle expansion,
reference ROI and count/truncation judgments. The decoder now correctly maps
head centers through network edges to source centers when scales differ;
tickets, known roots/root dimensions and recipes must agree.

The [contract](text-detection.md) and
[eight examples](<../examples/opencv tools/pinned_text_detection/README.md>)
qualify original MIT industrial-style glyph fixtures with independent polygons,
known 12-degree rotation, joined/separate text and ordinary blank/count/
truncation failures. **49 focused tests** pass, including the existing OCR
suite, Debug/Lean native cases, Classic/New CPU agreement, at least 95% polygon
IoU against native DB on an identity-grid reference, exact half-pixel/DB-offset
references, budget/context rejection/recovery and JSON/XML relocation. Numeric
regions and unchanged source format/depth/payload survive graphics suppression.
No OCR text is invented: character recognition, natural-image application
accuracy and accelerator qualification remain separate. Installed module and
package verification passes: all **377 source/wheel/installed module files**
match, and all **61 package versions** remain unchanged. The installed package
passes **21 example checks** and the cold background worker returns three current
regions from one acquisition. Python 3.14.3/OpenCV 5.0.0 contrib 5.0.0.93
remain in use.

ML/DNN is now **31/62 (50.0%)**, overall **257/470 (54.7%)**, core
**173/175 (98.9%)**. Targeted cycle **19/20**; no broad suite repeated. Next:
batched OCR recognition and per-region order/confidence qualification (S2-33).
Real SuperPoint extraction, native EXR and useful LK-pyramid consumption remain
open. The separately owned [SimpleClassify completed-run Results review](<../examples/Simple Plugins/image_classification/dev/completed_runtime/README.md>)
is indexed; its plugin validation remains owner-reported.


**Tiled semantic segmentation (S2-30)** adds optional array-backed class evidence
from `ml.decode_segmentation` and `ml.fuse_tile_segmentation` after ordinary
Crop/Resize, DNN and Join branches. Probability means or nearest-label votes use
uniform/feather weights on the reference grid. Known tickets, roots, ordered
classes, pyramid contexts and recipes must agree. Unknown pixels remain `-1`;
failed tiles, incomplete coverage and area limits retain current failing outputs
with reasons. Reference image format, depth and auxiliary payload stay intact.

The [contract](tiled-segmentation.md) and
[nine projects](<../examples/opencv tools/segmentation_tile_fusion/README.md>)
qualify original MIT pixel-dependent ONNX equations against independent labels
and a separate whole-image execution. Red parts cross both overlap boundaries
without splitting. Classic/New CPU engines, downscaled tiles, ROI, empty/area/
coverage/failed-tile controls, bounded arrays/work, context rejection/recovery,
Debug/Lean graphics and JSON/XML relocation are checked. **147 targeted tests**
pass, including the existing semantic decoder suite. Full class export stays off
by default; label votes explicitly report vote fractions rather than model
probabilities. Supported maps are crop/scale/flip/right-angle; learned accuracy,
context halos, instance identity fusion and gigapixel streaming are outside this
qualification. The rebuilt/installed wheel matches all **377 source modules**;
all **61 package versions** remain unchanged. Its **20 example checks** and cold
background worker pass (one acquisition, 788 selected pixels). Python 3.14.3 and
OpenCV 5.0.0 contrib 5.0.0.93 remain in use.

ML/DNN is now **30/62 (48.4%)**, overall **256/470 (54.5%)**, core
**173/175 (98.9%)**. Targeted cycle **18/20**; no broad suite repeated. Next:
qualify a pinned text detector (S2-32), then batched OCR recognition (S2-33).
Real SuperPoint extraction, native EXR (S1-125) and usable LK-pyramid consumption
(S1-155) remain open. The newly published, independently owned
[SimpleSegmentation completed-run review](<../examples/Simple Plugins/pixel_segmentation/dev/completed_runtime/README.md>)
is indexed in the example catalog; its plugin qualification is owner-reported.


**Prompted segmentation (S2-29)** adds separate source prompt, EfficientSAM ONNX
inference and mask decoding blocks. The pinned Apache 2.0 April 2025 Ti export
consumes full uint8 RGB images, foreground/background points and box corners in
six completely rebound slots. Three array-backed native logit planes remain
inspectable through a group selector. Pixel/format signatures, prompt/model
revisions and ticket/frame/pyramid/recipe checks prevent mixed source requests.
Independent decoder settings expose quality/index selection, prompt consistency,
nearest-mask/linear-logit mapping, output selections, exact regions, optional
logits/graphics and distinct normal quality/prompt/area failures. Failed current
geometry remains available; malformed or mixed data emits no current result.

Eight [runnable projects](<../examples/opencv tools/prompted_segmentation/README.md>)
use an unchanged credited CC0 photograph and original shapes with independently
constructed truth. Rectangle Dice is 0.977 for box/nearest and 1.0 for point/linear
on the qualified fixture. **95 unique focused checks pass across targeted runs**,
including independent native preprocessing/prompts/logits/masks, Debug/Lean,
negative-point failure, region/quality gates, source/request/budget guards, warm
rebinding and stable old buffers, model contracts, XML, portable Save As,
offscreen controls and a cold GUI worker using the existing single-image Run All
fallback. The fused encoder reruns per request; split embedding reuse, other SAM
exports, accelerators and general image/industrial accuracy remain unqualified.
The installed application passes all **16 Debug/Lean project outcomes** and the
cold worker check. All **376 Python module files** match source/wheel and all
**61 installed-package versions** remain unchanged.
ML/DNN reaches **29/62 (46.8%)**, overall **255/470 (54.3%)**; core remains
**173/175 (98.9%)**. Targeted cycle **17/20**, no broad suite repeated.
Next: S2-30 tiled segmentation.

**Detection tracking with appearance (S2-28)** extends the Kalman/global association
tools with optional named-space vectors, cosine gates/costs, bounded matched-only
template updates, class IDs and current detector IDs. Appearance defaults off.
Required/if-both policies, feature/model changes, prediction/expiry and detector
versus local-flow evidence remain explicit. `ml.box_appearance` supplies bounded
uint8 HSV/grayscale ROI histograms with inset/mask/region/alpha support and original
pixels/records. External learned vectors share the contract; no re-identification
model is qualified. `evaluate_tracking` supplies bounded global class-compatible
IoU matching, identity switches, fragments, MOTA and per-frame offline reports.

Six [annotated projects](<../examples/opencv tools/detection_tracking/README.md>)
use actual blob/YOLOX detections. The hidden swap retains identities with appearance
and records two switches with motion alone. A dim-part miss retains three false
negatives and one fragment; shorter expiry adds one identity switch on re-entry.
Pinned YOLOX on translated CC0 photographs retains the cup through a hidden frame.
**117 focused checks pass**: Debug/Lean, independent histogram/normalization/metric
references, missing features, class/frame/ticket gates, bounds, exception recovery,
worker isolation, tracker regressions, XML, offscreen controls, portable assets,
two existing source-example regenerators and a cold Run All worker. All twelve
installed Debug/Lean sequence runs and the cold worker also pass. All **374 Python
module files** match source/wheel; all **61 package versions** remain unchanged.
Ten existing saved projects retain default-off appearance; original images remain
unchanged. Controlled CPU scope, without a real-video benchmark, physical identity
claim or HOTA/IDF1. ML/DNN reaches **28/62 (45.2%)**, overall **254/470 (54.0%)**;
core remains **173/175 (98.9%)**. Targeted cycle **16/20**, no broad suite repeated.
Next: S2-29 prompted segmentation.

**Cross-tile detection fusion (S2-27)** adds `ml.fuse_tile_detections` for grouped
box collections from crop/resize detector branches. Known root/ticket/recipe
checks precede exact pixel-center-to-edge mapping. Crop, anisotropic scale, flip
and right-angle maps are supported; arbitrary rotations/shear/perspective reject.
Explicit local/unclipped box sources, reference selection/border policies,
optional internal-edge exclusion and class-aware/agnostic native hard NMS expose
confidence, IoU, eta and top-k. Separate raw/candidate/result budgets reject
instead of silently truncating. Retained local observations remain in provenance,
while fresh geometry and output payloads use the reference image grid. Count and
failed-tile judgments retain available geometry; malformed groups and native
exceptions emit no current output event and recover on a valid activation.

Eight [runnable projects](<../examples/opencv tools/detection_tile_fusion/README.md>)
use a pinned Apache 2.0 YOLOX-S model on overlapping crops of a CC0 photograph,
a half-size branch and a black negative. Explicit preparation seals a local model
bundle; no runtime downloads occur. Independent native preprocessing/grid/box
references, hand-marked truth, duplicate false positives, exact seam/flip/rotation
controls, invalid identities/budgets, failure recovery, serial/parallel parity,
Debug/Lean, XML, portable Save As and a cold offscreen CPU worker pass **80 focused
checks**; **97 existing decoder/collection/payload/toolbox checks** also pass.
Four installed Debug/Lean runs and a fresh installed worker pass; all **372 Python
modules** match source/wheel and all **61 package versions** remain unchanged.
See [contracts](tile-detection-fusion.md). This is axis-aligned hard-NMS
qualification, without fragment reconstruction, weighted fusion, general
homographies or dataset accuracy claims. ML/DNN reaches **27/62 (43.5%)** and
overall **253/470 (53.8%)**; core remains **173/175 (98.9%)**. Targeted cycle
**15/20**; no broad suite repeated. Next: S2-28 detection tracking.

**Read-only plugin result review (application API/editor reliability)** adds
`Block.plugin_review_dialog_label` and
`create_plugin_review_dialog(self, parent, context)`. Opted-in blocks receive a
Results-tab action with a separate modeless popup and capture context. It never
invokes the training factory, reads/validates a configuration draft, stages values
on accept, applies settings or runs the block. Plugins choose when to capture the
completed inputs/outputs and how to present their retained model/fit evidence.
Training and review subscriptions receive coalesced publications independently;
either popup can close without disabling the other. Owner lifetime events dispose
the context, and factory/subscriber failures remain contained and retryable. The
assistant schema advertises the review capability without opening a factory.

Verification: **179 unique focused editor/plugin/capture/profile/API checks pass
across targeted runs**. The installed wheel passes **66 capture/dialog checks**
in 5.60 seconds. These cover actual worker publications, no automatic capture or execution,
invalid drafts left untouched, independent training/review contexts, normal
selection/graph/hide/close disposal, and invalid factories/subscriber exceptions.
Release is idempotent after Qt has destroyed the notification timer. The deliberately
destructive native-deletion control runs in a fresh Qt process, with exit zero and
no teardown traceback. An earlier mixed-process attempt encountered native Shiboken
collection failure, so native deletion is isolated from later graph-worker fixtures.
The installed application is refreshed; all **371 Python module files** match
source/wheel and all **61 dependency versions** remain unchanged. This is generic host support, not qualification
of any plugin's own review implementation. Vision counts stay unchanged and the
targeted cycle at that checkpoint reached **14/20**; S2-27 was next.

**Paired plugin-review snapshots (application API reliability)** add
`PluginDialogContext.snapshot_processed_execution(input_ports=None, output_ports=None)`.
`PluginProcessedExecution` contains private selected input/output `ValuePacket`s
from one completed execution, plus the existing identity/counter/judgment fields,
score and message. Arbitrary output payload tokens remain paired with their values;
plugins can bind their immutable completed model/fit cache without another search,
training run or configured-recipe reload. Input/output subsets avoid unnecessary
overlay or tensor copies. The existing input-only API keeps its return type and
behavior through the shared capture path.

One nonblocking block lock and the dialog's owning thread guard the joint copy.
Failed inspections remain available, rejected inputs preserve the previous pair,
and exceptions make it unavailable. Missing/duplicate/undeclared ports and absent
optional values reject atomically. Both preview retentions are required; a private
per-completion output-availability marker prevents Lean summaries from becoming
apparent data after a profile switch, including no-input source blocks. It adds no
per-frame image copies, primary fields, payload fields or project schema changes.

Verification: **178 focused plugin/runtime/coordination/ticket/API checks pass** in
24.82 seconds, including actual offscreen editor publication. The installed wheel
passes **50 plugin capture/dialog checks** in 2.56 seconds and captures matching
input images and detection collections/reports from both raw and decoded YOLO
projects. All **371 Python module files** match wheel/source and all **61 package
versions** are unchanged. The installed app is refreshed. This adds no vision
completion credit; targeted cycle advances to **13/20**. The read-only action
was subsequently added in the increment above.

**Pinned YOLO output contracts (S2-26 Complete, stated YOLOX baseline)** qualify
the existing DNN and object-detection blocks rather than introduce another wrapper.
The pinned OpenCV Zoo YOLOX-S raw grid/objectness export runs under explicit
Classic / OpenCV / CPU. Local preparation also appends standard ONNX grid/size
decoding, objectness-times-class scores and an axis transpose, retaining original
learned initializers and nodes. This separately pinned derivative exposes decoded
rows `[1,8400,84]` and channels `[1,84,8400]` under explicit New CPU. It is modified
YOLOX, not a YOLOv8 model or qualification of every other YOLO family.

Twelve [YOLO projects](<../examples/opencv tools/yolo_detection/README.md>) compare
those layouts on a credited CC0 photograph. A known portrait crop complements
vertical padding with horizontal padding and unequal rounded resize scales.
Independent native preprocessing, explicit grid expansion and native batched NMS
check source boxes, scores, class IDs and original row identities. Separate
hand-marked cup truth exposes seven duplicate false positives when NMS is disabled.
Class-aware versus cross-class suppression, strict score/objectness gates,
region exclusion, valid empty results and malformed-layout containment/recovery
exercise inspection semantics. Class controls also label the wooden table's known
full-image extent, exposing its loss under cross-class suppression. Photo/crop
share one capture group, without an accuracy
or independent-sample claim. Sealed model/settings bundles and declared source
credits/license support portable Save As; loading/running never downloads or
converts weights. Existing app code and installed package versions are unchanged.

Verification: **123 unique focused checks pass across targeted runs**: 53 YOLO
qualification checks and 70 existing decoder/example checks. All twelve installed
projects reproduce Debug/Lean judgments; validation distinguishes duplicate false
positives, a table missed by cross-class NMS, threshold/selection misses and an
explicit layout error. Native decoded math uses a same-engine raw reference;
separate scored-box checks bound Classic/New floating-point differences. Exact
export regeneration retains every original learned initializer/node, and exact
project/crop regeneration, XML, portable model/credit/license assets and an installed
cold New-engine worker (exit zero) are checked. All **371 installed Python module
files** match source and **61 installed-package versions** remain unchanged.
Generated references, strict JSON/local links, source/model hashes, original text
contracts and repository sanity are checked. No broad suite or native equipment run.

ML/DNN advances to **26/62 (41.9%)**, overall **252/470 (53.6%)**; core remains
**173/175 (98.9%)**. Targeted cycle **12/20**. Next: S2-27 cross-tile source-grid
box fusion, then remaining image-model adapters. Permitted real SuperPoint,
other YOLO families/anchors/quantized heads and accelerator/ORT qualification
remain open.

**Pinned SSD detection (S2-25 Complete, stated export)** extends
`ml.decode_detections` with explicitly named box/class/score heads, optional
valid-count trimming and an XYXY/YXYX dropdown. It reuses existing score/class
filters, source-grid mapping, regions/masks, border handling, native NMS,
ticket checks, count judgments and drawable result objects. Storage shapes,
single-image batches, count/range/row limits and scored labels/coordinates reject
with contained failures; no export schema or anchor grid is guessed.

Five [SSD projects](<../examples/opencv tools/ssd_detection/README.md>) use the
unmodified ONNX Model Zoo SSD ResNet-34 opset-12 export, pinned by repository
revision, exact size and SHA-256. An explicit preparation script creates an ignored
sealed model/preprocessing bundle. The model runs with OpenCV 5 New / OpenCV / CPU;
Classic rejects this export. Independent native preprocessing/tensor/source-box
references and a separately hand-marked CC0 coffee cup qualify the integration
at IoU 0.6. Region exclusion, confidence gating, unmet count and a black-image
negative distinguish inspection failure, missing truth and valid empty results.
The model already suppresses proposals; additional NMS is disabled. Result
overlays, current ticket/grid context, validation sets, portable model/credit/license
assets, XML and cold-worker shutdown are checked. Detailed receipts retain the
native int64 label dtype; these small class IDs travel exactly through the existing
float32 tensor contract. This is a bounded integration baseline, not an accuracy
study or qualification of arbitrary SSD/quantized/accelerated models.

Verification: **186 focused checks passed** in 44.31 seconds, covering both SSD
formats, the prior detection/model-contract/engine fixtures and exact regeneration.
All **ten installed Debug/Lean sequences** matched, with 20 graph activations and
ten image-set validations. An installed cold New-engine validation worker exited
zero. Three installed module files match wheel/source bytes, all **61 package
versions** remain unchanged, and the app is refreshed. The unsupported Classic
import can emit a native Windows fault diagnostic; its rejection probe is isolated,
while sealed settings reject width/engine changes before import and recover after
restoration. Public photo/model hashes, ignored weights, source credits/license,
JSON/XML/portable Save As, generated references, local links, repository sanity and
original text contracts are checked. No broad suite, ROS or equipment operation.

ML/DNN advances to **25/62 (40.3%)**, overall **251/470 (53.4%)**; core remains
**173/175 (98.9%)**. Targeted cycle **11/20**. Next: S2-26 YOLO export qualification,
then the remaining image-model adapters; permitted real SuperPoint extraction and
accelerator/ORT qualification remain open.

**Explicit classic ONNX dispatch (S2-01/S2-05 reliability)** corrects the
OpenCV 5.0.0 vector-buffer branch that could route Classic through automatic engine
selection. Classic now imports the already verified bytes through a unique owned
temporary file and the explicit native path overload, deleting the file before
forward or on a native import exception. It never reopens the mutable original
path after hashing or retries a failed classic model with New. Auto/New retain
memory loading; global engine environment variables are not changed.

Execution receipts include portable import transport, engine argument and frozen
byte count. Native handles/import evidence follow the existing cache/reset/close
rules and are absent from saved project configuration. Native engine observation
and per-layer device placement remain unverified. CPU-only imports retain the
previous accelerator-discovery/shutdown fix.

Five [public engine projects](<../examples/opencv tools/dnn_engines/README.md>)
compare the same RGB-mean bytes under Classic/New/Auto and distinguish actual classic
rejection from New acceptance of shared-constant proposal heads. An audit of 21
bounded public model files/100 references found two classic-rejected control models;
their **21 saved projects** now explicitly choose New. The migration changes only
engine values, retaining every other saved field, layout and all original model/image
bytes. Generation scripts match. The optional pinned real YOLOX coffee project keeps
Classic and reproduces its native import/forward through the corrected path.

Verification: **748 focused DNN/validation tests passed** in 44.16 seconds.
The **61 existing local-feature checks** also passed in 13.80 seconds, covering
the remaining bounded public model family affected by this shared loader.
All **10 installed Debug/Lean project sequences** matched, including 20 graph
activations and ten image-set validations with explicit rejection controls.
An installed cold classic-worker check exited zero. Both installed module files
match wheel/source bytes and all **61 package versions** stayed unchanged.
Engine-only migration was verified byte-for-byte for all 21 projects; model/image
hashes, fixture regeneration, JSON/XML/Save As, original text contracts and generated
parameter/binding/coverage references are checked. The installed app is refreshed.

See [loading contracts](onnx-engine-loading.md). This adds no completed capability:
ML/DNN stays **24/62 (38.7%)**, overall **250/470 (53.2%)**, core **173/175 (98.9%)**.
Targeted cycle **10/20**. Next qualify pinned real-model SSD/YOLO paths (S2-25/S2-26),
retaining permitted real SuperPoint extraction and accelerator/ORT qualification
as open. No full-suite repeat, ROS or physical equipment operation.

**Classifier/detector evaluation (S2-23 Complete, bounded local baseline)** now
includes source-image object labels, current ticket/grid-checked box capture and
`ml.evaluate_detections`. Class-aware score-greedy one-to-one IoU matching reports
true/false positives, misses, per-class precision/recall/F1, all-point or 101-recall
AP, mAP and score/IoU sweeps. Fully labeled negative images differ from unlabeled
images; missing/error/cancelled images retain their truth and fail. Retained last
outputs cannot count as new detections, and unobserved dimensions remain unknown.

The optional validation tab has a source-box label table and reports for classes,
images, score sweeps and IoU cutoffs. `ProjectSession.run_validation()` and the
assistant CLI use the same workflow without altering production history. The graph
block accepts lists, batches or full validation reports, emitting a diagnostic PR
plot with independent coordinates and optional graphics-off execution. JSON/XML
and portable Save As retain annotations/configuration and model assets.

Installed cold-worker qualification exposed a native shutdown abort after a CPU
run enumerated OpenCL devices on a transient worker. CPU/default-backend inference
and CPU fallback now avoid unrequested accelerator discovery. Receipts identify
CPU-only availability rather than a complete device inventory; requested accelerators
retain explicit discovery and native placement stays unverified. A fresh-process
worker check verifies clean shutdown independently of successful image assertions.

The examples explicitly use the new CPU engine. An additional upstream audit found
that the OpenCV 5.0.0 vector-buffer classic branch forwards through the default engine
([source](https://github.com/opencv/opencv/blob/5.0.0/modules/dnn/src/onnx/onnx_importer.cpp#L3942)).
This discovery is addressed by the explicit-dispatch increment above. CPU inference
remains the qualified scope; selected settings do not certify native placement.

Eight [public detector projects](<../examples/opencv tools/detector_evaluation/README.md>)
use an original pinned ONNX proposal fixture with image-driven scores and independently
scaled truth boxes. Correct, duplicate, upstream-miss, localization, wrong-class,
negative-FP and decoder-error controls reproduce exact independent counts/AP; the
eighth project exposes actual duplicate records/curves. This is software qualification,
not a trained detector accuracy claim. It completes the declared baseline together
with the six classifier/group-split projects. Crowd/ignore, oriented/segmentation IoU,
benchmark importers, full COCO protocol and folds/bootstrap confidence remain separate.

Verification: **733 focused validation/DNN tests passed** in 61.94 seconds after
the shared CPU-discovery fix. All **16 installed Debug/Lean CLI runs** matched
expected outcomes; **four installed offscreen/cold-worker checks** passed with
process exit zero. Seven installed module files match the built wheel/source;
all **61 package versions** stayed unchanged. Original text contracts, generated
references, strict JSON, local links and public attribution are checked. The first
installed window assertions had passed before OpenCV aborted at process shutdown;
that failure is now covered by an independent cold-process regression.

See [detector contracts](detector-evaluation.md). ML/DNN is **24/62 (38.7%)**,
overall **250/470 (53.2%)**, core **173/175 (98.9%)**. Targeted cycle **9/20**;
The follow-up dispatch audit is addressed above; pinned real-model SSD/YOLO
paths and permitted real SuperPoint extraction remain open. No broad repeat, native ROS or physical equipment run.

**Classifier evaluation foundation (S2-23, `8d11d1a`)** adds grouped metadata splits and
confusion/per-class metrics through `ml.split_image_groups` and
`ml.evaluate_classification`. The existing validation image-set runner now optionally
records class truth, capture groups, pinned image hashes and exactly one current
ticket-matching recognized-label/score event per image. Wrong classes, rejection,
missing output and execution errors remain distinct and retain labeled-image
denominators. Optional score sweeps cannot recover already rejected candidates and
do not imply calibrated probabilities. Declared training/evaluation groups cannot
overlap; group metadata alone cannot prove model training provenance.

The validation window has an optional classifier tab, advanced score/group settings,
a confusion table and per-class support/precision/recall/F1. API callers use
`ProjectSession.run_validation()` or `opencv-dataflow-api run-validation`, preserving
the open/session production history. Cancelled runs retain missing expected IDs and
fail as incomplete. JSON/XML and portable Save As retain case metadata/configuration.
Six [public native projects](<../examples/opencv tools/classifier_evaluation/README.md>)
exercise disjoint original HOG/KNN images, actual swapped-label training, rejection,
preprocessing errors, split plans and a diagnostic matrix. Training feature rows are
checked against the declared images; all assets are pinned and regeneration is exact.

Verification: **228 targeted tests passed** in 13.27 seconds, **12 installed Debug/Lean
CLI runs** matched the expected correct/rejected/wrong/error outcomes, and an installed
offscreen background validation/report check passed. Six installed module files match
the built wheel and source exactly; all **61 package versions** stayed unchanged.
Generated parameter/binding/coverage references and original text contracts are checked.

At this classifier-only increment, S2-23 remained Partial: ML/DNN **23/62 (37.1%)**,
overall **249/470 (53.0%)**, core **173/175 (98.9%)**, targeted cycle **8/20**.
The detector counterpart is now qualified above. See [classifier contracts](classifier-evaluation.md).
This software/offline evidence does not claim production classifier accuracy.

**Random forest image classification (S2-22)** adds native train/predict
and portable JSON save/load blocks using the shared image-descriptor contracts.
Split depth/minimum samples, active features, hard tree limit, bounded optional
OOB stopping, class priors, row weights and normalization are exposed. Optional
native permutation importance has a numerical output and diagnostic plot; its
extra work is bounded before training. Runtime training does not set the caller's
RNG seed or opt into parallel branches. Stateless inference uses owned native
models and ordinary parallel scheduling.

Models retain explicit mappings, preprocessing, training settings/summary and
native trees. The loader checks the supported ordered-feature schema, tree/node
counts, binary preorder topology and split indices before native reading. Some
native Python getters are unavailable and native serialization omits termination
settings; the wrapper retains settings separately and reads the saved OOB statistic
only as a requested internal metric, not held-out accuracy. Without requested OOB
work that statistic is null. SHA revisions and sealed Save As assets are retained.

Prediction checks native class-vote headers/totals and candidates, exposes inclusive
vote-fraction/margin gates and default tie rejection, withholds unknown scalar
labels and distinguishes known disallowed classes. Current image context/pixels,
drawable filmstrip annotations, Lean omission, admission and exceptions use the
existing contracts. Votes are not calibrated probabilities or general novelty
detection.

Ten original public HOG projects train/reload ordinary, normalized, importance,
weighted and bounded-OOB variants. Frozen fixture votes are [60,4]/[2,62] on the
held-out orientations and [12,52] on the diagonal control; the declared 0.9 cutoff
separates them. Actual native fixture preparation is reproducible in an isolated
seeded child and never alters GUI runtime seeds. No external data/models were
downloaded. See [contracts](rtrees-classification.md) and
[ten projects](<../examples/opencv tools/rtrees_classification/README.md>).

**94 focused checks passed**: 63 forest checks, 23 catalog/offscreen inspector
checks and eight native K-nearest regressions. Native class/vote/importance and
prior comparisons, controlled vote boundaries, malformed-tree rejection before
native reading, context/admission, budgets, seed isolation, exception recovery,
JSON/XML/Save As and exact fixture regeneration are covered. All **22 installed
outcomes** matched: 20 Debug/Lean project outcomes and two held-out K-nearest API
regressions (16 passes, four intentional inspection failures, two deliberate
preprocessing errors). Three package/installed modules match source and all 61
package versions are unchanged. Thirteen strict JSON files, nine image/two model
hashes, 719 local links, ten original text contracts, generated references/counts,
Ruff and repository hygiene passed. Root README reviewed unchanged. Additional
generic method-name inventory hits earn no extra capability credit.

ML/DNN is **23/62 (37.1%)**, overall **249/470 (53.0%)**; core remains
**173/175 (98.9%)**. Targeted cycle **7/20**, no broad repeat. Next:
classifier/detector evaluation (S2-23), starting with image-level splits/confusion
reports. Actual permitted SuperPoint extraction, categorical/missing-value feature
adapters, regression, incremental training, calibrated confidence and production
accuracy remain separate qualification.

**K-nearest image classification (S2-21)** adds native train/predict and
portable JSON save/load blocks. Exact brute-force search retains class strings,
float32 rows, default K, optional per-row L2 and descriptor preprocessing contracts.
Shared public descriptor/normalization/revision helpers preserve existing SVM
formats and validation limits. Native KD-tree output did not meet the classifier
layout contract in the installed probe, so that backend remains outside this
qualified baseline; its controls are not exposed as a misleading alternative.

Prediction exposes K, four Euclidean distance statistics, inclusive distance and
vote-fraction cutoffs, default vote-tie rejection and accepted-class judgments.
Raw candidates/neighbors and squared/native distances remain available. Unknown
labels are null and scalar Label emits nothing; a recognized but disallowed class
still emits its label with an inspection failure. Votes are agreement, not
probabilities. Optional image review preserves current pixels/context, draws a
label for filmstrip composition and skips drawings in Lean. Context conflicts,
input admission and bounded work prevent invalid native prediction.

Nine original public projects train/reload two HOG orientations on six images,
inspect separate stripe positions, reject an unseen diagonal pattern and equal
votes, distinguish a known disallowed class and reject wrong preprocessing.
Both ordinary and L2 models are included without external downloads. Model files
contain training feature rows and follow the source data's sharing policy.
See [contracts](knn-classification.md) and
[nine examples](<../examples/opencv tools/knn_classification/README.md>).

**129 focused checks passed**, including 39 SVM regressions, native KNN response/
neighbor/distance/vote comparisons, all distance policies, inclusive cutoff/tie
behavior, context-before-native guards, unknown-label emissions, resource limits,
exception recovery, saved graphs, exact regeneration, JSON/XML and portable
Save As. Offscreen catalog/inspector checks cover new controls. All **20 installed
outcomes** matched: 18 Debug/Lean project outcomes plus two held-out SVM API
regressions (12 passes, six intentional inspection failures, two deliberate
preprocessing errors). Known fixture distances are below 0.28; the unseen diagonal
is above 2.8 against the declared 0.5 cutoff. Four package/installed modules match
source and all 61 package versions are unchanged. Twelve strict JSON files, nine
image/two model hashes, 712 local links, eleven original text contracts, generated
references/counts, Ruff and repository hygiene passed. Root README reviewed
unchanged. The inventory's ambiguous Subdiv2D findNearest name hit adds no extra
capability credit.

At S2-21, ML/DNN reached **22/62 (35.5%)**, overall **248/470 (52.8%)**;
core remained **173/175 (98.9%)**, cycle **6/20**. Random forests (S2-22) follow above. Actual permitted SuperPoint extraction, KD-tree adaptation,
incremental/weighted training, regression, calibrated confidence and production
classification/OCR accuracy remain separate qualification.

**Reusable image clusters (S2-19)** adds six native tools for palette or
descriptor training, fixed-center prediction and shared JSON save/load. Labels
are sorted once at training and remain attached to the stored center order.
Descriptor L2 normalization and preprocessing contracts persist. Color palettes
use fixed full-scale depth conversion and normalized BGR/gray or scaled native
Lab, preserving original source pixels, alpha, encoding and current context.
Masks/regions intersect; missing connected selections block work. Training's
evenly spaced sample cap is explicit and does not promise rare-color coverage.

Inclusive distance and stored-ID filters produce unknown masks/flags and a
fraction judgment with reasons. Accepted-count histograms retain their model and
filter contract, with all selected samples as denominator. Distances are not
probabilities and scaled Lab is not Delta E. Quantization is a separate numeric
image; drawable unknown outlines feed filmstrip review. Lean omits optional
drawings/maps. Strict bounded models contain only numerical centers/settings;
sealed assets move with Save As and native exceptions remain contained.

Nine original public projects demonstrate palette training/reload, rearranged
colors, a known 320-pixel defect, RGB16, Lab, explicit region exclusion and native
HOG vocabulary training/query on disjoint stripe positions. The same-length
wrong-HOG contract deliberately errors without predictions. No images or model
weights were downloaded. See [contracts](reusable-clusters.md) and
[examples](<../examples/opencv tools/reusable_clusters/README.md>).

**129 focused checks passed**, including existing K-means regressions, catalog
and offscreen inspector controls. Four targeted checks passed again after internal
helper names were clarified. Independent native fit/Lab/HOG references, stable
reload IDs, large-coordinate distances, alpha/depth/context, unknown fractions,
budgets, JSON/XML/Save As, strict files, admission and exception recovery are
covered. An initial test exposed a histogram payload omission; histograms now
retain the current source coordinate context as well as their feature contract.
All **18 installed outcomes** matched (14 passes, two intentional inspection
failures and two deliberate preprocessing errors). Three package/installed
modules match source and all 61 package versions are unchanged. Thirteen strict
JSON files, 12 image/three model hashes, 701 local links, ten original text
contracts, generated references/counts, Ruff and repository hygiene passed. Root
README reviewed unchanged; no binding-inventory or extra capability credit.

At S2-19, ML/DNN reached **21/62 (33.9%)**, overall **247/470 (52.6%)**;
core remained **173/175 (98.9%)**, cycle **5/20**. K-nearest classification
(S2-21) follows above. Actual permitted SuperPoint extraction,
incremental/multi-reference cluster training, calibrated confidence and
production accuracy remain separate qualification.

**ALIKED subpixel features and matching (S2-17)** adds
`ml.aliked_features` and `ml.lightglue_aliked` under Custom ML. Real local-weight
Kornia n16/n16rot/n32 presets produce 128-value descriptors for matching LightGlue
weights. Model/mode/NMS/native threshold controls are explicit, and an independent
inclusive Minimum score prevents native mean-fallback behavior from silently
weakening a requested hard confidence cutoff.

Shared learned-feature lifecycle, normalized image conversion, source-center
mapping, post-detection cap/ROI/alpha filters, source pixels/depth/encoding/context,
hashes/caches/recovery and result graphics are reused through small backend hooks.
ALIKED replicate-pads internally to multiples of 32 and unpads its maps; the
padded-grid budget accounts for that native allocation. Every learned checkpoint
parameter must be present. Only the deterministic non-learned DKD radius grid,
absent from the older official files, may be initialized by the native constructor.
The optional ML extra now requires Kornia >=0.9; installed dependency versions
remain unchanged.

Thirteen projects cover the three presets, independent known translations,
resizing, RGB16, source/local regions, threshold fallback, strict score/empty/count
failures and genuine SIFT comparison. The same attributed VisA PCB photograph pair
checks four approximate mounting-hole centers. Its initial CPU fit has 212
matches/194 inliers and a 1.781-pixel maximum checkpoint error within the unchanged
4-pixel image-space limit. Eight copied public images and four local model hashes
are pinned; this does not qualify calibrated physical metrology.

**124 focused checks passed**: 70 ALIKED/catalog/offscreen-control checks and
54 DISK regressions. Four strengthened context/admission assertions also passed
their targeted recheck. Public native rows/descriptors/scores, all presets,
source geometry, alpha/depth/encoding, direct capture, hashes/cache/model
completeness, exception recovery, JSON/XML/Save As and exact regeneration are
covered. All **28 installed outcomes** matched (22 passes/six deliberate failures),
including older DISK/SIFT regressions; CLI checks used two CPU threads. Three
packaged/installed runtime modules and the new optional dependency metadata match
source. Fourteen strict JSON files, eight image/four model hashes, 681 local links,
13 original text contracts, TOML 1.0 parsing, generated metadata, Ruff and repository
hygiene passed. The app was refreshed without changing installed dependency
versions; root README reviewed unchanged. The binding inventory's new ambiguous
method-name hit is not evidence of a FaceRecognizer block or extra completion.

At S2-17, ML/DNN reached **20/62 (32.3%)**, overall **246/470 (52.3%)**;
core stayed **173/175 (98.9%)**, cycle **4/20**. Reusable clusters (S2-19)
follow above; actual permitted SuperPoint extraction remains open. The CPU baseline does not qualify t16 matching, arbitrary exports,
cross-version parity, accelerators, repeated-instance discovery or physical
localization. See [contracts](aliked-features.md) and
[thirteen examples](<../examples/Optional packages/LightGlue/aliked_matching/README.md>).

**Real DISK extraction and matching (S2-16)** adds `ml.disk_features`
and `ml.lightglue_disk` under Custom ML. Local depth/epipolar checkpoints run
actual 128-descriptor Kornia DISK inference; matching LightGlue weights fit a
planar transform/pose. Native top-N, odd NMS, raw threshold and padding controls,
explicit downscale interpolation and half-pixel source mapping are exposed.
Score values remain raw, without being mislabeled probabilities.

Mask/region/alpha filter centers after native top-N; descriptor context remains
whole-image. Source and padded-network pixel budgets precede allocation/inference.
Primary pixels/depth/encoding/ticket/recipe/spatial/start context survive.
Portable reference capture does not fine-tune weights. Model path/hash/device
changes invalidate owned caches; native exceptions recover and reset/close release
references. Failed-input admission retains the last processed image and does no
new work; absent wired selections prevent unmasked fallback. Missing/failed
matching withholds poses, and optional drawable overlays feed the filmstrip.
Lean skips painting.

Ten projects use independent known translations, resizing, both detector variants,
RGB16, ROI/pose inspection, SIFT comparison and deliberate empty/count failures.
Separate attributed CC BY 4.0 VisA PCB photographs check four approximate visual
mounting-hole centers; the initial CPU fit has 298 matches/270 inliers and a
3.624-pixel maximum checkpoint error within a declared 4-pixel image-space limit.
This is not calibrated metrology. Eight source images and three pretrained model
digests are pinned; optional preparation is explicit and model files stay local.

**177 regression checks passed, followed by two focused admission checks**.
Native Kornia rows/descriptors/raw scores match the public API; source-coordinate,
mask/alpha, dtype/encoding, train/capture, context, cache/hash/exception recovery,
JSON/XML/Save As, exact regeneration and offscreen metadata checks pass. Initial
fixture assertions were corrected for grayscale review-channel expansion and
direct-training versus execution metadata; no shared-runtime change was needed.
All **22 installed outcomes** matched (18 passes/four deliberate empty/count
failures), including older SIFT and external-feature regressions. CLI checks used
two CPU threads. Three packaged/installed runtime modules match source. Eleven
strict JSON files, eight image/three model hashes, 669 local links, 11 original
text contracts, generated metadata, Ruff and repository hygiene pass. The app was
refreshed without dependency changes; root README reviewed unchanged.

At S2-16, ML/DNN reached **19/62 (30.6%)**, overall **245/470 (52.1%)**;
core stayed **173/175 (98.9%)**, cycle **3/20**. ALIKED (S2-17) follows above.
Real permitted SuperPoint extraction remains open.
The declared CPU baseline does not qualify arbitrary exports, cross-version
repeatability, accelerators, repeated-part discovery or physical localization.
See [contracts](disk-features.md) and
[ten examples](<../examples/Optional packages/LightGlue/disk_matching/README.md>).

**External SuperPoint feature contracts (S2-15, Partial)** adds
`ml.pack_superpoint_features` and `ml.lightglue_superpoint` under Custom ML.
Explicit XY, 256-value descriptor and probability heads map through declared
resize/letterbox geometry into source pixel centers. Score/source/ROI filtering
retains corresponding raw-row identities. Optional L2 normalization, descriptor
family, empty heads, source-image and learned-attention row limits are explicit.

The optional matcher uses locally supplied matched LightGlue weights, an optional
SHA-256, weights-only loading and native robust planar geometry. Query body/wire
context agrees with the current image; references retain their own acquisition
identity. Missing/failed fits emit no pose. Source pixels/depth/encoding/tickets
survive; exceptions are contained and subsequent valid work recovers. Drawable
feature/match markers feed filmstrip overlays; Lean now skips optional painting
for the existing SIFT matcher too. Its IDs, defaults and extraction remain intact.

SuperPoint's detector, inference file and weights have separate restrictive terms
documented by the upstream project. No detector is downloaded or bundled here.
The explicit preparation option fetches only Apache-2.0 LightGlue matcher weights,
checks the pinned release hash and preserves existing artifacts/receipts. A real
permitted SuperPoint extractor/export/repeatability fixture remains open, so this
row earns **no completion credit**.

Seven original MIT ONNX controls use prescribed coordinates/descriptors, with a
small image-mean-dependent descriptor perturbation. They qualify tensor flow and
matcher geometry, not SuperPoint detection. The same textured +8/+6 image pair is
used by genuine SIFT extraction in the comparison project. Mask/score, empty/count
failures, JSON/XML/Save As and exact regeneration are covered.

**125 focused checks passed**, including 61 new interface checks, existing SIFT
native tests, catalog persistence and offscreen controls. All **16 installed
outcomes** matched (12 passes/four intentional empty/count failures), including
the older SIFT demo and landmark regression. Installed CLI checks used two CPU
threads. Three packaged/installed runtime modules match source. Eight strict JSON
files, three original asset hashes, 656 local links, 12 original text contracts,
generated metadata, Ruff and repository hygiene passed. The app was refreshed
without dependency changes; root README reviewed unchanged. The newly published
FoundationPose setup guide is linked from the example index; its collaborator's
native evidence was not rerun as part of this qualification.

At S2-15, ML/DNN remained **18/62 (29.0%)** (nine Partial), overall
**244/470 (51.9%)**; core **173/175 (98.9%)**, cycle **2/20**. Qualified DISK
extraction/matching (S2-16) follows above; actual SuperPoint extraction remains open. See [contracts](local-features.md) and
[seven controls](<../examples/Optional packages/LightGlue/local_features/README.md>).

**Ordered landmarks and local poses (S2-12)** adds `ml.decode_landmarks`
and `ml.landmark_pose` under OpenCV DNN. Explicit single-object heatmaps and
X/Y/confidence rows retain their configured identity, names and raw channel IDs.
Declared axes, head alignment, normalized/pixel coordinates and exact inference
resize/letterbox inverse produce source pixel centers. Optional selections can
restrict peak search or filter the global result. Equal peaks reject by default;
bounded quadratic/log-quadratic fits check curvature/residual/offset and report
fallback status. Confidence remains the original sampled score.

Rejected records stay in their ordered slots. Points defaults to no event on
incomplete correspondence; an explicit accepted-only policy supplies indices.
Count/require-all gates give normal failure reasons. Accepted landmark pairs or
fixed angles define ordinary poses, including local offsets and shared-root
mapping for pose-relative inspection. Missing points withhold the pose. Original
image depth/encoding, tickets, processing start, recipe and pyramid context
survive. Known context conflicts and malformed/budgeted heads reject; native
exceptions emit no result and subsequent valid activations recover. Drawable
markers/labels/links feed the filmstrip; Lean skips diagnostic generation.

Twelve original MIT uint16 image-dependent ONNX projects cover four output
conventions, analytic Gaussian centers, independent finite-image centroids,
integer/refined/letterboxed/subset/ROI results, local poses, deliberate partial
and empty failures, and a sealed model/settings bundle. Moving an input spot
changes its inferred source coordinate. JSON/XML/Save As and exact independent
regeneration preserve the source collection and pinned assets.

**171 focused checks passed**, including 81 landmark checks and offscreen editor
controls. All **26 installed outcomes** matched (22 passes/four deliberate
partial/empty failures, including model-contract and instance-mask regressions).
Four packaged/installed runtime modules match source. Fourteen strict JSON files,
seven asset hashes, 686 local links, 12 original text contracts, generated
parameters/inventory/coverage, Ruff and repository hygiene passed. The installed
app was refreshed without dependency changes; root README reviewed unchanged.
The published experimental FoundationPose worker guide is linked from the example
index with its supplied-mask and rejected-result limitations; that collaborator's
native evidence is not part of this landmark qualification.

After S2-12, ML/DNN scope reached **18/62 (29.0%)**, overall **244/470 (51.9%)**;
core remained **173/175 (98.9%)**, targeted cycle **1/20**. The partial S2-15
increment follows above; the broad checkpoint remains current. S2-12 qualifies
explicit decoding and geometry, not arbitrary exports, multi-instance discovery,
learned task accuracy, accelerators or physical localization. See
[contracts](landmarks.md) and
[twelve projects](<../examples/opencv tools/landmarks/README.md>).

**Independent instance masks (S2-11)** adds `ml.decode_instances`,
`ml.pack_detection_heads` and `ml.select_instance_mask` under OpenCV DNN.
Explicit ROI/class-indexed masks and packed coefficient/prototype heads reuse
ordinary detector score/class selection and box NMS while preserving original row
IDs. ROI masks keep their original unclipped box support; full-network prototype
fields map through exact rounded preprocessing. Activation order, sampling,
thresholds, box crop, pixel/center ROI selection and area/count limits are explicit.
Separate boxes/scores/classes pack into detector rows while retaining other heads.

Each retained item carries an exact source-grid raster region. Overlap remains
in every individual mask, independently of the union/summary labels/overlap count.
Sort/filter preserves masks and supports custom mask area/confidence/centroid
metrics; a selector emits one exact mask/region for further inspection. Missing
connected selections prevent unmasked fallback. Source pixels/encoding/depth,
tickets, recipe, pyramid and processing start survive. Known conflicts reject;
native errors publish no current result and valid subsequent input recovers.
Tile, prototype-operation and total-run budgets reject without partial masks.
Optional outlined masks/holes/labels feed filmstrip overlays; Off/Lean skips them.

Correctly shaped zero-row outputs now survive inference serialization, detector
and instance adapters, separate-head packing and batch unpacking. General input
creation/classification/embedding retain strict nonempty rules. Explicit zero-row
data and stubbed native-array handoffs qualify this transport/ownership contract;
they do not claim an unsupported native model can execute zero-shape operators.

**484 focused regression checks passed**, followed by **102 focused checks** for
final instance, zero-row, required-selection and catalog/reference contracts.
Independent scalar masks/packed-pixel truth cover ROI clipping, class/layout,
prototype mixing/crop, activation order, overlap, selection, filters, malformed
heads/budgets, source context, JSON/XML/Save As and exact regeneration. Twelve
original MIT image-dependent ONNX projects use fixed proposals/templates and
RGB score/gain arithmetic, with no learned recognition claim. Explicit tiling
avoids an observed scalar-broadcast importer failure in the fixture.

All **26 installed outcomes** matched (22 passes/four intentional count failures,
including existing model-contract/semantic regressions); nine packaged/installed
modules match source. Strict JSON, three asset hashes, local links, 18 original
text contracts, generated parameters/inventory/coverage, Ruff and repository
hygiene passed. App refreshed and root README reviewed unchanged. See
[contracts](instance-segmentation.md) and
[twelve projects](<../examples/opencv tools/instance_segmentation/README.md>).

At the S2-11 checkpoint, ML/DNN scope was **17/62 (27.4%)**, overall
**243/470 (51.7%)**; core remained **173/175 (98.9%)**. It closed targeted
cycle **20/20**, with the broader checkpoint recorded above. S2-12 followed
as the first increment of the new cycle. Arbitrary export conventions, trained task
accuracy, accelerators and physical occlusion/pose remain separate qualification.

**Source-grid semantic segmentation (S2-10)** adds `ml.decode_segmentation`
under OpenCV DNN. Explicit multiclass logits/probabilities, binary foreground
scores and decoded class IDs use six declared layouts and a single-image batch.
Nearest winner labels or native linear raw-score sampling map full-network heads
through exact rounded resize/letterbox transforms to source-size labels/masks.
Ignored/unknown/below-confidence pixels become -1, class zero remains a valid
semantic ID, and ignored winners never promote a runner-up. ID-only heads have
no invented confidence. Class statistics and count/ROI-fraction limits retain
complete current outputs on normal `segmentation.area` failures.

Source encoding/depth, ticket/frame, recipe, pyramid and processing start survive;
known conflicts reject. Mask/region selections gate outputs after full-image
inference. Tensor, image and mapped-score limits bound decoding work, including
flat-value validation before conversion and a qualified head above two million
values. Optional semantic color maps and drawable outlines/holes feed filmstrip
overlays; contour/vertex limits flag graphics truncation without changing masks.
Off/Lean avoids optional graphics. Base execution owns timing/history/diagnostics;
native errors emit no result and a valid next invocation recovers.

**214 focused checks passed**, covering independent nearest/linear pixel
references, layouts and score meanings, extreme logits, binary thresholds,
ignored classes/ROI/confidence, count/fraction failures, unknown IDs without
confidence, malformed heads, resource guards, context conflicts, original RGB
uint16/pyramid/recipe/timing data, JSON/XML/Save As, exact regeneration, mask-to-blob
handoff and existing inference/detection/catalog/reference regressions. Twelve
original MIT color-arithmetic ONNX projects use source-grid PNG truth calculated
without executing inference or the decoder. Their numerical masks qualify this
adapter, not learned recognition accuracy. A scalar float-map reference also
caught and corrected the older 1/32-phase assumption for this CPU implementation.

All **24 installed Debug/Lean example outcomes** matched (20 passes, four
intentional area-failure judgments), including class counts/fractions, source
tickets and absent ID confidence. Two installed model-contract/rotated-pose
regressions passed; six packaged/installed modules match source. Strict JSON,
15 model/image/reference hashes, local links, 14 original text contracts,
generated parameters/binding inventory/coverage, Ruff and repository hygiene
passed. Application refreshed, root README reviewed unchanged; no broad suite or
physical-equipment/accelerator qualification repeated. See
[contracts](semantic-segmentation.md) and
[twelve projects](<../examples/opencv tools/semantic_segmentation/README.md>).

At the S2-10 checkpoint ML/DNN reached **16/62 (25.8%)**, overall
**242/470 (51.5%)**; core remained **173/175 (98.9%)**, targeted cycle **19/20**.
The next increment above qualifies instance segmentation (S2-11).
Arbitrary/cropped/multilabel/promptable exports and industrial accuracy remain
separate qualified capabilities.

**Rotated detection and affine poses (S2-09)** adds
`ml.decode_rotated_detections` under OpenCV DNN. Explicit center/size/angle
score/objectness/class-ID heads, row/channel layouts, radians/degrees,
clockwise/counterclockwise angles and 180/360-degree semantics remain declared.
Class-aware/agnostic suppression operates on unclipped network rectangles;
source footprints preserve the exact affine image instead of fitting new boxes.
Non-uniform resize can produce parallelograms, with full model-frame poses retained
through collection sort/filter, Pose from feature and local inspection regions.
Source encoding/depth, tickets, recipe/pyramid context and processing start survive.
Masks/regions select original centers; polygon clipping preserves predicted poses.

Default polygon IoU corrects the installed native full-containment shortcut;
optional `NMSBoxesRotated` retains OpenCV behavior. Nested controls retain the
small inner proposal only in corrected mode; crossing thin proposals survive
oriented suppression. Conservative bounds skip disjoint pairs, and explicit
candidate/result/pixel/raw-row/pair budgets reject excess work. Native exceptions
emit no current outputs and valid subsequent input recovers. Drawable outlines,
axis markers and labels feed explicit filmstrip overlays; Off/Lean skips drawings.

**152 focused checks passed**, including independent source corners/IoU, all
head/layout/unit conventions, corrected/native overlap, class filters, border
policies, count failures, precision guards, known provenance conflicts, source
pixels, supplied-pose offsets and pyramid rescaling, JSON/XML, exact regeneration
and existing pose/axis-detection/catalog/reference regressions. Twelve original
MIT projects have native image-dependent score heads and analytic corner truth;
positions/angles remain fixed controls rather than learned recognition.
All **24 installed Debug/Lean example outcomes** matched (20 passes, four
intentional count-failure judgments), with source-corner/ticket and affine ROI
checks. Two installed model-contract/pretrained-photo regression spot checks
also passed. Five packaged/installed runtime modules match source. Thirteen
strict JSON files, four model/image hashes, 853 local links, fourteen original
text contracts, generated references/counts, Ruff and repository hygiene passed.
Application refreshed and root README reviewed unchanged. No broad suite or
physical-equipment/accelerator qualification repeated.
See [contracts](rotated-detection.md) and
[twelve projects](<../examples/opencv tools/rotated_detection/README.md>).

At the S2-09 checkpoint ML/DNN reached **15/62 (24.2%)**, overall
**241/470 (51.3%)**; core remained **173/175 (98.9%)**, targeted cycle **18/20**.
The next increment above qualifies semantic segmentation (S2-10). Arbitrary rotated exports, industrial accuracy,
physical pose calibration and throughput remain application-specific work.

**Revisioned model/preprocessing/execution receipts (S2-05)** extend all three
inference interfaces with project-contained model/settings bundles, optional
upstream preparation declarations, strict byte/configuration checks and hidden
Receipt outputs. Summary/Detailed/Off controls avoid unnecessary tensor hashing;
bound model bytes are still verified once per activation before cache reuse.
Same-size/restored-timestamp changes reject. Recipes use their effective settings
against the active contract. The additive `export-model` CLI and Python export
function publish a fresh two-file bundle without processing; explicit new
revisions can reuse verified model bytes. Save As copies both assets without
overwriting conflicts; JSON/XML omit native state.

Receipts record actual tensor shapes/preparation, loaded bytes, environment/build,
native cache reuse, requested/selected execution, target availability IDs and
application-selected fallback. Detailed mode adds dtype/order-qualified input and
output hashes. Batch rows retain call/row/group references with source tickets.
Native per-layer placement remains explicitly unverified; CPU fallback is opt-in
for unavailable targets and never silently retries arbitrary native failures.
Ten original MIT projects demonstrate six valid controls and four contained
errors, including byte/settings/upstream-preparation drift and strict target policy.
**185 targeted checks passed**, including independent tensor hashes/arithmetic,
same-size/restored-mtime tampering with receipts Off, settings/new-revision export,
strict JSON/path limits, explicit availability/fallback, row/ticket ownership,
cache/native errors, Save As conflicts, XML and existing single/multi/batch/detector
and CLI workflows. Old example regeneration checks compare reopened definitions
with new optional defaults while preserving every original source/asset byte.
All **20 installed Debug/Lean example outcomes** matched (12 pass, eight contained
invalid activations), plus two installed batch/pretrained-photo regression passes.
Installed CLI bundle export also passed without processing. Six packaged/installed
runtime modules match source; 17 strict JSON files, 15 model/manifest/image hashes,
851 local links, 20 original text contracts, generated references/counts, Ruff and
repository hygiene passed. Application refreshed, root README reviewed unchanged;
no broad suite or physical-equipment/accelerator qualification repeated.
See [contracts](model-contracts.md) and
[ten projects](<../examples/opencv tools/model_contracts/README.md>).

At that S2-05 checkpoint ML/DNN reached **14/62 (22.6%)**, overall
**240/470 (51.1%)**; core remained **173/175 (98.9%)**, targeted cycle **17/20**.
The next increment above qualifies rotated detection (S2-09). Native placement, arbitrary exports,
signed provenance and general recognition accuracy remain separate qualification.

**Ordered batched/dynamic-shape image inference (S2-04)** adds `ml.dnn_batch`
and `ml.unpack_inference` under OpenCV DNN. Existing ticketed image groups feed
bounded NCHW calls with declared exact names/axes, independently prepared image
sizes/colors/normalization, masks/regions and explicit variable/padded/rejected
tails. Source mode qualifies changing common H/W between activations; configured
mode resizes mixed source sizes. Native leading output axes must match submitted
counts, and padding outputs never become acquisitions. Each real row retains
its source image, ticket/grid/pyramid/companion/recipe/start time and preparation
maps. Member outcomes stay independent; conflicting recipes still reject.
Selection or serial unbatching exposes ordinary image/tensor ports to existing
decoders. Actual signatures key native handle reuse, every call rebinds input,
late failures publish no partial results, and subsequent valid input recovers.

**121 targeted checks passed** for native CPU auto/classic/new image arithmetic,
variable N/H/W, fixed native reshaping, output subset/order, tail policies,
preallocation/cumulative budgets, RGB/uint16/letterbox/selection semantics,
per-image status/timing/coordinate ownership, failed-input gates, warm failures,
recipe conflicts, serial downstream execution, JSON/XML/Save As and exact
regeneration. Existing named multi-input/single-image inference, shared metadata
and native-reference checks passed. Ten original MIT projects include six valid
controls and four contained invalid activations. Native 40×24 float32 pooling
uses an explicit 2e-5 absolute tolerance; 8×8 controls use 2e-6. The shared helper
can split native arrays before portable row conversion, removing an unnecessary
full-batch list round trip without claiming a measured performance improvement.
All **20 installed Debug/Lean batch outcomes** matched (12 pass, eight deliberate
invalid-input failures), with numerical rows, source ticket/grid ownership and
serial execution counts verified. Two installed regression spot checks also
passed: paired multi-input inference and the pinned pretrained YOLOX coffee
example. Five packaged/installed runtime modules match source bytes. Eleven
strict JSON files, ten model/image hashes, 833 local links, fourteen original
text contracts, generated references/counts, Ruff and repository hygiene passed.
The application was refreshed and root README reviewed unchanged.
See [contracts](batch-inference.md) and
[ten projects](<../examples/opencv tools/batch_inference/README.md>).

At that S2-04 checkpoint ML/DNN reached **13/62 (21.0%)**, overall
**239/470 (50.9%)**; core remained **173/175 (98.9%)**. Targeted cycle was
**16/20**, without a broad suite. The following increment above qualifies S2-05.
This is the
declared single-input float32 CPU batch baseline, without arbitrary exports,
paired multi-input batches, model semantic-order guarantees or accelerator
qualification. Native allocated work and padding effects remain model-dependent.

**Complete named multi-input inference (S2-03)** adds `ml.image_tensor`,
`ml.make_tensor` and `ml.dnn_multi` under OpenCV DNN. Independent image branches
share existing preprocessing with explicit NCHW/NHWC, color/units, mean/std,
selection and rounded resize/letterbox maps. Numeric/boolean data or configured
constants become bounded float32 tensors. Up to four slots bind exact model names,
selected tensor records and declared axes; missing, extra, wrong-type or mismatched
inputs produce no partial result. Native input-shape/name signatures participate
in the cache key, every activation rebinds every input, and failed native binding/
forward paths discard the handle. Model work is retained only per block instance.

Current/Reference dropdowns and full-ticket/value/unchecked policies distinguish
live acquisitions from cached auxiliaries. Different source grids remain valid;
primary input owns the output ticket/grid and optional preprocessing. Per-input
names, roles, shape/type, ticket/recipe/grid and preparation remain in `input_info`.
Shared runtime recipe consistency stays enforced, including references. Matching
values are an association convention, not physical synchronization or ledger merge.
The common inference helper also works around this wheel's complete-output-set
requirement: one native forward computes terminal outputs before requested subset/
order selection. Retained-output limits do not bound unselected native allocations.

**93 focused checks** passed for native RGB/gray subtraction, numeric gains,
NHWC and four-input sums, independent arithmetic, exact name/shape binding,
complete rebind/cache reuse, native errors/missing bindings and recovery, source
identity/reference rules, timezone-normalized tickets, recipe conflicts, pixel/
element guards, masks, float32 conversion, provenance, JSON/XML/Save As and
regeneration. Existing single-input inference and detector examples (including
the pinned pretrained photo path), output selection and catalog/reference checks
passed. Nine original MIT projects retain seven successful controls and two
contained invalid activations. All **18 installed Debug/Lean outcomes** matched:
14 passes and four deliberate invalid-input failures. Five packaged/installed
runtime modules match source bytes. Original asset hashes, strict JSON, generated
references/counts, local links, Ruff and text contracts passed; root README reviewed
unchanged and application refreshed. No broad suite, physical synchronization or
accelerator qualification repeated. See [contracts](multi-input-inference.md) and
[nine projects](<../examples/opencv tools/multi_input_inference/README.md>).
At that S2-03 checkpoint ML/DNN reached **12/62 (19.4%)**, overall
**238/470 (50.6%)**; core remained **173/175 (98.9%)**, targeted cycle **15/20**.
The following increment above qualifies batched/dynamic-shape image inference
(S2-04); revisioned model/preprocessing/execution receipts (S2-05) remain next.
This baseline covers declared float32 bindings, not automatic ONNX signature
discovery, every model input type/operator, arbitrary batch workflows or accelerators.

**Image object detection and NMS (S2-08)** adds `ml.decode_detections` under
OpenCV DNN. Explicit XYWH score/objectness, XYXY/score/class and SSD row layouts
support row/channel-first ordering, normalized coordinates, class labels/offsets,
probability/logit choices and optional exact YOLOX stride decoding. Resize and
rounded letterbox inverses map floating pixel-edge rectangles back to the original
image. Known ticket/grid/recipe mismatches reject; missing provenance remains
explicit in the report. Center selections, class filters, native per-class or
class-agnostic hard NMS, adaptive eta/top-K and border policies remain separate.

Outputs are ordinary sortable/filterable box collections, counts, source image
pass-through and structured reports. Drawable labels/outlines share source
coordinates and can be composited into the filmstrip. Count criteria return
normal failed inspections; bad tensors/geometry and exceeded image/row/candidate/
result budgets emit no partial collection. Stride counts are checked before grid
allocation, and boxes with negative coordinates cannot suppress another class.
DNN model paths now declare their ordinary project reference so Save As rebases
them with image references. Model/inference receipt work remains S2-05.

**84 focused checks** passed: native ONNX image-dependent control heads,
independent stretch/letterbox edge references, normalized/explicit row layouts,
YOLOX grid/size math, probability/objectness/logit scoring, stable ties, border
clipping, selection cell conventions, source identity, resource bounds, native
exception recovery, graphics, collection sorting, JSON/XML and Save As. Existing
DNN/classifier/embedding and catalog/reference checks passed. Nine original MIT
control projects contain fixed proposals with RGB-mean-dependent scores and do
not claim learned recognition. The optional real-photo project uses hash-pinned
Apache-2 OpenCV Zoo YOLOX-S and the existing CC0 Rachel Michetti coffee photo;
its CPU cup box matches independent grid expansion/native batched NMS. Temporary
regeneration preserves model/image hashes and original programs.

All **20 installed Debug/Lean outcomes** matched (16 passes, four deliberate
inspection failures), including both pretrained photo runs. Five changed packaged/
installed runtime modules match source bytes. Strict JSON, model/photo/asset hashes,
generated references/counts, links, Ruff and original text contracts passed.
The 35,858,002-byte pretrained model stays ignored and is downloaded only by the
explicit preparation script. App refreshed; root README unchanged. No broad suite,
accelerator or physical equipment qualification repeated. See [contracts](object-detection.md)
and [ten projects](<../examples/opencv tools/dnn_detection/README.md>).
ML/DNN is **11/62 (17.7%)**, overall **237/470 (50.4%)**; core remains
**173/175 (98.9%)**. At that checkpoint the targeted cycle was **14/20** and multi-input inference
(S2-03) was next; the following increment closes it. Batch/dynamic shapes and
model/preprocessing receipts (S2-04/S2-05) follow.
The remaining core EXR and precomputed LK-consumer limits stay open. This baseline
qualifies the declared adapters and CPU fixtures, not every detector export,
general semantic/industrial accuracy, rotated/segmentation heads or accelerators.

**Curved QR qualification (S1-121)** completes the existing standard/curved
reader path with seven original pinhole/cylinder label projects, independent
forward-projected surface corners and stored original module matrices. Five
fixtures decode; severe curvature and a 27-degree case remain deliberate
failures. The flat decoder reads only the mild case. Three finder-associated
corners are within three pixels of analytic references, while the native fourth
corner differs from the true curved surface corner by over 40 pixels in the
strong-wrap cases. Result geometry is explicitly a native quadrilateral, with
image-plane axes rather than a calibrated surface pose. A quarter-turn fixture
retains a sampled module error despite recovering the correct text.

The existing reader gains hidden-by-default structured `info`, backend/mode and
corner-model fields, per-observation module roots and `qr_observation` source
spatial/pyramid/corner provenance. Source ticket and recipe survive, but no
inverse surface map or error-corrected module-image claim is made. Valid misses
emit no stale modules. Native exceptions are contained and empty selections skip
decoding. Old saved projects retain their selected/exposed controls and connectors.

**94 focused checks** passed for native reads/declared misses, analytic geometry,
original module values, source and module grids, mask/region intersection,
RGB(A)/gray, ticket/recipe/pyramid ownership, graphics/filmstrip behavior,
exception recovery and JSON/XML. Existing flat/ArUco readers, linear/optional
barcode adapters and six backend-comparison projects passed their selected
regressions. Original hashes and full temporary regeneration preserve the source
collection. All **14 installed Debug/Lean CLI outcomes** matched (ten passes,
four deliberate inspection failures), with the changed packaged/installed module
matching source bytes. Strict JSON, generated references/counts, local links,
Ruff, original text contracts and repository hygiene passed. App refreshed; root
README unchanged, no broad suite or physical camera/print test repeated.
See [contracts](curved-qr.md) and [seven projects](<../examples/opencv tools/curved_qr/README.md>).
Core is **173/175 (98.9%)**, overall **236/470 (50.2%)**; cycle **13/20**.
The remaining core items need a capable EXR codec (S1-125) and a reusable LK
pyramid consumer (S1-155). At that checkpoint, ML/DNN image detection/decoding (S2-08) was next; the
following increment closes that baseline. Multi-input/batch/model-receipt
contracts (S2-03–S2-05) follow. Continue to 3D and selected
contrib in the declared order; this is scoped roadmap coverage, not every API.

**Capture-setting negotiation and readback (S1-115)** extends `input.camera`
and adds `input.capture_file` under OpenCV Video I/O. Shared typed settings cover
size/rate/FourCC/buffers, explicit native exposure/gain and auto controls, manual
focus/white balance and whitelisted additional controls. Reports retain setter
success, after-set/after-frame readback, actual decoded geometry/type, independent
host conversion, backend identity and ambiguous zero/minus-one values. Strict
setter/readback policies withhold images and emit failed tickets with reasons;
report-only preserves usable actual frames with warning details. Handles reuse
unchanged settings, reapply on reopen, and release after failure/reset. Geometry
is always observed; optional per-frame readback and graphics follow explicit
policies. Diagnostic charts have independent grids and Lean skips their generation.

**69 focused checks** passed: controlled backend accepts/ignores/clamps/rejects,
unavailable/nonfinite/exception replies, tolerances, manual-control ordering,
geometry disagreement, cached/current observations, resource guards, recovery,
legacy/new JSON/XML persistence, Save As, toolbox/reference metadata, unchanged
Video file and selected paced-source behavior. Native FFmpeg verifies exact FFV1
pixels, actual resolution/rate/codec, rejected camera settings, host conversion,
range/loop/EOF and five original MIT projects. Example regeneration retains source
assets and compares exact pixel hashes and normalized saved programs. Ten installed
Debug/Lean Run All outcomes cover all 30 ticketed frames (18 pass, 12 deliberate
fail), with six packaged source modules matching the checkout. No physical camera
was opened; readback is software/backend evidence, not device/driver acceptance.
Native camera calls do not acquire a hard timeout in this increment.
See [contracts](capture-negotiation.md) and [five examples](<../examples/opencv tools/capture_negotiation/README.md>).
At that checkpoint, core was **172/175 (98.3%)**, overall **235/470 (50.0%)**;
cycle **12/20**. Curved QR (S1-121) is closed by the following increment. Native EXR (S1-125) and reusable LK pyramid
consumption (S1-155) remain dependent on capable native paths. Then proceed to
ML/DNN priorities. The root README remains concise and unchanged; no broad suite
was repeated for this increment.

**Controlled motion-kernel estimation (S1-84)** adds
`inspect.estimate_motion_blur` under Custom > Image processing > Restoration.
One degraded image provides disjoint complete selected tiles, split into fit
and validation groups. A bounded centered line-PSF grid is compared using native
DFT power, periodic Hann window effects, radial log-power whitening and a
positive nuisance floor. Fit observations alone select length, angle and floor;
validation scores that model without refitting or retrying. Contrast, fit/validation
score, distinct-hypothesis margin and search-boundary gates withhold PSF/length/
angle on rejection. Model floors are not measured SNR. Image remains unchanged;
kernel/source-coordinate metadata, current ticket/start time and pyramid units
are explicit. Masks/regions and straight alpha admit only fully supported tiles.
Spectrum diagnostics own their grid and drawable annotations use image pixels.
Accepted kernels wire directly to Wiener deblur; its connected PSF requirement
prevents rejected estimates from falling back to a configured default.
Eleven original MIT projects use an independent 257-point trapezoidal
pixel-space line integration and separate clean truth. Horizontal/diagonal/
vertical motion, mild noise, uint16 and selection pass; flat, sharp, heavily
noisy, ambiguous coarse-grid and mixed fit/validation textures reject. Accepted
controls meet one-pixel/five-degree parameter limits and restored MSE below
80% of degraded MSE. Circular boundaries are controlled, not inferred.
All **71 targeted checks** passed, including exact centered weights/moments,
color/depth/alpha and tiny/HDR units, changing validation observations without
changing the chosen fit, whole-tile selections, ticket/start/grid/pyramid
provenance, invalid source/frequency controls, resource guards, native failure/
recovery, graphics off, XML/offscreen controls, exact regeneration and catalog
persistence. Focused rechecks covered malformed images and a later rejected
acquisition not reusing an earlier accepted PSF, followed by normal recovery.
All **22 installed Debug/Lean outcomes** matched (12 passes, 10 expected
inspection failures). Three packaged modules match working bytes. Source hashes,
strict JSON, generated references/counts, local links, original text contracts
and repository hygiene passed; root README reviewed unchanged. App environment
refreshed; no broad suite repeated.
This completes the declared controlled uniform-motion scope. It is our own
algorithm built from OpenCV operations; examples and toolbox classification
reflect that. Anisotropic texture can mimic blur and disjoint patches can share
a wrong model. General arbitrary, defocus, spatially varying and rotational
kernels are not estimated, and neither scores nor synthetic MSE certify real
defect recovery or physical camera motion. See [contracts](blur-estimation.md)
and [eleven projects](<../examples/custom tools/motion_blur_estimation/README.md>).
At that checkpoint, core was **171/175 (97.7%)**, overall **234/470 (49.8%)**;
cycle **11/20**. The following capture negotiation increment closes S1-115;
curved-QR qualification (S1-121) is next. Native EXR (S1-125) and reusable LK pyramid
consumption (S1-155) remain dependent on capable native paths.

**Review-only stabilization border fills (S1-148)** adds
`sequence.fill_stabilization_borders` under OpenCV video analysis. It pulls
measured samples from bounded neighboring corrected frames onto the current
grid, using shared-root spatial mappings or an explicit registered-pixel-grid
assertion. Known different segments skip or reject. Required per-member coverage
and known ticket/grid checks prevent padded or mismatched masks from donating.
Nearest temporal priority and convex means retain depth/encoding; straight alpha
and full interpolation support are checked. Measured-overlap consistency rejects
donors with excessive changes; a local mismatch halo, optional mask/region and
distance limits restrict fill centers. Border-only and all-hole policies are
explicit. Current Image/Coverage remain measured and unexpanded; Display alone
contains review samples, with fill/missing/support maps, original donor indices,
current ticket/pyramid identity and donor provenance. Its own review output is
rejected as a new measured input. Availability judgments distinguish strict
completion from explicitly allowed partial fills.
Seven original MIT projects use independently constructed world pixels and
integer-jitter captures. Sealed known corrections, shifted corrected grids,
changed donors, uint16 means, inconsistent neighbors, distance limits and native
motion fitting are exercised. Corrected crops can have corners no donor still
contains: six remain missing in the shifted-grid control, and the native fixture
allows at most eight while requiring 98% fill. No corners are fabricated.
All **64 targeted checks** passed: analytic integer/subpixel and tiny/HDR/alpha
references, unchanged measured pixels/masks, masks/regions, donor gating,
metadata and resource validation, contained native exception/recovery,
graphics-off, XML/offscreen controls, exact regeneration and shared catalog
persistence are covered. All **14 installed Debug/Lean outcomes** matched
(10 passes, 4 intentional availability failures). Four packaged modules match
working bytes. Eleven original PNG hashes and six sealed trajectories, strict
JSON, generated references/counts, local links, original text contracts and
repository hygiene passed; root README reviewed unchanged. App environment
refreshed; no broad suite repeated.
The wheel has a videostab namespace, but the six audited native inpainter/flow
fill bindings are absent. This is a tested application equivalent, without
native inpainter parity or proof of current content in unseen pixels. See
[contracts](stabilization-fill.md) and
[seven projects](<../examples/opencv tools/stabilization_fill/README.md>).
At that checkpoint, core was **170/175 (97.1%)**, overall **233/470 (49.6%)**;
cycle **10/20**. Controlled motion-kernel estimation followed in S1-84 above.

**Explicit panorama refinement and reserved validation (S1-147)** extends
`cv.stitch_rotating_panorama` with native homography camera estimation,
none/ray/reprojection bundle adjustment, original-source initial intrinsics,
supported per-parameter refinement flags, termination controls and optional wave
correction. Automatic mode retains the existing high-level path. Explicit mode
partitions bounded SIFT observations by seeded rounded pixel center before native
matching; duplicate orientations/scales at one center stay together. Native
matching, estimation and adjustment receive only fitting observations. Reserved
observations alone establish validation overlap/model agreement afterward;
sparse validation never falls back to fit data or searches seeds automatically.
Reports distinguish the two modes and retain partition counts, fit pair evidence,
initial/fitted work intrinsics, refinement masks and reserved source-pixel errors.
Source-dependent priors reject before detection; fit descriptor work is bounded
before matching. Initial rotations are projected to proper rotations. Fixed K
survives rounded work grids and restores original source units. Ray controls
enforce its native centered/square, always-refined-focal limitations.
Nine original MIT projects reuse the known-camera assets without duplication:
native cost choices, fixed uint16/plane rendering, initial-only fitting, a refined
390-pixel focal estimate, wrong fixed intrinsics, disconnected views, horizontal
wave correction and insufficient reserved evidence. Six pass and three fail
intentionally. Updated earlier projects include current defaults and retain exact
original images/truth.
All **64 targeted checks** passed: native-call instrumentation proves reserved
centers are absent from matching/estimation/adjustment; known focal/yaw/world
landmarks, exact fixed K under work reduction, depth, validation rejection,
configuration/source preflight, descriptor budgets, normal native failure,
contained exception/recovery, XML/offscreen controls, original panorama contracts
and example regeneration are covered. All **18 installed Debug/Lean outcomes**
matched (12 passes, 6 intentional failures). Three packaged source modules match
working bytes. Generated references/counts, source hashes, strict JSON, local
links, original text contracts and repository hygiene passed; root README
reviewed unchanged. App environment refreshed; no broad suite repeated.
This completes the declared rotating-view camera workflow. Reserved keypoints
share source images and descriptor neighborhoods; they are not independent
captures. Free intrinsics can be underconstrained with yaw-only captures even
when residuals are small. The tools do not establish general physical camera
calibration or robot extrinsics. See [contracts](rotating-panorama.md) and
[nine projects](<../examples/opencv tools/panorama_refinement/README.md>).
At that checkpoint, core was **169/175 (96.6%)**, overall **232/470 (49.4%)**;
cycle **9/20**. Review-only stabilization border fills followed in S1-148 above.

**Unordered rotating-camera panoramas (S1-104)** adds
`cv.stitch_rotating_panorama` and `cv.panorama_points` under OpenCV stitching.
Native camera estimates are anchored independently of input order and checked
against separate SIFT/homography overlap evidence. Contradictory rotation models
fail; disconnected components have explicit reject, failed-partial and
allowed-partial policies. Spherical/cylindrical/plane rendering retains original
gray/RGB/BGR depth, supported samples and current batch identity. Masks/regions
restrict registration and output support. Camera intrinsics/rotations, source
tickets/grids, work scales, projection/origin and geometry identity are public
JSON data. The point mapper carries compatible cropped source measurements onto
the independent nonlinear panorama grid with optional source/target masks.
Drawable boundaries/markers aggregate on the image; connectivity charts have
their own grid and are omitted when graphics are disabled. Bounds precede mask
preparation and warp-map allocation; the work estimate excludes native workspaces.
Eight original MIT projects use known 480×360 cameras, a 420-pixel focal length,
±36-degree yaw and independent world landmarks. The first two inputs have no
direct overlap; the third bridges them. Cases cover reordering, rejected and
partial components, a distorted view, uint16 plane rendering and masks.
All **99 targeted checks** passed, including analytic ray pixels/projections,
native focal/rotation/landmark references, masks, source ownership, ticket/crop
and grid identity, resource guards, native failure/recovery, XML/offscreen
controls and existing scan/pair/catalog behavior. All **16 installed Debug/Lean
outcomes** matched: ten passes and six intentional inspection failures. Six
packaged modules match working bytes. Exact project/asset regeneration, strict
JSON, source hashes, generated references, local links and original text
contracts were checked; root README reviewed unchanged. The app environment is
refreshed. No broad suite repeated.
S1-147 is **Partial**: native high-level fitting and wave correction now ship,
while manual solver/refinement controls, intrinsic priors and truly reserved
validation observations remain. Current separate matching can reuse fit
observations. These are relative rotating-pinhole estimates, not physical lens
calibration, metric translation or robot extrinsics. See
[contracts](rotating-panorama.md) and
[eight projects](<../examples/opencv tools/rotating_panorama/README.md>).
At that checkpoint, core was **168/175 (96.0%)**, overall **231/470 (49.1%)**;
cycle **8/20**. Explicit refinement and reserved validation followed in S1-147 above.

**Actual video clock diagnostics (S1-123)** adds `sequence.video_timing` under
OpenCV Video I/O. The stream monitor preserves current image/ticket/coordinates
while checking raw/effective time consistency, missing/repeated/backward clocks,
index order, stride-normalized cadence, nominal-rate agreement and an optional
independent reference. Valid VFR is accepted by default; constant/nominal policies,
bounded row history, session counters, explicit loop Reset, latching/recovery and
graphics-off operation are configurable. Raw decoder positions now accompany
existing file, paced, encoded-group and network effective clocks without changing
their timing/ticket policies; the encoded-video helper retains its two-value API.
Six original Matroska/MJPEG controls encode independently specified block times,
including unequal/duplicate/backward/zero clocks, omitted DefaultDuration and a
wrong declared FPS. A separate parser checks the actual binary time/codec fields.
Eight annotated graphs cover those controls, a wrong reference and paced VFR
loop/reset, with current-part measurements and selected timing/blob overlays.
All **207 targeted checks** passed; the final **43 focused monitor rechecks**
also passed after enforcing matching Info tickets and raw/effective decoder
consistency. Native controls, independent parser/exact regeneration, pacing,
start/stride/close-resume, bounded time sampling, encoded groups, history eviction,
failure recovery/reset, extreme metadata, copies, chart ownership, XML/editor and
existing video/network/catalog behavior are covered. All **16 installed Debug/Lean
outcomes** matched **128 activations**, including **62 intentional latched failed
judgments** with their reports, images and reasons retained.
Seven packaged modules match exact source bytes. Six complete MKV hashes,
independent binary parsing/exact regeneration, nine strict JSON files, 609 local
links, generated controls/counts and fifteen original text contracts passed;
root README reviewed and unchanged. See
[contracts](video-timing.md) and
[eight projects](<../examples/opencv tools/video_timing/README.md>).
These checks qualify authored MJPEG containers on this native FFmpeg build;
monotonic decoder reports are not authenticated PTS/exposure times, frame-drop
proof or physical synchronization. The independently published SimpleFringeScan
retained reviews are linked in the example index; their owner's native evidence
was not rerun or added to host vision coverage here.
At that checkpoint Core was **164/175 (93.7%)**, overall **227/470 (48.3%)**;
cycle **4/20**.
No broad suite repeated. The next increment below closes whole selections through
nonlinear lens correction (S1-69). Native EXR (S1-125) and cached LK-pyramid consumption (S1-155)
remain open.

**Moving-region rejection in HDR brackets (S1-150)** adds `cv.merge_hdr_motion`.
It computes response-aware weighted linear radiance from aligned timed uint8
brackets, rejecting inconsistent channels and insufficient contributors. Optional
Debevec/Robertson response curves, per-member masks, reference regions, clipping,
consistency/coverage thresholds, weighting, display fallback and bounded work use
normal block controls. Default clipped-code bounds can detect a contradictory
saturated moving part without using its clipped value as measured radiance.
An explicit Ignore policy demonstrates the lost evidence. Image is zero outside
Valid mask; separate reference-filled Display and Fallback mask stay review-only.
Native Align exposures now declares original/target geometry and valid support,
so zero padding does not become photometric evidence. Labels, member/aggregate
tickets, reference grids and source provenance are retained.
Six original MIT timed projects independently specify exact static radiance,
three moving-part positions including a saturated long exposure, clipped missing
support, strict failed coverage and native integer-shift recovery. The masked
statistics use measured pixels; filmstrip overlays show current diagnostic fills.
All **76 targeted checks** passed, including independent scalar weighted/channel
and nonlinear-response references, exact masks/counts/means, crop/padded native
MTB support, explicit grid assertions, source masks/regions, stale metadata,
native exception/recovery, work/parameter limits, XML/offscreen controls and
existing HDR/exposure/catalog behavior. A final **9 focused metadata/catalog
rechecks** passed after documenting the alignment-support output in the API.
All **12 installed Debug/Lean outcomes** matched: ten passes and two intentional
strict-coverage failures, with current filmstrip diagnostics retained. Five
packaged source modules match exact working bytes. Exact regeneration, eighteen
PNG hashes, seven strict JSON files, generated references/counts, 551 local links,
twelve original text contracts and repository hygiene passed; root README
reviewed unchanged. App environment refreshed. No broad suite repeated. The independently
published SimpleDeflectometry file-only reviews are indexed without rerunning the
owner's standalone estimator or adding host coverage for that separate work.
This is a photometric consistency proxy, not recovered hidden/clipped information,
physical synchronization or absolute radiometry. See [contracts](hdr-motion.md)
and [six projects](<../examples/opencv tools/hdr_motion/README.md>).
At that checkpoint, core was **167/175 (95.4%)**, overall **230/470 (48.9%)**;
cycle **7/20**. Unordered rotating views followed in S1-104 above.

**Visible support before pick selection (S1-61)** adds `inspect.visible_support`.
It samples candidate appearances on the selected template grid, retains detector
scores and reports matching/observed/in-frame counts before filtering candidates.
Missing or masked scene pixels remain in the expected denominator. Pattern
transforms, fixed bounds/subpixel locations and centered/custom-origin poses map
through known crop/resize frames; a separately loaded training grid needs either
matching known frames or an explicit pixel-alignment assertion. Current ticket
checks, raw-depth RGB/BGR comparison, alpha exclusion, bounded work, conservative
border support and optional drawable outlines/text use the common block contracts.
Four original MIT examples run native template detection, support qualification,
clearance/downstream pick selection and filmstrip overlays. Clear and touching
parts each retain 616 expected samples; the specified 210-sample cover leaves
406/616 and excludes the downstream part. Touching neighbors remain fully visible
but fail clearance. A required-three gate fails normally, keeps diagnostics and
suppresses picking through the configured failed-input policies.
All **92 targeted checks** passed, including independent sample/pick truth,
analytic projective sampling, 90-degree rotations/custom origins, compatible crop
frames, template/source selections, raw 16-bit/float64 channels, metadata/tickets,
malformed/native errors, recovery, work limits, graphics-off, XML and offscreen
controls plus existing pattern, template, pick and catalog behavior. A final
**34 focused rechecks** passed after avoiding unnecessary alpha/channel copies.
All **8 installed Debug/Lean outcomes** matched: six passes and two intentional
failed count gates, with current filmstrip diagnostics and suppressed picks.
Four packaged source modules match working bytes. Exact regeneration, five PNG
hashes, five strict JSON files, generated references/counts, 545 local links,
eleven original text contracts and repository hygiene passed; root README
reviewed unchanged. App environment refreshed.
No broad suite repeated. This is an appearance-support proxy: it does not recover
true hidden area or certify a robot grasp. Linear float64 comparison explicitly
uses a 1/32-phase grid for both appearance and support; output image pixels remain
unchanged. See [contracts](visible-support.md) and
[four projects](<../examples/opencv tools/visible_support/README.md>).
At that checkpoint Core was **166/175 (94.9%)**, overall **229/470 (48.7%)**;
cycle **6/20**. HDR moving-region rejection is qualified above. Native EXR
(S1-125) and cached LK-pyramid consumption (S1-155) remain open.

**Whole selections through nonlinear correction (S1-69)** adds
`cv.remap_selection` and its packed-map equivalent. Image pixels, masks and regions
share one remap; exact scanline runs preserve selection holes. Independent validity
excludes filled borders, with complete-footprint or thresholded coverage policies.
Tickets, color/depth encoding and corrected spatial grids are retained, and bounded
raster regions work with existing composition, transforms and measurements.
Five original RGB16 graphs cover nonlinear lens correction, fractional coverage,
packed maps, a wider field with replicated borders and rejected mixed map pairs.
Analytic Brown5 coordinates and independent four-tap references qualify exact mask
hashes, areas, centroids and channel means in Debug and Lean. The examples expose
OpenCV 5 float-map versus packed 1/32-phase precision rather than assuming equality.
Cubic/Lanczos support is deliberately conservative; counts remain target pixels,
not calibrated physical area. No physical depth reconstruction is claimed.
All **156 targeted checks** passed, including native sampling, nested raster
budgets, parameter/exception guards, color/coordinate/ticket ownership, existing
region consumers, XML and offscreen inspector controls. All **10 installed
Debug/Lean outcomes** matched, including two intentional contained map-pair errors.
Seven packaged source modules match working bytes; exact fixture regeneration,
seven strict JSON files, generated references/counts, 545 local links and thirteen
original text contracts passed. The root README was reviewed and remains unchanged.
The SimpleFringeScan index now links its owner's retained setup and execution
projects without rerunning native plugin acceptance or adding host coverage for
that separate work.
See [contracts](selection-remap.md) and
[five projects](<../examples/opencv tools/selection_remap/README.md>).
At that checkpoint Core was **165/175 (94.3%)**, overall **228/470 (48.5%)**;
cycle **5/20**. No broad suite repeated. Visible-support scoring is qualified above. Native EXR (S1-125) and cached LK-pyramid consumption (S1-155) remain open.

**Video sampling by media time (S1-110)** adds `input.video_at_time` under OpenCV
Video I/O. A configured or connected millisecond request selects nearest,
at-or-before or at-or-after frames. Native `CAP_PROP_POS_MSEC` positioning is
checked against the actual decoded time, with bounded forward brackets or
explicit start-scan fallback when positioning overshoots/rejects or lacks time.
Preroll, strict/estimated timing, signed error and acceptance limits, native/ordinal
index provenance and read/pixel/working budgets are exposed. Each independent
sample receives a fresh ticket and pixel grid after successful conversion; no
playback cursor or clock is silently advanced. Missing/changed files, invalid
settings, cancellation and native errors close the decoder and emit no stale frame.
Five original MIT projects cover exact/nearest/earlier/later selection and a
deliberate excessive-time-error rejection with blob measurements and filmstrip
overlays. All **115 targeted checks** passed, including exact lossless pixels and
annotated times, independent full-decode parity on a verified interframe MPEG-4
clip, nonsequential requests, missing timing/index properties, explicit estimates,
read/size guards, cleanup, request/external tickets and output-frame ownership,
explicit native-probe estimate labels, XML/editor/Save As and related
file-video/runner/catalog controls. The final compressed-fixture spot check also
passed after asserting that P/B frames are present. All **ten installed Debug/Lean
outcomes** matched **20 activations**, including four intended rejections with no
source image/ticket or downstream filmstrip output. Four packaged modules match
exact source bytes. Original clip hash, exact
regeneration, six strict JSON files, 597 local links, generated controls/counts and
thirteen original text contracts passed; root README reviewed and unchanged.
See [contracts](video-time-seeking.md) and
[five projects](<../examples/opencv tools/video_time/README.md>).
Native qualification is for constant-rate FFV1/MPEG-4 through this FFmpeg build;
position properties are not an independent demuxed-PTS guarantee. Native local
calls remain cooperatively cancellable and memory estimates exclude decoder/RSS.
Core is **163/175 (93.1%)**, overall **226/470 (48.1%)**; cycle **3/20**.
No broad suite repeated. Next qualify actual variable-frame-rate/unreliable-timing
clips (S1-123). Native EXR (S1-125) and cached LK-pyramid consumption (S1-155)
remain open.

**Network video input (S1-12)** adds `input.network_video` under OpenCV Video I/O.
An owned FFmpeg worker and one bounded shared frame slot keep native open/read
calls outside the graph worker, with separately enforced startup/open/read response
deadlines and cancellable reconnect delays. Stop ends its private worker rather
than waiting for a long backend timeout. Only successfully decoded/converted
current frames receive tickets. Per-connection spatial roots and an optional
Stream start signal make sequence resets explicit; neither stale frames nor
invented exposure times are emitted after recovery. The original managed-service
MJPEG projects verify normal reception and deliberate four-frame disconnection,
known blob centers/areas, tracking resets and final filmstrip overlays.
All **116 targeted checks** passed, including native loopback reads, bounded
open/read stalls, unexpected worker exit, shared-slot/process cleanup, retry
exhaustion, cancellable delay, offscreen Runner Stop/Resume, external tickets,
runtime copies, XML/editor validation, exact asset/project regeneration and
existing file-video/lifecycle regressions. Four installed Debug/Lean outcomes
matched **32 activations**, and the owned server port closed after each run.
Six packaged modules match exact source bytes. Eight original JPEG hashes, exact
regeneration, three strict JSON files, 599 local links, generated controls/counts
and thirteen original text contracts passed; root README reviewed and unchanged.
See [contracts](network-video.md) and
[two projects](<../examples/opencv tools/network_video/README.md>).
Qualification covers Windows loopback HTTP MJPEG; exposed RTSP TCP/UDP and HTTPS
controls still need their actual server/build qualification. Response deadlines
are not hard real time, native buffers are not a process RSS bound, and physical
camera FIFO/latency/losslessness is not established.
Core is **162/175 (92.6%)**, overall **225/470 (47.9%)**; cycle **2/20**.
No broad suite repeated. Next qualify media-time video seeking (S1-110), while
actual VFR diagnostics (S1-123), native EXR (S1-125) and cached LK-pyramid
consumption (S1-155) remain open.

**Timestamp-paced file replay (S1-11)** adds `input.paced_video_file` alongside
the existing fast source. A monotonic cancellable media clock preserves original
selected-frame timing, stride gaps, index/pixels and ticket provenance while
exposing Speed, decoder/FPS policy and explicit lateness/gap handling. No implicit
frame dropping occurs. Stop during a clock wait emits no ticket/image event and
keeps the pending frame; Resume reanchors its wall schedule. Cycle start marks
loop boundaries for explicit sequence Reset connections. Sixty focused checks
cover independent fake-clock variable gaps/overhead/speed/fallback/lateness,
native FFmpeg/MJPEG, queue order, offscreen Runner Stop/Resume, runtime copies,
parameter/XML/editor guards and three original lossless replay graphs. Six
installed Debug/Lean runs matched all 38 activations; five packaged modules match
source bytes. The original clip hash, exact regeneration, four strict JSON files,
581 local links, generated controls/counts and original text contracts passed.
See
[contracts](paced-video.md) and
[three projects](<../examples/opencv tools/paced_video/README.md>).
This is cooperative local-file scheduling, without arbitrary native-call
interruption, actual VFR qualification or hard-real-time claims.
Core is **161/175 (92.0%)**, overall **224/470 (47.7%)**; new cycle 1/20.
Next qualify bounded network video replay/reconnection (S1-12). Native EXR
(S1-125) and cached LK-pyramid consumption (S1-155) remain open.

**Common-pitch measured profiles (S1-173)** adds `cv.resample_image_profile`.
Exact own/explicit/reference grids, optional current rectified-workplane scale,
Float64 rate-aware Kaiser sinc/FIR filtering and linear interpolation preserve
source image coordinates, current tickets and channel-specific invalid support.
Null gaps are not bridged; boundary extension is flagged, endpoints never stretch
the requested pitch, and closed paths wrap one exact period. Three original
16-bit projects compare pixel and physical grids plus masked decimation.
Thirty-nine focused checks verify analytic amplitude/peak/alias behavior,
different sampling densities, current/reference provenance, physical scale,
boundaries/gaps, work/shape/value guards, XML and offscreen controls. All six
installed Debug/Lean project outcomes matched. Two original asset hashes,
exact regeneration, five strict JSON files, 583 local links, generated controls
and original text contracts passed.
The installed native signal resampler retained 0.6298 RMS in a 4:1 alias test and
uses a different distance convention, so the supported block is an original
tested equivalent under Custom tools; native binding coverage is not claimed.
See [contracts/native audit](profile-resampling.md) and
[three projects](<../examples/custom tools/profile_resampling/README.md>).
Core is **160/175 (91.4%)**, overall **223/470 (47.4%)**; cycle 20/20,
with the clean broader checkpoint recorded above. Next qualify timestamp-paced file video
replay (S1-11). Native EXR (S1-125) and cached LK-pyramid consumption (S1-155)
remain open.

**Periodic detector refresh (S1-172)** adds `flow.detection_cadence` and
`sequence.track_refreshed`. Any detector can receive selected cadence images;
its current results correct/reseed existing tracks and discover entering objects.
Between refreshes, bounded ROI corners, forward/backward native LK and robust
similarity fits refine only their original identities. Lost evidence predicts
then expires without learning replacement background; independent detector-age
frame/time limits expire even successful local tracks. Explicit detector/local/
prediction flags and current tickets/grids remain on results and poses. Three
annotated projects compare four versus sixteen independently counted detector
executions, entry/loss and deliberately short freshness. Native translation and
rotation/scale references, controlled injected drift correction, no local births,
selection/ticket/depth/work guards, contained native failures, forced cadence,
worker/XML and offscreen controls cover the surrounding contracts. All **104
targeted checks** passed. Six installed Debug/Lean runs matched all **96
activations**; sixteen image hashes, exact regeneration, four strict JSON files,
572 local links, generated controls/counts and original text contracts passed.
See [contracts](refresh-tracking.md) and
[three projects](<../examples/opencv tools/detector_refresh/README.md>).
Core is **159/175 (90.9%)**, overall **222/470 (47.2%)**; cycle 19/20.
Next qualify common-pitch image-profile resampling (S1-173). Native EXR
(S1-125) and cached LK-pyramid consumption (S1-155) remain open.

**Image-track prediction (S1-54/S1-171)** adds `sequence.track_image` with
native Float64 Kalman prediction/correction, Joseph covariance and elapsed-time
center/log-size/angle state. Global gated assignment reuses the conveyor solver;
center-only crossings and reordered detections retain identity. Wrapped 180/360
angles, partial measurements, label/scale/angle gates, ambiguity flags, heuristic
confidence and explicit missed/time/uncertainty/offscreen expiry keep estimates
separate from observations. Pattern model scale and offset outlines, current
image tickets and coordinate frames survive prediction. Missing events hold;
explicit empty detections advance. Native/input errors retire memory before
recovery. Two annotated twenty-frame projects use actual native blob detections
and independent intended motion. Seventy-four targeted checks cover analytic
transition/Joseph covariance, irregular time, wrapping, crossing, reacquisition,
expiry, metadata, memory workers/XML, failure containment, graphics and offscreen
controls. Four installed Debug/Lean runs matched all 80 activations; six packaged
modules match source. Twenty asset hashes, exact regeneration, strict JSON,
566 local links, generated controls/counts and original text contracts passed.
See [contracts](image-tracking.md) and
[two examples](<../examples/opencv tools/image_tracking/README.md>).
Synthetic accuracy and identity checks qualify this constant-velocity baseline,
not arbitrary occlusion or production tracking performance.
Core is **158/175 (90.3%)**, overall **221/470 (47.0%)**; cycle 18/20.
Next qualify periodic detector refresh and local-tracker handoff (S1-172).
Native EXR (S1-125) and cached LK-pyramid consumption (S1-155) remain open.

**Saved foreground references (S1-170)** adds clean-reference capture/publication
and sealed file restoration to `sequence.mog2` and `sequence.knn_background`.
Declared camera/calibration IDs, size/depth/encoding, numerical grid/pyramid and
explicit recipe binding gate native allocation. Bounded replay must recover the
clean background exactly before the first current image can emit; current tickets
and geometry survive, without reviving saved acquisition identities. Frozen
MOG2 retains its model. This wheel's KNN can update at zero learning rate, so its
frozen workflow replays a disposable query model per activation. Guarded updates
require a foreground mask and replace marked samples with trusted background
before native learning, preventing the observed KNN mask-update leakage. The
workaround cost and native scope are explicit. Fifty new checks and **102 targeted
checks** including existing native-background, sequence and reference regressions
passed. All **16 installed Debug/Lean workflow outcomes** matched across **24
activations**, including deliberate mismatch rejection and reference publication
in separate writable copies. The app was reinstalled; four packaged modules match
working bytes. Thirteen original asset hashes, eleven strict JSON files, exact
regeneration, generated controls/counts, local links and text contracts were checked.
Eight original MIT projects
cover first-image MOG2/KNN, protected updates,
five-image replay, Float32 TIFF, deliberate camera mismatch and reference capture.
Independent/native masks, persistent parts, fresh roots/tickets, context/format
rejection, corruption/pins, cache/reset, readiness/work guards, native failure
recovery, atomic publication, XML/Save As/reopen and offscreen controls qualify
this clean-image reconstruction baseline. Native model/mixture history and
physical camera identity/cleanliness are not established by a saved reference.
See [contracts](background-reference.md) and
[eight projects](<../examples/opencv tools/background_reference/README.md>).
Core is **156/175 (89.1%)**, overall **219/470 (46.6%)**; cycle 17/20.
Next qualify periodic detector refresh and local-tracker handoff (S1-172).
Native EXR (S1-125) and cached LK-pyramid consumption (S1-155) remain open.

**Reference-based rolling-shutter correction (S1-169)** adds
`inspect.scanline_motion` feeding the existing `cv.warp_flow` sampler. Native
Shi-Tomasi/LK correspondences feed robust degree 1-5 horizontal/vertical row
polynomials; separate held-out tracks, row span/gap limits, explicit extrapolation
and displacement/row-order bounds gate every field. Failed fits withhold Flow.
Content/direction-bound image pairs prevent stale sampling; current pixels, depth,
encoding, tickets and video time survive on the reference grid, with explicit
coverage and nonlinear output-to-source maps. Six original MIT projects cover
known cubic row motion, six-frame FFV1 replay, 16-bit BGR, a current moving part
fitted from a static strip, and deliberate no-texture/row-gap failures.
**57 new checks** and **110 targeted checks** including dense-warp, stabilization
and reference regressions passed. All **12 installed Debug/Lean workflow outcomes**
(**22 activations**) matched, including deliberate failures. The app was reinstalled;
four packaged source modules matched exact working bytes; eight original PNG/video
hashes, exact regeneration/readback, generated controls/counts, strict JSON, local
links and text contracts were checked. Independent truth verifies near-edge geometry,
substantial error reduction, current-part preservation and exact video/timing
transport within timestamp tolerance. Range/shape/encoding/finite/resource errors,
robust/held-out rejection, all polynomial degrees, unsafe/out-of-model geometry,
paired-image corruption, concurrency/reset, XML/reopen and offscreen controls are
covered. See [contracts](rolling-shutter.md) and
[six projects](<../examples/opencv tools/rolling_shutter/README.md>).
This is a reference-based row-translation baseline; it does not claim general
projective correction, physical readout calibration or production qualification.
Core is **155/175 (88.6%)**, overall **218/470 (46.4%)**; cycle 16/20.

**Restore detail from aligned neighbors (S1-168)** adds
`sequence.restore_neighbors` for finite registered captures, explicit horizontal/
vertical box or Gaussian target blur, local sharpness qualification and a
channel-wise blur-prediction/change-halo gate. Target coverage never expands;
selection fallbacks and detected foreground changes retain exact source samples.
Best or weighted fusion reports original donor indices, actual contribution
masks and capture tickets while preserving the current target ticket, pixel
depth, channel order, alpha and coordinate/pyramid payload. Controlled moved,
appearing and disappearing parts verify that detected changes do not duplicate
or erase parts. Six original MIT projects cover alternating sharp/blurred/sharp
captures, Gaussian blur, 16-bit BGR with coverage/region selection and explicit
no-donor pass-through/failure. **69 focused checks** qualify independent sharp
truth and error reduction, supported neighborhoods, extreme floating values,
current-ticket identity, concurrency, XML/reopen, offscreen dropdowns and recovery.
All **110 targeted checks**, including related focus-fusion/reference regressions,
passed; **12 installed Debug/Lean outcomes** matched, including intentional failure.
The app was reinstalled; four packaged source modules, eight original image hashes,
strict JSON, deterministic regeneration, local links and text contracts were checked.
The native video deblurrer is unavailable in this Python wheel; this application
equivalent requires known registration/blur and cannot certify low-contrast or
model-indistinguishable changes. See [contracts](neighbor-restoration.md) and
[six projects](<../examples/opencv tools/neighbor_restoration/README.md>).
Core is **154/175 (88.0%)**, overall **217/470 (46.2%)**; cycle 15/20.

**Saved image-motion trajectories (S1-167)** adds Capture, Save, Load and Replay
tools for versioned source-to-target affine corrections. Ordered pixel/type/encoding
fingerprints, source coordinate/pyramid geometry and media indices/timestamps bind
the complete current clip before warping. Nominal indexed timing is an explicit
alternative. Validity/reasons and segment target grids persist; current tickets
and custom metadata survive without reviving capture identities. Replay has no
cursor or fit cache. Reject, failed-partial and explicit-skip policies handle
invalid/low-coverage frames; all-invalid clips cannot pass. Strict bounded JSON,
canonical clip/revision IDs, optional file SHA256, exclusive/atomic publication
and Save As assets qualify persistence. The native videostab motion-file classes
are absent from this Python wheel; this is a validated application record format.
Ten original MIT projects use known integer shifts in PNG/FFV1, uint16, actual
media timing, explicit invalidity, native fit/capture parity and deliberate
pixel/order/time rejection. **67 focused checks** include independent pixels and
coverage, changed acquisition roots/current tickets, timestamps, segment geometry,
single-frame clips, inverse/validity guards, all-invalid/coverage policies, native
failure recovery, safe file publication, XML/reopen and offscreen controls. All
**20 installed Debug/Lean outcomes** matched. App reinstall, six packaged source
modules, sixteen original image/video/trajectory hashes, deterministic
regeneration, strict JSON, generated references/counts, local links and text
contracts were verified. Core is **153/175 (87.4%)**, overall **216/470 (46.0%)**;
cycle 14/20, no broad suite repeated. Records are bounded to 1–64 frames and affine
corrections; unbounded append recording and native videostab file interoperability
are not claimed. Content/timing association does not prove physical camera identity
or stabilization accuracy. See [contracts](motion-trajectory.md) and
[ten projects](<../examples/opencv tools/motion_trajectory/README.md>).

**Relative image frequency response (S1-166)** adds `inspect.frequency_response`
for aligned sample/reference captures. Native float64 DFT/division produces
gain/phase maps only where the reference excites the selected frequency band/cone.
Shared masks/regions, optional weighted centering and None/Hann/square-root Hann
windows define the aperture. Coherent amplitude floors and a pre-centering
numerical floor suppress weak/constant references; unit-normalized denominators
avoid native epsilon bias. Sample-energy gating distinguishes zero gain from
undefined phase. Radial means/circular phase, inclusive gain/phase judgments and
explicit no-support failures are exposed. Original sample depth/encoding is
preserved; diagnostic maps have a separate frequency grid with both source
contexts/tickets retained. Raw/unsigned-unit scaling and semantic color channels
are configurable. Ten original MIT projects use exact uint16 periodic binomial
blur, known shifts/brightness, a sparse grating, masked exterior and deliberate
support/gain/phase/grid/budget failures. **73 focused checks** cover independent
NumPy/analytic references, odd/even grids, gray/color/alpha/high depth, 1e±100
signals, selections/windows, numeric floors, payloads, guards, native exceptions,
parallel instances, XML/reopen and offscreen controls. All **20 installed
Debug/Lean outcomes** matched. App reinstall, four packaged source modules,
original asset hashes/regeneration, strict JSON, generated references/counts,
local links and text contracts were verified. At that completion core was **152/175 (86.9%)**,
overall **215/470 (45.7%)**; cycle 13/20, no broad suite repeated. This direct
single-pair measurement does not prove physical alignment, optical MTF
certification or statistical coherence. Windows/selections can bias the ratio.
See [contracts](frequency-response.md) and
[ten projects](<../examples/opencv tools/frequency_response/README.md>).
Saved motion trajectories follow in S1-167 above.

**Registered-view replay (S1-165)** adds `cv.replay_registered_views`: independent
images and matching coverage groups on full, union or common-valid cropped grids.
Per-member tickets/timestamps, custom data, source/pyramid provenance and inverse
coordinate maps survive; Unbatch enables serial downstream inspections without
blending images. Stable-ID/legacy layouts share the existing missing-view and
strict-grid rules. Exact support handles invalid borders and mask holes; no
common support is a failed status with no frame events. The default preserves
uint8/uint16/float32/float64 gray/RGB/BGR(A). Optional native detail placement uses
the AS_IS/CROP factories with exact uint8 gray/color conversion and explicit mask
enforcement. A direct native crop-constructor fault was isolated; the working
factory is used exclusively. Dense-workspace guards precede warping/allocation.
Nine original MIT projects cover union/common crops, native masks, missing/reordered
inputs, uint16, per-ticket statistics and deliberate no-support/depth/budget
failures. **115 focused checks** include independent pixels, half-pixel averages,
rotation, support/coordinate/ticket/pyramid contracts, native reset, independent
parallel instances, exception recovery, XML/reopen and offscreen dropdowns. All
**18 installed Debug/Lean outcomes** matched. App reinstall, four packaged source
modules, nine original image/layout hashes, deterministic regeneration, strict
JSON, generated references/counts, local links and text contracts were verified.
The binding inventory also refreshes accumulated existing QR references; these
are reference observations and add no capability completions. At that completion core was
**151/175 (86.3%)**, overall **214/470 (45.5%)**; no broad suite repeated.
Replay does not establish physical camera identity or synchronized exposures.
See [contracts](registered-view-replay.md) and
[nine projects](<../examples/opencv tools/registered_view_replay/README.md>).
Relative frequency response follows in S1-166 above.

**Stable calibrated mosaic reuse (S1-164)** extends `cv.register_scan_layout`
and `cv.render_mosaic_tile` with opt-in source IDs from labels, per-member payload
metadata or an explicit list/input. Version-2 layouts seal calibrated geometry;
reordered and missing acquisitions retain calibrated blend priority and a fixed
full-canvas root, including when the anchor camera is absent. Strict grid checks
reject changed dimensions/depth/encoding and declared crop/frame changes. An
explicit pixel-index assertion is available and reported. Missing views can
reject output, emit failed partial data, or allow an explicitly incomplete tile.
Coverage/overlap, current contributor tickets and source/tile transforms remain
available. Legacy ordered projects retain their original version-1 behavior.
Load/Save mosaic layout adds bounded strict JSON, optional exact-byte SHA256,
no-overwrite/atomic replacement and project-relative Save As asset copying.
Nine original MIT projects cover controlled fixed geometry, reordering, missing
middle/anchor/single views, explicit rejection, masked multiband tiles and separate
native registration. The **122 focused checks** include exact independent pixel
references, coverage/priority, feather/multiband tile seams, stable coordinates,
native fitting versus reuse, huge virtual bounds, persistence, exceptions and
offscreen controls. All **18 installed Debug/Lean outcomes** matched. App reinstall,
six packaged source modules, original image/layout hashes, deterministic
regeneration, strict JSON, references/counts, local links and text contracts were
verified. At that completion core was **150/175 (85.7%)**, overall **213/470 (45.3%)**; no broad suite
repeated. IDs and declared grids do not prove physical camera identity or
synchronized exposures; this is planar transform reuse. See
[contracts](mosaic-layout-reuse.md) and
[nine projects](<../examples/opencv tools/mosaic_layout_reuse/README.md>).
Registered-view replay follows in S1-165 above.

**Feature repeatability and match accuracy (S1-163)** adds
`inspect.evaluate_features` for existing ORB/BRISK/AKAZE/SIFT/KAZE feature sets.
The legacy evaluation functions are absent from the Python wheel; the replacement
explicitly measures center reprojection under a caller-supplied independent image
transform, with bidirectional common support and optional selections. Maximum
one-to-one geometric pairing defines repeatability; unique correct accepted pairs,
duplicate penalties and grouped thresholds define precision/recall. Native
distance/ratio matching or existing matcher records feed the benchmark. Undefined
metrics emit no scalar; no-support cannot report a passing evaluation.
Eight original MIT projects use independently rendered identity/rotation/projective
and occluded image pairs, existing radius matching and deliberate wrong-transform,
empty-feature and pair-budget failures. Exhaustive 3×3 graph oracles and independent
no-augmenting-path certificates verify maximum assignments and threshold behavior.
The **59 focused checks** include supported native descriptor families, source
grids/tickets, budgets, error recovery, parallel instances, XML/editor controls,
graphics-off and odd-width/half-pixel preview mappings. All **16 installed
Debug/Lean outcomes** matched. App reinstall, five packaged source modules,
original image hashes/regeneration, strict JSON, generated references/counts,
local links and text contracts were verified. At that completion core was
**149/175 (85.1%)**, overall **212/470 (45.1%)**; no broad suite repeated. Legacy ellipse-overlap scores
are a separate metric; caller-supplied transform independence cannot be proven by
the block. See [contracts](feature-evaluation.md) and
[eight projects](<../examples/opencv tools/feature_evaluation/README.md>).
Stable source identity and missing-view reuse follow in S1-164 above.

**Structured-append QR recovery (S1-162)** adds `inspect.read_qr_append`
for a single scene or an atomic image group, with native standard/ArUco detection
and per-symbol byte decoding. Actual QR module headers, exact format copies and
deinterleaved RS codeword integrity qualify sequence indices/count/parity without
trusting generator metadata or visual order. Unique complete indices, payload XOR,
optional expected SHA256 and strict ASCII/UTF-8/hex conversion gate full outputs;
missing/duplicate/mismatched/unverified sets emit status and no partial payload.
The header verifier conservatively rejects damaged raw codewords even when native
OpenCV repairs the payload. QR parity alone cannot distinguish all mixed sets;
the collision fixture demonstrates why a known expected hash is useful.
Eight original MIT projects cover shuffled scene/batch success and six deliberate
failures. Native references cover 108 grids across nine sampled versions spanning
1–40 and all correction levels; 2/16-part limits and split UTF-8 are checked.
**147 focused checks** and **16 installed Debug/Lean outcomes** matched.
Per-member tickets/grids, source-space graphics, selection, global candidate and
pixel/byte guards, native exception recovery, parallel instances, XML/reopen and
inspector dropdowns are qualified. App reinstall, six packaged source modules,
original assets/regeneration, strict JSON, links and text contracts were checked.
Two factual block-layout tables retain Project Nayuki's full MIT notice and pinned
source; no new decoder dependency was introduced. At this completion core was
**148/175 (84.6%)**, overall **211/470 (44.9%)**; no broad suite repeated. See
[contracts](qr-structured-append.md) and
[eight projects](<../examples/opencv tools/qr_structured_append/README.md>).
**ArUco-backed QR reading (S1-161)** extends `inspect.read_qr` with a
standard/ArUco backend dropdown, preserving the existing default and output ports.
All seven QR finder controls and 35 native ArUco detector fields have explicit
defaults, tooltips, numeric validation and a corner-refinement dropdown. Single
and multi modes work on both backends; curved remains standard-only. Per-call
native instances support previews and independent parallel branches. Pixel/window
guards, explicit uint8 working depth, mask/region semantics, error containment,
camera/module grids and ticket retention are documented.
Six original MIT scenes compare clutter, rotation, two-pixel modules, three labels,
a selected label and no-code behavior. Known rendering transforms bound corner
errors below 2.5 pixels; single rectified patches exactly match original modules.
The standard backend's small-label miss remains an explicit inspection failure,
while ArUco decodes it on this build; this does not rank arbitrary-image robustness.
**116 focused checks** and **12 installed Debug/Lean outcomes** matched, including
that deliberately failed comparison branch. App reinstall, three packaged source
modules, deterministic regeneration, original asset hashes, strict JSON, local
links, generated counts/parameters and text contracts were checked. At this
completion core was **147/175 (84.0%)**, overall **210/470 (44.7%)**; no broad suite repeated.
See [contracts](qr-backends.md) and
[six projects](<../examples/opencv tools/qr_backends/README.md>).
**Temporal pixel statistics (S1-160)** adds `sequence.pixel_moments` with selected
gray/RGB(A) channels or an optional paired image. Centered float64 cumulative and
exponentially weighted moments produce mean, variance, standard deviation,
covariance, correlation, count and effective-support maps. Sample/population
normalization, per-pixel mask/region histories, freeze/sample caps and explicit
variance/correlation validity avoid treating excluded pixels as observations.
Ticket/grid policies separate metadata consistency and asserted pixel registration
from physical synchronization. Memory/workspace guards, context/reset/gap/stream
rules, private worker copies, native exception containment and optional heatmaps
reuse the shared runtime. Seven original MIT replays verify sample deviations of
2/4 units, channel/source covariance, exponential weights, ROI support and
deliberate ticket/memory failures. Independent batch references and a Decimal
oracle qualify small variations around 1e12; ±1e100 samples remain finite.
**94 focused checks** and **14 installed Debug/Lean replay outcomes** passed.
App reinstall, four packaged source modules, generated references/counts,
strict JSON, original asset hashes/regeneration, links and text contracts were
verified; no broad suite was repeated. At this completion core was **146/175
(83.4%)**, overall **209/470 (44.5%)**. Counts/weights do not prove independent observations; scene
movement or lighting drift remains part of measured variation. See
[contracts](temporal-pixel-statistics.md) and
[seven projects](<../examples/opencv tools/temporal_pixel_statistics/README.md>).
**On-demand TIFF page access (S1-158)** adds `input.tiff_page` with a wired or
configured zero-based index, native one-page range decoding and an LRU bounded
by raw page count and bytes. An immutable snapshot and inspected directories
support the existing lossless gray/RGB(A), integer/HDR float TIFF subset, up to
1024 pages and 128 MiB encoded bytes. Refresh policies distinguish file-observation
checks, per-request content verification and explicit pin/reset. Directory-based
pixel/workspace guards run before native pixel decoding. Current acquisition
tickets remain fresh on hits; page grids bind content hash and index. Output
conversion cannot mutate raw cache entries. Copyable bounded state survives editor
worker handoffs, while JSON/XML reopening starts empty. A zero-step Counter input
now supplies a reusable fixed integer selector without resetting the TIFF block.
Five original MIT projects use a 257-page stack with exact uint8/uint16/float32/
float64 reference hashes and deliberate range/workspace failures. The fixed
11-request order makes nine native one-page calls and two hits, retaining at most
196,608 raw bytes versus 13,393,920 raw bytes for all pages. These are residency
and call-count observations, not an application speedup claim. **151 targeted
checks** and **10 installed Debug/Lean outcomes** passed, including existing TIFF,
typed buffers, coordination and reference behavior. App reinstall, exact wheel
source bytes, generated references/counts, strict JSON, regeneration, staged asset
hash, links and original text contracts were verified; no broad suite was repeated.
At that completion core was **145/175 (82.9%)**, overall **208/470 (44.3%)**. ImageCollection is not
exposed by this Python wheel; the qualified fallback still traverses intermediate
directories on a miss. File observations do not detect every same-size/time
rewrite, and native allocations/runtime copies are outside the stated cache
budget. See [contracts](tiff-page-access.md) and
[five projects](<../examples/opencv tools/tiff_page_access/README.md>).
The subsequent S1-160 completion is recorded above.

**Bounded encoded-video decoding (S1-157)** adds `cv.decode_video`, using native
FFmpeg IStreamReader callbacks directly on immutable clip bytes without temporary
video files. Byte/uint8-vector inputs or bounded local snapshots produce ordered
frame groups, an image preview, fresh per-frame tickets/grids and presentation
times. Selection scans decoded ordinals with explicit start/stride/count limits.
Controls expose output formats, native threads/timeouts, orientation, timestamp
and short-clip policies, encoded/decoded budgets and cumulative read/seek limits.
Callbacks contain sticky failures; native capture and reader resources close on
success, invalid input, cancellation and exceptions without partial publication.
Six original MIT FFV1 projects verify exact PNG samples and 10-FPS times, 257-byte
reads, grouped per-frame contour inspection and deliberate read/workspace/invalid
data failures. **156 targeted checks** passed, covering existing replay/control
flow/reference behavior as well as 1/257/4096-byte callbacks, formats, payloads,
XML/Save As, offscreen editor controls and native teardown. **12 installed
Debug/Lean outcomes** matched. App reinstall, exact wheel source bytes, generated
references/counts, strict JSON, deterministic regeneration, ten asset hashes,
links and text contracts were verified; no broad suite was repeated.
At that completion core was **144/175 (82.3%)**, overall **207/470 (44.0%)**. Native false reads do not
distinguish every corrupt clip from clean EOF. Growing/live streams, other
backends and hard native allocation/deadline bounds remain unqualified. See
[contracts](video-buffer.md) and [six projects](<../examples/opencv tools/video_buffer/README.md>).
The subsequent S1-158 completion is recorded above.

**Seeded MIL tracking (S1-156)** adds `sequence.track_mil` with all seven native
parameters, explicit uint8 canonical-grayscale processing, seed/region precedence,
warmup and loss/expiry/reseed, fixed-size box/pose results and source ticket/spatial
metadata. Region centers can gate updates; masks do not mask native MIL training.
Preflight work/state estimates reject excessive configurations before native
allocation. Native exceptions are contained, state survives editor worker handoffs
and saved projects/XML reopen without an opaque native model. Drawable results
honor graphics settings; raster overlays are opt-in. MIL supplies no native
confidence, scale change or part orientation. Five original MIT recorded projects
cover annotated translation, region teaching, template reacquisition and deliberate
region/work failures. Search radius 8 is explicit for their two-pixel motion:
the native default radius 25 showed up to 22.81 pixels of drift in eight local
replays; the tuned radius 8 observed up to 5 pixels. Tests retain an 8-pixel
accepted-center bound after warmup, not a real-scene reliability claim.
**83 targeted checks** and **10 installed Debug/Lean outcomes** passed;
expected failure observations remain failures. App reinstall, wheel source bytes,
generated references/counts, strict JSON, asset regeneration/hashes, links and text
contracts were verified. No broad suite was repeated. Core is **143/175 (81.7%)**,
overall **206/470 (43.8%)** at that completion. See [MIL contracts](mil-tracking.md) and
[five projects](<../examples/opencv tools/mil_box_tracking/README.md>).

**Precomputed optical-flow pyramids (S1-155)** remain Planned. The OpenCV 5.0.0
Python builder returns usable arrays, with optional derivative layers, but both
LK consumer APIs reject all 12 tested tuple/list/UMat variants. No builder-only
block is counted as a reusable cache. A native bridge or tracker-owned cache
still needs ownership/invalidation limits, parity and measured benefit. See the
[reproducible binding audit](optical-flow-pyramid-audit.md). The subsequent
S1-157 completion is recorded above; S1-155 remains open.

**Optical-flow file round trips (S1-154)** complete the existing loader with
`output.flow_file`, native read/write parity, bounded Unicode-safe snapshots,
explicit float64 narrowing/error, invalid-vector policies, optional previews and
exclusive UUID/fixed file publication. A SHA-bound finite JSON companion records
declared direction and optional image-pair pixel/type/encoding fingerprints plus
spatial/pyramid geometry. Reload can verify both anchors and bind their current
index grid without restoring old tickets or rescaling vectors. Warp/refinement
also reject contradictory directions, modified fields or mismatched images.
Five original MIT projects cover analytic signed motion, native round trips,
measured Farneback motion, bare interoperability and deliberate wrong-pair/direction
rejections. On the controlled translation the computed interior median/p95 endpoint
errors are about 0.00018/0.00243 pixels; this is fixture evidence, not an accuracy
claim for general scenes. **134 targeted file/warp/refinement/editor/example checks**
passed. All **10 installed Debug/Lean CLI outcomes** matched, including two invalid
association cases. App reinstalled; wheel source bytes, generated references/coverage,
strict JSON, source hashes, links and text contracts verified. No broad suite was
repeated. At that completion core was **142/175 (81.1%)**, overall
**205/470 (43.6%)**. The subsequent S1-155 binding audit and S1-156 completion are
recorded above. See [file contracts](flow-files.md)
and [five projects](<../examples/opencv tools/flow_file_roundtrip/README.md>).

**Program lifecycle and self-starting ROS demos** add a root **Program → Settings
and scripts** dialog with initial JSON variables, Startup, Before run, After run
and Shutdown hooks, managed services, asset declarations and runtime status.
Hooks run in bounded application-Python processes. Services use explicit argument
lists, readiness waits and owned process trees; ROS services use the existing
separate Lyrical profile. Services persist across Run once, while GUI execution
copies borrow ownership. New/Open, session close and application shutdown close
block resources, run Shutdown and stop services, with asynchronous window cleanup
and a final application-exit cleanup path. Partial startup, cancellation, hook
errors and unexpected service exit have explicit cleanup/diagnostic behavior.
Validation and file opening do not start services. Save As copies declared assets;
JSON/XML, project comparison, exported guides and the assistant API retain settings.
Two self-starting localhost Fast DDS programs reuse the real, attributed VisA PCB
photo for image and data reception without a separately started publisher.
Verification passed **266 focused lifecycle/editor/API/queue/scheduler/persistence/
ROS compatibility checks** and **five opt-in native Lyrical/Fast DDS checks**,
including real image bytes, repeated-run service reuse, native node cleanup and
application-exit joins. All **four installed Debug/Lean CLI runs** reproduced both
examples across two cycles, with closed service status and shutdown activity in
the final receipts. The app was reinstalled; packaged source bytes, asset hashes,
strict JSON, links, text contracts and generated references were verified. No full
regression suite or simulator/robot operation was run. That infrastructure increment
left OpenCV coverage at **141/175 core (80.6%)**, **204/470 overall (43.4%)**;
the subsequent S1-154 completion is recorded above. See [program lifecycle](program-lifecycle.md) and
[the ROS programs](<../examples/industrial integration/ros2_program_lifecycle/README.md>).

An open production-runtime follow-up is explicit **block resource preparation**
on the actual execution instances, including nested ToolBlocks and editor worker
handoffs. It must be bounded/cancellable, retain the execution client's prepared
resources, report resource status separately and run no dummy image, inference,
ticket or inspection result. It must not run on open/validate. Startup scripts
are separate subprocesses and cannot prepare an in-process block worker. The
[GDRNPP preparation study](<../examples/Simple Plugins/gdrnpp/dev/resource_prepare/README.md>)
provides supporting workflow evidence; it does not add this automatic SDK hook.
Track the shared lifecycle seam under [production runtime #9](https://github.com/votecoffee/OpenCVDataflowGUI/issues/9).

A separate plugin/viewer follow-up is **cached-result rendering** on the owning
execution worker. A live output viewer should be able to select a proposal or
change diagnostic image/cloud views from an already completed result, with no
new inference, acquisition ticket, inspection history entry or numeric-output
mutation. Use bounded requests, cancellation and invocation/project/selection
identity checks to discard stale replies; shutdown must dispose queued work.
Expose the capability through a reusable plugin API rather than requiring each
tool to build its own popup. This remains planned and adds no vision completion.

**Codec preflight (S1-153)** now provides `cv.probe_image_file` with native reader
signature checks, page/frame counts and encoder registry queries. File, Writer
and combined modes expose separate optional observations, requested count flags,
an encoder-format dropdown/custom suffix and inclusive page policies. A bounded,
hashed Python snapshot feeds both file probes and supports Unicode source paths;
temporary copies are removed and original bytes remain untouched. No source image
ticket or pixel output is created. Expected external-file/native failures emit
structured failed preflights; invalid configuration emits no result. Reader/count
success explicitly does not certify compressed pixel integrity, image-type/codec
option compatibility, destination permissions or a later independent file read.
Verification passed **59 focused codec/reference/editor/example checks** covering
stills, mixed TIFF pages, APNG/GIF/WebP frames, writer availability, native failures,
Unicode paths, changing snapshots, limits, ticket payloads, corrupt pixels behind
valid headers, XML, Save As and deterministic fixtures. All **10 installed
Debug/Lean CLI outcomes** matched five original MIT projects. The app was
reinstalled; generated references/coverage, strict JSON, text contracts, links and
wheel source bytes were checked. No broad suite was repeated. Core is now
**141/175 (80.6%)**, overall **204/470 (43.4%)** at that checkpoint. Optical-flow
file round trips are now qualified above (S1-154). See
[the preflight contract](codec-preflight.md) and
[five projects](<../examples/opencv tools/codec_probe/README.md>).

**Run-linked contours (S1-152)** now supplies `inspect.run_contours` for uint8
sparse masks, reusing the ordinary contour measurements/collection/selection
contract. A strip-based horizontal-run preflight bounds native input complexity;
contour and vertex budgets reject oversized output before measurement/JSON work.
Optional raster outputs default off. Offset, mask/region center-or-clip selection,
tickets, pyramid frames, drawable graphics and inspection-count judgments are
qualified. The installed API returns flat links and native run-endpoint polygons:
hole areas can differ from ordinary contours, so this tool explicitly publishes
List semantics without hole parents. Ordinary contour/tree defaults are preserved.
Verification passed **51 focused contour/reference/editor/example checks** and
**10 installed Debug/Lean CLI outcomes** across five original MIT projects,
including deliberate run-budget rejection and count failure. Independent rectangle
geometry, raw native endpoints, degenerate masks, hierarchy limitations, selection,
offset frames, guards, XML, Save As and deterministic regeneration were checked.
A reproducible Windows native-only benchmark on 8000-square sparse masks observed
61.21 MiB versus 0.72 MiB additional peak commit; native medians were 25.73 versus
3.33 ms, with a separate 16.26 ms run preflight. It excludes graph/JSON/raster
cost and is not a speed guarantee. Generated references, strict JSON, local links,
text contracts and wheel bytes were checked; the application was reinstalled.
Core is now **140/175 (80.0%)**, overall **203/470 (43.2%)**. This closes the
20-increment cycle; the 4,801-pass broader checkpoint above is complete. Codec
preflight is now qualified separately above. See [the explicit native limits](run-contours.md)
and [five projects](<../examples/opencv tools/run_contours/README.md>).

**Binary hit-or-miss (S1-151)** now provides `cv.hit_or_miss` with a visual
foreground/background/ignore kernel grid. Standard shape presets remain available;
ordinary Morphology keeps its binary editor. Strict uint8 binary validation,
explicit nonzero/polarity modes, anchors, repeated erosions and native border
controls have qualified behavior. Full-kernel support excludes padded evidence
by default and bypasses native work when no complete footprint fits. Mask/region
inputs filter centers while neighborhoods retain the source image. Complete masks
and total counts remain available when coordinate/graphic caps sample the results.
Optional count gates emit valid failed inspections and reasons; invalid inputs
and exceptions emit no processing result. Tickets and spatial/pyramid payloads
retain their source context.
Verification passed **87 targeted morphology/reference/editor/example checks**,
including an independent Boolean erosion oracle, asymmetric/even kernels, both
constraint polarities, selection/frame guards, bounded coordinates, graphics-off,
signed-cell editing/resizing, isolated last-input preview, XML, Save As and the
existing binary editor. All **12 installed Debug/Lean CLI outcomes** matched six
original MIT projects, including deliberate inspection failure and invalid input.
Generated references/coverage, deterministic fixtures, strict JSON, local links,
text contracts and wheel source bytes were checked; the app was reinstalled.
No broad suite was repeated. Core is now **139/175 (79.4%)**, overall
**202/470 (43.0%)** at that increment. Run-linked extraction is now qualified above. See
[the matching contract](hit-or-miss.md) and
[six projects](<../examples/opencv tools/hit_or_miss/README.md>).

**Multipage memory transport (S1-149)** now provides `cv.encode_pages` and
`cv.decode_pages` under OpenCV Image Codecs. Ordered groups retain mixed sizes,
uint8/16 or float32/64 samples, logical channel order and per-page tickets,
coordinate/pyramid metadata and labels through immutable typed packets. Raw
TIFF bytes are also available, with explicit fresh-page provenance on decode.
Selection/stride, preview, format/depth conversions, compression, prediction,
strip height and DPI have controls and constraints. Directory preflight bounds
declared pages, fields, offsets, pixels and conversion workspace before native
pixel decoding; encoder readback verifies exact samples before publication.
Verification passed **96 targeted codec/reference/editor/example checks**, including
classic/BigTIFF and both byte orders, mixed depths/alpha, independent integer
TIFF/DPI readback, payloads, selection guards, contained failures, XML, Save As
and deterministic original fixtures. All **10 installed Debug/Lean CLI outcomes**
matched five projects, including deliberate budget and predictor rejections.
Generated references, strict JSON, text contracts, local links and wheel contents
were checked; the app was reinstalled. No broad suite was repeated. Core is now
**138/175 (78.9%)**, overall **201/470 (42.8%)** at that increment. Hit-or-miss
morphology is now qualified separately above. Native EXR still requires a
codec-capable build (S1-125); float64 multichannel TIFF cross-reader metadata
qualification remains open. See [the buffer contract](multipage-memory.md)
and [five projects](<../examples/opencv tools/multipage_memory/README.md>).

**Multiband mosaics (S1-117)** now extend registered image pairs, ordered scans
and bounded tile rendering. A mask-aware Float64 Gaussian/Laplacian path preserves
high-depth/HDR/alpha signal through composition; the explicit native CPU detail
backend offers float32/int16 weights for uint8 gray/RGB/BGR. Source-only samples
are restored after warping/correction, original coverage remains authoritative,
and globally aligned filter halos keep tiled output consistent with dense output.
Preflight workspace estimates include pyramid padding and peak buffers. Native
integer precision differs from Float64; the installed build's OpenCL path was
not qualified and is bypassed with caller settings restored.
Verification passed **116 targeted stitching/multiband/reference/editor checks**,
including analytic means/constants and controlled intensity steps, direct CPU
native references, HDR, odd grids, masks, dtype/encoding, tiled coordinates,
workspace guards, failure containment, controls and XML. All **14 installed
Debug/Lean CLI outcomes** matched seven new real-PCB-photo projects, including
the intentional native-depth rejection. Source/derivative attribution and hashes,
deterministic regeneration, strict JSON, text contracts, local links, generated
references and wheel contents were checked; the app was reinstalled. No broad
suite was repeated. Core is now **137/175 (78.3%)**, overall **200/470 (42.6%)**.
In-memory multipage transport is now qualified separately above. Native EXR qualification
(S1-125) still needs a codec-capable build. See [the blending contract](multiband-mosaics.md)
and [seven runnable projects](<../examples/opencv tools/multiband_mosaic/README.md>).

**Connection health monitors** now provide ROS 2, MQTT, EtherNet/IP, ControlLogix
and FANUC status without image inputs or required graph connections. Protocol
failures alarm red; responding endpoints with failing configured resources warn
amber. Critical ROS node/service absence also alarms. Optional read-only empty
GetParameters calls distinguish advertised from responsive ROS services; other
service types use discovery only. Thumbnails show the latest observation and
turn amber when stale, including in Lean mode. Hidden optional outputs, explicit
fail-on-alarm, interval caching and grouped endpoint logs support supervision
without creating image tickets. See [contracts and limitations](connection-health.md)
and [eight disabled/offline projects](<../examples/industrial integration/connection_health/README.md>).
Verification passed **164 focused protocol/runtime/scheduling/diagnostic/editor
checks** and **four native localhost Lyrical/Fast DDS checks**. Real local Paho
handshakes distinguish rejected subscriptions, missing/retained messages and
missing CONNACK. Native ROS checks cover receipt freshness, QoS/interface faults,
read-only service responses, an advertised but unresponsive service, worker
failure/recovery and cleanup. CIP/FANUC read paths use controlled replies; no
physical PLC/robot acceptance is claimed. All **16 installed Debug/Lean CLI
outcomes** matched (two activations each), including intentional offline alarms.
Deterministic project regeneration, strict JSON, text contracts, local links and
wheel contents were checked; the app was reinstalled. No broad suite was repeated
and no OpenCV coverage count changed. A supervisor independent of blocked graph
iterations, additional service-specific read-only probes and shared transport
pooling remain future work; current monitoring is explicitly scheduled by graph
activations.

**Camera health monitoring** (`inspect.camera_health`) now compares each image
with an explicitly trained, immutable reference/history. Background tracking
rejects coherent moving foreground; alternatively, one or more trained static
fiducials supply position evidence. Named lighting/focus regions follow the
measured image-plane transform. Separate warning/alarm limits cover position,
rotation, scale, channel-mean change and sharpness loss. Missing or insufficient
evidence alarms with reasons. The modeless trainer captures completed input
publications or imported images, uses the existing region editor, trains private
copies in a worker, and stages a pinned asset for explicit inspector Apply.
See [the training and measurement contracts](camera-health.md) and
[ten real-photo replay projects](<../examples/custom tools/camera_health/README.md>).
Verification passed **83 focused monitor/focus/plugin/editor checks**. All
**20 installed Debug/Lean CLI outcomes** matched, including controlled warning,
alarm and unavailable-evidence cases. Known translations, rotations, scales,
lighting gains and blur, multiple regions/history, grayscale/color/high-depth
formats, tickets, graphics-off, exception containment, sealed assets and XML
were checked. Deterministic image/model/project regeneration, source attribution,
strict JSON, text contracts, local links and wheel contents were checked; the app
was reinstalled. These image-based health indicators are not physical camera
calibration. This composite workflow reuses existing native capabilities and does
not change OpenCV coverage counts. No broad suite was repeated.

**Differential exposure comparison (S1-116)** now provides robust local/global
gain/offset fitting for already aligned reference/candidate images. Separate
fitting and inspection selections, effective support, gain/contrast/saturation
guards and explicit coverage limits keep unsupported pixels out of judgments.
Raw and adjusted residuals precede output rounding/clipping; per-channel reports,
drawable defect graphics and ticket failure reasons retain inspection evidence.
This complements flat-field and single-image illumination tools. Stable fit areas
and defect-scale validation are still necessary: broad defects can be learned
as lighting. See [the fitting contract](differential-exposure.md).
Verification passed **122 focused photometric/reference/editor checks**, including
independent local least-squares fits, known gains/offsets, a specified 20-pixel
defect, raw/adjusted metrics, native depths/alpha, masks, support and frame failures,
roundoff limits, XML and controls. All **eight installed Debug/Lean outcomes**
matched four new original examples, including intentional defect/support failures.
Deterministic PNG/project regeneration, strict JSON, generated coverage/reference
checks, source text contracts, links and wheel contents were checked; the app was
reinstalled. No broad suite was repeated. The multiband extension (S1-117) is now qualified above; native EXR still needs
a capable build.

**Coverage-aware mask resizing (S1-118)** now extends the existing resize/region
baseline with `cv.resample_mask`. Whole-grid pixel-cell area integration returns
binary acceptance, fractional coverage, resize geometry and source provenance.
Threshold one requires complete validity, zero accepts any positive area, and
intermediate limits are inclusive. Known target-frame mismatches are rejected.
Three original synthetic examples compare thresholds, aligned fractional chains
and a contained crop/resize mismatch. See [mask coverage contracts](regions.md#resample-validity-mask-coverage).
Verification passed **111 focused mask/region/native-reference/editor checks**.
All **six installed Debug/Lean outcomes** matched, including the deliberate
target-frame rejection. Exact rational cell intersections and native area
downsampling checks cover arbitrary ratios, holes, thin stripes, fractional
inputs and coverage conservation. Regeneration, JSON, source text contracts,
generated references and packaged module/registry contents were checked; the
app was reinstalled. No broad suite was repeated. Core coverage reached
**135/175 (77.1%)**, overall **198/470 (42.1%)** at that checkpoint. The paired
exposure follow-up is described above; native EXR qualification remains open.

ROS **ROI/binning-aware intensity rectification** extends the existing block
without adding another type. Raw K and rectified P are adjusted independently.
A dropdown selects the CameraInfo ROI, full sensor canvas or custom rectified
ROI, followed by optional output resizing. `do_rectify=true` requires an explicit
canvas choice; no tight ROI is estimated. Exact declared software crop/binning
transforms are accepted, unrelated pixel warps rejected, partial bins reported
and uncaptured output pixels remain invalid in the coverage mask.
Verification passed **161 focused native-OpenCV/offline/editor checks**, including
independent full-sensor projection references, pinhole/fisheye maps and pixels,
nonuniform binning, ROI/range failures, software spatial transforms, XML and enums.
All **six installed Debug/Lean outcomes** matched the three rectification examples.
The new real-PCB fixture explicitly labels its synthetic calibration and software
acquisition geometry. There are now nineteen ROS examples; live endpoints stay
disabled. The app was reinstalled and the wheel checked. No broad suite or
robot/simulator operation was performed. Automatic tight ROI estimation, stereo
baseline handling and physical depth reprojection remain open. See
[rectification contracts](ros2-rectification.md).

ROS **full-grid CameraInfo intensity rectification** now remaps pinhole/fisheye
images with explicit K/D/R/P, including nonidentity R. It returns a new optical
and pixel frame, current-grid camera/CameraInfo, raw-to-rectified rotation,
source-center validity mask and reusable coordinate maps. Ambiguous scalar data
requires an Intensity declaration; physical depth, already-rectified models
and stereo P translation are rejected. The first increment rejected cropped/binned
grids; the follow-up above adds explicit ROI/binning handling. Calibration source
headers and static bindings remain in Info rather than being silently rewritten.
Two new examples use a real PCB photo with clearly synthetic calibration and a
disabled static/raw-image subscriber. See [rectification contracts](ros2-rectification.md).
Verification passed **137 focused native-OpenCV/offline/editor checks**, including
independent point projection, pinhole/fisheye pixel parity, formats, border modes,
map reuse, endian normalization, ticket/run/recipe isolation, XML and typed controls.
All **four installed Debug/Lean outcomes** matched the new rectification examples.
The separately published bin-to-grid app/source packages were integrated through
`af16ddd` and its manifest fix `78c8cec`. Four pinned manifests (124 files) and two
Debug/Lean recorded-review replays passed; those replays checked saved evidence
and did not rerun simulator motion. The app was
reinstalled; no broad suite or robot/simulator operation was performed here.
Stereo baseline, automatic tight rectified ROI estimation and physical depth rectification
remain future work.
These native calls already exist in the coverage checklist; no OpenCV completion
row or denominator change is claimed for this ROS workflow.

ROS **ordered image timestamp pairing** now buffers two streams with positive
integer acquisition headers. Earliest feasible FIFO heads pair within an explicit
tolerance; older unmatched heads and receipt-time expirations are dropped.
Queues are bounded, duplicates do not replay, and backward stamps hold until
reset/new run context. Common pair tickets retain both original headers/tickets
and optional acquisition provenance. No clock alignment, spatial registration or
physical synchronization is inferred. Pair before static CameraInfo binding for
registered RGB-D. A real PCB fixture explicitly uses artificial times; a disabled
RGB-D template shows the complete chain. See [pairing contracts](ros2-time-pairing.md).
Verification passed **176 focused offline/editor/coordination checks** and one
native localhost DDS check: an out-of-window image was discarded, a later pair
matched at 1 ms, and static calibration produced the expected colored meter cloud.
Independent FIFO references exercise varied arrival interleavings; integer-ns,
limits, expiry, holds, run/recipe isolation, XML and editor controls were checked.
All **four installed Debug/Lean outcomes** matched the two new examples. The app
was reinstalled, wheel source contents and cleanup checked, and the catalog
imports without ROS extensions. No broad suite, simulator or robot operation
was performed.
This integration does not change OpenCV coverage counts. General out-of-order
matching, multi-stream assignment and clock alignment remain future milestones.

ROS **static CameraInfo reuse** now applies a cached calibration to successive
ticketed images without rewriting its original acquisition header. Explicit
bindings record calibration revision, original provenance, image ticket/grid,
receipt age and optional run context. Calibration updates alone emit nothing;
early images are discarded, expiry/reset invalidates the cache, and stale run
identities are rejected. The RGB-D validator's new Bound static mode verifies
these bindings while Per acquisition remains the default. A real T-LESS example
and disabled retained-calibration subscriber bring the ROS catalog to fourteen.
Verification passed **209 focused offline/editor/coordination checks** and one
native localhost DDS check: calibration was published once before subscription,
then reused for two independent image tickets and their meter point clouds.
All **eight installed Debug/Lean CLI outcomes** matched the four new/updated
calibration graphs; repeated offline runs issue fresh processing tickets for the
same recorded image. The app was reinstalled and packaged sources checked.
No broad suite, simulator or robot operation was performed; this integration
increment does not change the OpenCV coverage denominator.
See [static calibration contracts](ros2-static-camera.md). Approximate-time image
pairing now has a two-stream ordered implementation; broader timing and
stereo/rectification support remain separate work.

ROS **strict poses, acquisition-time TF and run/reset identity** now provide six
additional blocks. Stamped pose/transform conversion names parent/child direction,
meters/millimeters and quaternion policy. A persistent optional TF2 worker queries
positive acquisition time with bounded waits, age limits and cancellation; observed
clock resets invalidate its epoch. Static lookup timestamps are query times, not
source measurements. One run authority emits an unsaved session/generation and
opaque token; acquisition tags and guards reject stale local values/groups or
explicit external envelope tokens. These are data checks, not motion permission.
Three new examples cover numeric poses, a real PCB run-scope workflow and a
disabled TF acquisition. See [pose/TF contracts](ros2-poses-tf.md).
Verification passed **221 focused offline/editor/coordination checks**, **five
native TF checks** and three existing native DDS spot checks. Exact interpolation,
inverse direction, static-history recovery, age/future limits, backward clock
jumps, stale contexts and cancelled-worker cleanup were checked on localhost.
All **24 installed Debug/Lean CLI runs** matched the twelve ROS examples. The
separately integrated planning package passed its 22 core checks and fourteen
pinned file hashes. The app was reinstalled and its wheel contents checked;
Python 3.12 worker syntax remains compatible with the isolated Lyrical runtime.
No OpenCV coverage row was added, broad suite repeated or robot/simulator operated.

ROS **CameraInfo conversion and per-acquisition registered RGB-D validation** now
reuse the existing camera model and ticket coordinator. Three additional blocks
support raw K/D or conservative rectified P intrinsics, ROI/binning, canonical
CameraInfo encoding and strict ticket/frame/image-size/integer-stamp checks.
Depth scale is explicit and the output is physical meters. Two new examples
cover a real T-LESS recorded acquisition and a disabled three-topic subscriber.
The recorded acquisition reports its missing ROS timestamp explicitly.
Verification passed **183 focused offline/editor/coordination checks** and **two
native DDS checks**, including staggered color/depth/CameraInfo arrivals through
the real coordinator into calibrated 3D points. All **18 installed Debug/Lean ROS
example runs** matched. Nine existing hand–eye tests and the ChArUco example also
passed on the current OpenCV 5 runtime: hand–eye uses the repo's Park-style NumPy
solver with Rodrigues, not an unavailable `cv2.calibrateHandEye` binding.
The separately authored FoundationPose file-review examples were integrated by
fast-forward and replayed without inference; their rejected evaluations remain
unchanged. No broad suite, simulator or robot operation was performed.

Optional **ROS 2 Lyrical / Fast DDS** now provides image, point-cloud and structured-data
readers, gated publishers, offline converters and registered RGB-D validation under
**Industrial integration → ROS 2**. A separate ROS Python worker keeps native
ROS extensions independent of the Python 3.14/OpenCV 5 GUI. Sources preserve
headers and acquire tickets only on accepted messages; bounded queues and
explicit QoS/timeout controls expose waiting and drop behavior. Ambiguous writes
hold until reset. Nineteen [public examples](<../examples/industrial integration/ros2_fastdds/README.md>)
include real VisA PCB/T-LESS RGB-D converter graphs and disabled live templates.
See [runtime setup](ros2.md) and [issue #20](https://github.com/votecoffee/OpenCVDataflowGUI/issues/20).
The next milestones are:

1. General out-of-order/multi-stream image matching and clock alignment;
   stereo-baseline reference handling and automatic tight rectified ROI estimation;
   extended cloud-field editing and
   validated remerging after point edits. Per-acquisition CameraInfo/RGB/depth
   association, explicit static CameraInfo reuse and PointCloud2 conversion/read/write
   and two-stream ordered timestamp pairing are implemented. Monocular
   nonidentity-R intensity rectification, raw ROI/binning and explicit output grids
   have their own image/frame block.
2. Integrate local run tokens with external capture/service envelopes, request maps,
   server/robot/scene/frame revisions and held-out timing checks. Strict stamped
   poses/TF and local run/reset guards are implemented; rosbag2 and source TF
   sample-age diagnostics remain open. Standard headers do not carry run identity.
3. GUI services/actions with identities, cancellation, uncertain-outcome handling
   and trajectory/scene review. The optional source-only
   [plan-only ROS package](../integrations/ros2/README.md) is integrated separately;
   it does not by itself add GUI action controls or execution authority.
4. Coordinated Gazebo/ros_gz/MoveIt camera/robot examples and measured image/cloud
   throughput. Shared simulation dependencies and jobs require owner coordination.
   Reuse ChArUco → PnP → hand–eye tools and generic MarkerArray data publication;
   keep result-to-marker adapters in the tool plugins. ROS owns scene/TF/camera
   publishers and SimpleTools owns target detection/estimation. Core ROS message
   blocks do not authorize motion. The separately packaged
   [bin-to-grid simulation app](<../examples/Simple Plugins/bin_picking/bin_to_grid/README.md>)
   includes explicit simulation-only actions and recorded native acceptance;
   hardware motion and eye-in-hand timing/calibration remain separate qualifications.

This is an industrial integration track; it adds no OpenCV coverage completion
and native localhost DDS tests do not establish simulator or robot acceptance.

The optional **SimpleITK** integration has its own
[medical imaging roadmap](simpleitk-roadmap.md) and
[tracking issue #19](https://github.com/votecoffee/OpenCVDataflowGUI/issues/19).
M1, M3 and M4 cover typed 2D/3D medical images and OpenCV interoperability,
native volumetric segmentation and measurements, and registration with
reusable ToolBlocks. Public labeled MRI projects are under
`examples/SimpleITK Tools`. M2 includes GDCM DICOM series acquisition,
finite paired-volume replay, bound metadata sidecars, physical point
conversion, linked volume review, bounded 3D MetaImage tile reads,
in-memory core assembly and 4D-to-3D time-frame selection. Its remaining
acquisition work covers additional streamable volume formats.
The medical checklist tracks its coverage independently.

Assistant application development now has two portable skills, a documentation
map and planning template, and a versioned JSON/Python saved-project API. The API
discovers block metadata, applies validated edit batches, protects known file
revisions, runs offline projects and exports review previews/HTML/XML. This is
saved-file co-work; it does not expose unsaved GUI drafts or a remote service.
See [assistant development](assistant-development.md). This application capability
does not add an OpenCV coverage completion.

The requested [scikit-image inspection expansion](scikit-image.md) adds the
44-property standard 2D regionprops catalog, custom collection metric filters
and sorts, Multi-Otsu, seven global and five local threshold methods. Two original
public examples cover measurements and 16-bit thresholding. These are separate
from the OpenCV coverage denominator; existing OpenCV counts do not change.
Validation: 90 focused tests passed, including native-property/threshold parity,
known geometry and material-band truth, collection interoperability, XML presets
and contained errors. Both public examples also passed installed CLI runs in
Debug and Lean profiles. No broad regression run was needed for this increment.

The [scikit-image roadmap](scikit-image-roadmap.md) tracks 101 requested tool
and dimension contracts across seven milestones. It records 100 available
and one to extend. Grayscale area and diameter filters reuse
source-bound component trees. Frangi, Meijering, Sato and hybrid Hessian
cover 2D ridge filtering. Farid gradients, Butterworth filtering and FFT
windows have a shared comparison example. Co-occurrence accepts distance
and angle sweeps. LoG, DoG and DoH detect 2D scale-space blobs, and LoG
and DoG also report centers on physical volume grids. Local peak selection
consumes Förstner and Kitchen–Rosenfeld corner maps. Signed Hessian
determinants cover exact 2D and 3D evaluation and a 2D box-filter mode.
Haar-like descriptors reuse feature layouts across same-size patches.
Dense scikit-image DAISY descriptors feed the existing radius matcher.
Phase cross-correlation covers masked and subpixel translation. The
rotation/scale workflow can sample spectra with scikit-image log-polar warp.
TV-L1 and iterative Lucas–Kanade emit image and calibrated volume flow.
The volume path includes morphology, skeletonization, connected labels,
region measurements, and surface area on calibrated meshes. Explicit
phase-unwrapping seed control awaits qualification on a released backend
with the updated RNG handling. Volume work shares physical-grid and sample
data contracts with the SimpleITK track.

The [optional vision backend roadmap](optional-vision-backends-roadmap.md)
tracks 21 entries spanning recognition, model execution, imaging formats,
acquisition, geometry, calibration, diagnostics, and kernel acceleration.
Shapely covers planar geometry, thermal-parser covers radiometric images, and
Astropy covers FITS imaging. Each entry identifies the checks needed to qualify
the backend.

Work through older [LearnOpenCV tutorials](https://github.com/spmallick/learnopencv)
that teach reusable OpenCV workflows. Build and run a graph for each selected
topic. Use a known result or a before-and-after measurement to verify it. Add a
reusable block when the workflow exposes a gap. Defer framework-specific
training and workflows that depend primarily on tools outside OpenCV.

Use original or clearly licensed fixtures and credit each tutorial. Keep study
projects under the ignored `examples/private/learnopencv` collection while
upstream reuse permission is unclear. Publish independently authored tool
implementations and tests.

The local study index at `examples/private/learnopencv/README.md` now covers
centroid measurement, convex hulls, Hu shape matching, Hough line and circle
detection, masked inpainting, QR label rectification, temporal median background
estimation, checkerboard lens calibration, ArUco fixture rectification, camera
projection, lens distortion, epipolar correspondence review, and metric stereo
depth, optical flow through occlusion, contour retrieval, masked Otsu, and
tolerant edge-map comparison. A linear filtering study compares smoothing,
sharpening, and the polarity of correlation and convolution at slot edges.
The studies check known geometry, decisions, decoded text, or reconstruction
error against original synthetic references. An adaptive foreground study
compares GSoC and LSBP after learning an empty conveyor fixture. A resize
study checks letterbox padding, source-coordinate round trips, and the
effect of interpolation on categorical masks. A rotation and translation
study compares clipped and fitted canvases and follows a region through the
combined warp. An annotation study draws named geometry and a measurement-driven
label over a resized inspection image and compares two layer selections.
A GrabCut study uses editable seed masks to isolate a label from a similar
background patch and checks both segmentation branches against a known outline.
The follow-up finds the label corners and rectifies the original image
against a known destination size and a held-out landmark. A two-view
study compares automatic edge-based sizing with a fixed inspection grid.
The BRISQUE study compares sharp, blurred, and compressed captures of the
same surface with the OpenCV sample model. A frame hashing study
compares an exact repeat and a resampled repeat with a changed fixture.
An HDR study compares Debevec and Robertson against a synthetic radiance
reference and an assumed-linear baseline. A focus study compares regional
and whole-frame sharpness when a part blurs against a sharp fixture.
A local threshold study scores four neighborhood formulas and Gaussian
adaptive thresholding against a known mark mask under uneven illumination.
Superpixel studies compare boundary recall across SLICO region sizes and
across SLICO, LSC, and SEEDS at similar output region counts. A label
measurement study checks the area and centroid of segmented coating regions.
The follow-up converts the retained label back to its exact mask and counts
the two disconnected marks. A texture study compares local binary pattern
histograms for an unchanged surface under different brightness and a worn surface. A
co-occurrence study detects a rotated brushed pattern with the same intensity histogram.
A ridge study checks dark and bright crack-like marks on a synthetic surface. A
multiscale follow-up measures how a single-scale filter misses wider marks. A
mask clearance study distinguishes missing material from a narrow section
along a nominal bead centerline. A path continuity study distinguishes short,
scattered defects from a long gap, including across a closed path's start. A
path strip study straightens a curved bead and measures foreground width
across the remapped strip. A follow-up checks width tolerance, missing material,
and clipped edges with distinct ticket reasons. A source review study projects
the strip-width annotations back onto the original curved bead. A defect
report groups adjacent failed columns by type and estimates their length.
A recipe study applies per-kind count and length limits to the complete report.
A calibrated follow-up rectifies a perspective view and applies millimeter limits.
A held-out fiducial check gates the calibrated inspection if the camera shifts.
A fit study uses disjoint ArUco IDs for estimating and verifying a planar mapping.
A part study checks physical rectangle dimensions and orientation after rectification.
A spacing study measures two detected centers on the original camera image.
A bore study checks ellipse diameters, axis difference and fit error in millimeters.
A planar mosaic study solves four point pairs and reconstructs an independent
16-bit inspection plane exactly, with a separate no-overlap failure project.
A camera-jitter study checks a twelve-frame centered path smoother against
known translations and an independent landmark, preserves coverage masks and
replays every original filename ticket. Both add attributed local examples using
existing tools; they do not increase completed function coverage.
A HOG/SVM study now trains, saves and reloads a native three-class model before
classifying disjoint printed-digit images. Its new reusable C-SVC blocks preserve
class mappings and descriptor contracts; a same-length preprocessing mismatch
withholds predictions. This closes S2-20 without claiming general OCR accuracy.

## Vision tool priorities

The [image, video and point-cloud coverage checklist](vision-coverage-checklist.md) defines
the implementation scope and completion counts for stages 1–4. It assigns a
stable ID to each capability and records its APIs, shipped evidence or exit
check, and status. Tiled mosaics now render bounded windows from registered
layouts. Continuous centered stabilization now runs across long streams with
bounded look-ahead. Line-pair metrology now covers corners, angles and gaps.
Slanted-edge sharpness now provides selected ESF/SFR reports and explicit limits.
Aligned image comparison now covers selected ECC/normalized correlation and
constant-region policy. Signed Laplacian bands now support odd-size reconstruction
and multiscale edits. Floating TIFF and Radiance HDR round trips are qualified;
S1-125 remains partial until native EXR runs on a capable build.
Coverage-aware mask resizing (S1-118) now qualifies explicit pixel-cell area,
thresholds and provenance alongside the existing resize and transformed-region
tools. Differential exposure comparison (S1-116) now adds robust paired models,
raw/adjusted defect residuals and coverage qualification. Multiband composition
(S1-117) now covers high-depth masks and bounded, phase-aligned tile rendering.
[Large-radius stack smoothing](<../examples/opencv tools/stack_blur/README.md>)
(S1-159) now has bounded independent kernels, selected writes, high-depth-safe
float32 work and original-depth output. Five projects cover Gaussian comparison,
selection, uint16 processing, unsafe native rejection and explicit clamping.
Independent triangular references and matched-variance Gaussian measurements
record noise, edge position/width and local native-call time. The 127x127 fixture
reduces flat-area RMS error from 18.044 to 0.171 DN while broadening its edge to
70.71 pixels; it is not an edge-preserving filter. Native integer artifacts on
this build are guarded rather than emitted as valid results.
[Animated image codecs](<../examples/opencv tools/animation_codecs/README.md>)
(S1-111) now qualify APNG/GIF/WebP file and buffer paths, per-frame timing and
contexts, explicit GIF quantization, protected output and native readback checks.
Six original projects cover exact storage, per-frame inspection, file output
and an intentional timing failure. Targeted checks cover pixels, alpha, logical
color order, provenance, limits, enums, XML and contained failures. Both installed
CLI profiles reproduce all six expected outcomes. AVIF and native RGB APNG
posters remain unqualified; those inputs fail clearly. This adds batch codec
processing; GUI playback pacing remains separate.
[Native QR label generation](<../examples/opencv tools/qr_encoding/README.md>)
(S1-112) now exposes all native encoder controls, with checked text modes,
UTF-8/Shift-JIS handling, explicit quiet zones, integer module scaling and bounded
contact sheets/FlowGroup outputs. Generated grids retain source tickets without
reusing camera coordinates. Four original projects cover ordinary/Unicode native
readback, grouped structured-append generation and an intentional capacity failure.
Validation: 57 targeted checks including existing code readers; native matrices,
independent rendering, optional ZXing Kanji recovery, XML and graphics-off are
covered. Installed Debug/Lean CLI checks exercise all four projects. Structured
generation does not close S1-162 recovery or qualify print grading. The completed
offscreen checkpoint is recorded under [Validation cadence](#validation-cadence).
[Image metadata round trips](<../examples/opencv tools/metadata_roundtrip/README.md>)
(S1-07) now preserve bounded EXIF/XMP/ICC/CICP packets through qualified PNG
and JPEG buffer/file APIs. Existing encoder, decoder, file source and writer
gain optional metadata ports; a fresh-metadata tool creates common tags with
orientation dropdowns. Canonical chunk contents survive native readback before
buffers or files are published. Existing files remain protected. All eight
orientation transforms preserve source coordinate/ticket semantics; raw chunks
after orientation are read-only and a fresh-metadata project verifies one rotation.
Validation: 80 targeted checks passed; two existing native EXR checks remain
skipped on this build. Four original public projects run through installed
Debug/Lean CLI checks, including intentional unsupported JPEG CICP. RGBA16
pixels, native file/buffer parity, repeated XMP framing, ICC compatibility,
bounded/invalid data, XML presets and contained failures are qualified.
Opaque camera tags are not generally rewritten after processing.
[Variational flow refinement](<../examples/opencv tools/flow_refinement/README.md>)
(S1-109) now provides a paired-image block with all seven native controls and an
explicit copied A-to-B seed. A (+2,+1)-pixel translation checks endpoint error
against independent truth and checks residual reduction on common support.
Selections restrict output writes/statistics while the native energy uses the
full frame. Trusted source/donor masks, border exclusions and optional residual
and supported-fraction gates expose invalid sampling; failed quality gates
withhold the field while preserving diagnostics. Source ticket/grid/pyramid
ownership and both pair identities feed the existing forward-warp block.
Validation: 49 targeted checks, including nine existing dense-flow consistency
regressions, and installed Debug/Lean runs of all three projects. Native solver
failures and invalid fields are contained. This single-scale baseline needs a
suitable seed and does not qualify visibility or captured-scene accuracy.
[Color-distribution region tracking](<../examples/opencv tools/color_region_tracking/README.md>)
(S1-108) now exposes MeanShift/CamShift with explicit shape/box teaching,
hue/HS histogram controls, native termination and qualified color/work-area support.
Translation and growing-ellipse references check independent centers and scale;
loss withholds primary events and expiry requires explicit reseeding. Accepted
updates alone can learn. Stream/context memory is bounded and copyable, with
current-ticket geometry, optional histogram export and explicit axial ambiguity.
CamShift sizes measure color mass, not physical part dimensions or identity.
Validation: 45 focused checks, 60 existing sequence/ticket regressions and installed
Debug/Lean runs of all three projects. A shared state correction keeps explicitly
failed blocks red when their primary outputs are withheld; successful warmup stays
waiting. No broad regression suite was repeated.
[Dense-flow warping](<../examples/opencv tools/dense_flow_warp/README.md>) (S1-95)
now distinguishes pull and forward fields, bounds inverse iterations/residuals,
and returns invalid, uncovered and reverse-disagreement evidence separately.
An original RGB16 translation has 11,439 exact donor pixels; a companion injects
20 invalid and 216 inconsistent vectors, and a coverage-gate project withholds
the image intentionally. Source acquisition tickets remain primary while an
explicit target or known pull grid supplies output coordinates/pyramid metadata.
Donor maps reuse the generic Remap block. Existing Farneback flow, strict .flo
loading, interpolation/border controls, source selections and graphics-off are
qualified. Global invertibility and physical occlusion are not established.
Validation: 47 focused checks and installed Debug/Lean runs of all three projects;
no broad regression suite was repeated.
[Masked color editing](<../examples/opencv tools/masked_color_change/README.md>)
(S1-89) now exposes all three native gradient multipliers. An independent
colored-step reference checks interior BGR values and unchanged boundaries;
unselected samples, alpha, image grids and ticket payloads remain intact.
[Contrast-preserving decolorization](<../examples/opencv tools/contrast_preserving_gray/README.md>)
(S1-90) now exposes native grayscale and color-boost images alongside the
ordinary baseline. Controlled equal-gray patches separate by 77 DN with full-image
fitting context; selected writes preserve the defined backgrounds. A native
two-color-only collapse fails explicitly and withholds processed images.
These are content-dependent appearance edits, not colorimetric calibration.
Validation: 78 focused checks and installed Debug/Lean replay of all three
projects cover native parity, independent color/contrast references, alpha/order,
selection holes and frames, no-ops, failed mapping containment, graphics-off and XML.
No broad suite was repeated.
[Masked photo correction](<../examples/opencv tools/masked_photo_correction/README.md>)
(S1-88) now exposes native illumination and texture controls, intersected
mask/region selection, gradient/change maps and source ticket/frame ownership.
An original surface reduces broad variation and weak texture while retaining
the known boundary position. Its report and tests make the accompanying
contrast loss explicit. Unselected samples and straight alpha remain exact;
thin/empty selections are no-ops, and unsupported depth, grids and allocations
are rejected before the native solve. The supported contract is uint8 color,
not radiometric calibration or clipped-glare recovery.
Validation: 49 focused checks and installed Debug/Lean runs passed, including
independent surface measurements, native parity, XML controls and graphics-off.
No broad suite was repeated.
[Lateral chromatic correction](chromatic-aberration.md) (S1-146) now applies
loaded or explicitly defined camera/lens polynomials with conservative support,
depth/order/alpha retention and green-grid ticket/frame ownership. An original
16-bit RGB fixture verifies exact supported pixels and a failed support gate;
real-lens coefficient fitting remains a captured-calibration step. Validation
includes 110 focused checks and installed Debug/Lean runs of both successful
graphs and an expected support-limit failure. No broad suite was repeated.
Reference-guided hard
shadows (S1-145) now use qualified regional gains, preserve defect samples and
expose masks and failure evidence. An original clear/cast-shadow replay restores
independent 16-bit RGB pixels exactly; inconsistent attenuation withholds the
corrected image. The model assumes aligned, neutral, region-constant attenuation.
Unicode annotations
(S1-144) now use FreeType coverage on the original image sample depth, preserve
alpha and frame/ticket ownership, and support configurable project fonts. An
original public replay qualifies Latin, Greek and Cyrillic in Debug and Lean;
complex scripts require an appropriate font and Raqm-capable Pillow build.
Two-region contrast
(S1-143) now measures explicit signal/background statistics and ratios, preserves
numeric scale and channel semantics, and distinguishes invalid evidence from
limit failures. Original color examples verify expected strong/weak outcomes.
Controlled distortion
fixtures (S1-142) now provide independent donor probes, seeded geometric stress,
conservative support and typed reusable maps. Native float64 cubic boundary
corruption is guarded; fixed-map sampling is qualified with explicit quantization.
Foreground component debounce
(S1-141) now confirms sustained moving masks through mutually unique spatial/area
gates, restarts ambiguous or missing observations, and retains bounded current-frame
state. Independent replay masks verify transient suppression and reconfirmation.
Controlled video encoder qualification (S1-140) now verifies six finalized lossless/lossy
streams, reports actual backends and guards known OpenCV MJPEG grayscale and
fractional-rate failures. Log-polar similarity
registration (S1-139) now verifies rotation/scale/translation in image space,
rejects distinct near-equal poses and preserves original source/target contexts.
Focus stacking (S1-138) now
provides hard/weighted fusion, original level indices, captured-neighborhood
coverage and explicit ambiguity fallback, with independently checked upstream
registration examples. Stack-built flat-field
references (S1-137) now cover bright/dark mean and median estimates, usable-pixel
and noise qualification, raw floating reference units and independent held-out
correction. Binary mask comparison
(S1-136) now measures directed boundary distances and missing/extra area,
with explicit tolerance, selection, empty-set and current-grid contracts.
Phase/magnitude reconstruction
(S1-135) now covers signed grayscale/color images, row/2D transforms, explicit
phase floors and normalization, source windows and zero-phase coordinate grids.
Geometric circle/arc fitting
(S1-134) now reports stable radial consensus, ordered angular extent and
conditional uncertainty, with explicit short-arc and conditioning gates.
Contour rasterization (S1-133)
now preserves selected holes/islands, unions independent roots and validates
source grids against exact pixel references. Source-over alpha
composition (S1-132) now handles straight/premultiplied association, color/depth
conversion, selections and transparent-boundary validation. Intensity-weighted moments
(S1-131) now compare centers/covariance against geometric support and export
frame-aware poses, with independent center/axis validity. Paired-frame
interpolation (S1-130) now validates motion support against independent image
truth and carries explicit media time and source lineage. Structure tensors
(S1-129) now expose selected eigenvalue, coherence and orientation maps with
explicit validity and verified ambiguity handling. Affine SIFT/ORB
(S1-128) now preserve source-space support geometry and verify tilted-view
correspondences against independent truth. Lossless PNG/JP2
(S1-126) preserve exact uint16 samples, while MIPI RAW10/12 (S1-127)
now decode padded frames and retain Bayer phase through integer geometry.
The checklist separates independently testable functions and links each capability to the [OpenCV scope map](opencv-scope-map.md).
Its subgroup audit records which inspection workflows need a different build or
a tested fallback. Point clouds include imported scans and reconstructed surfaces.
The [native point-cloud API crosswalk](opencv-scope-map.md#native-point-cloud-api-crosswalk)
groups exposed APIs and C++-only routines by their graph contracts. The
[native imaging, calibration and video API crosswalk](opencv-scope-map.md#native-imaging-calibration-and-video-api-crosswalk)
adds named entry points for codecs, photo, video I/O, tracking, calibration and
stereo. The [raster, feature, detection and camera geometry crosswalk](opencv-scope-map.md#native-raster-feature-detection-and-camera-geometry-api-crosswalk)
maps another 254 native names to graph workflows. The
[DNN and stitching crosswalk](opencv-scope-map.md#native-dnn-and-stitching-api-crosswalk)
maps 151 more. The [core and contrib crosswalk](opencv-scope-map.md#native-core-and-selected-contrib-api-crosswalk)
covers image arithmetic, extended filtering and features, flow, image quality,
stereo, structured light and RGB-D. The
[reconstruction, registration and stabilization crosswalk](opencv-scope-map.md#native-reconstruction-registration-and-stabilization-api-crosswalk)
covers five further contrib families. The
[recognition and restoration crosswalk](opencv-scope-map.md#native-ocr-shape-hashing-foreground-saliency-and-super-resolution-crosswalk)
covers OCR, shape, hashing, foreground, saliency and both super-resolution
modules. The [image ML, tracking, detection and restoration crosswalk](opencv-scope-map.md#native-image-ml-tracking-detection-and-restoration-crosswalk)
adds classical image learning, contrib tracking and detectors, and additional
restoration tools. The [color calibration and profile crosswalk](opencv-scope-map.md#native-color-calibration-and-image-profile-resampling-crosswalk)
covers camera color profiles and image-derived sample grids. The
[metrology and residual API review](opencv-scope-map.md#inspection-metrology-and-residual-image-api-review)
links remaining image API variants and adds line-pair, spatial-axis and
calibration-evidence workflows. The [camera model compatibility audit](opencv-scope-map.md#camera-model-compatibility-audit)
records wide-angle object pose and independently calibrated relative pose as
extensions of the shipped pinhole paths, and lists the multiview triangulation checks.
Use the checklist as the implementation baseline and add scope for independently
testable inspection workflows.

| Order | Milestone | Next work | Exit criteria |
| --- | --- | --- | --- |
| 1 | [OpenCV core and baseline 2D](https://github.com/votecoffee/OpenCVDataflowGUI/issues/17) | **175/175 complete (100%)**. Native LK pyramids are available through an optional bridge (S1-155). OpenEXR and floating-point TIFF have cross-reader qualification (S1-125). Shared runtime, acquisition and measurement follow-ups continue in their own milestones. The completed checkpoint passed 9,429 tests. The latest checkpoint closed the targeted cycle through S3-27. The S3-82 checkpoint passed 947 tests and reproduced four pre-existing failures. | Common inspection workflows run headlessly with examples and validated parameter, pixel-depth, selection and coordinate contracts. Use the binding inventory to evaluate candidate APIs. |
| 2 | [ML and DNN](https://github.com/votecoffee/OpenCVDataflowGUI/issues/15) | **62/62 complete (100%)** within the tracked checklist. The final item qualifies trained MIT SuperPoint v6 extraction and planar LightGlue matching on controlled CPU examples. | Versioned model and preprocessing fixtures reproduce CPU results. Measure accelerator support on each backend used. |
| 3 | 3D and calibrated geometry | **131/131 complete (100.0%)**. Independently calibrated relative pose (S3-131), wide-angle object pose (S3-130), native XYZ line fitting (S3-129), calibrated measurement uncertainty (S3-128), calibration capture coverage and parameter stability (S3-127), random-pattern calibration targets (S3-126), Bundler sparse reconstruction import (S3-125), metric omnidirectional stereo (S3-124), fixed-view deforming depth tracking (S3-123), binary stereo cost diagnostics (S3-122), external stereo disparity filtering (S3-121), partial ArUco board recovery (S3-120), custom ArUco dictionary qualification (S3-119), planar camera motion from image pairs (S3-118), camera projection matrix inspection (S3-117), projector pattern inverse rectification (S3-116), point-cloud cylinder and bore measurement (S3-115), three-camera collinear rectification (S3-114), registration of non-overlapping camera views (S3-113), calibrated scanner range images (S3-112), reproducible perturbed cloud fixtures (S3-111), marker-aware and oversized checkerboards (S3-110), refined calibration-target geometry (S3-109), bounded mesh simplification (S3-108), triangle mesh validity and measurement (S3-107), datum-relative surface measurement (S3-106), virtual point-cloud sections (S3-105), recorded point-cloud replay (S3-104), tiled PLY radius filtering (S3-103), registered camera texture baking (S3-102), metric matched transforms (S3-101), organized multi-plane detection (S3-100), per-point inspection attributes (S3-99), oriented cloud extents and pose (S3-98), organized depth mesh (S3-97), organized PCD interchange (S3-96), bounded HashTSDF growth (S3-95), independently posed TSDF raycasting (S3-94), colored TSDF fusion (S3-93), registered scan merge (S3-92), PPF hypothesis refinement and ranking (S3-91), ICP registration diagnostics (S3-90), scan-to-mesh inspection (S3-89), cloud-to-cloud dimensional comparison (S3-88), calibrated mesh projection (S3-87), triangle mesh interchange (S3-86), OBJ point-cloud interchange (S3-85), local normal and curvature quality (S3-84), robust plane and sphere fitting (S3-83), normal-based cloud region growing (S3-82), Euclidean cloud clustering (S3-81), radius and statistical cloud outlier rejection (S3-80), representative-point voxel sampling (S3-79), random and farthest-point cloud sampling (S3-78), point-cloud octree queries (S3-77), registered RGB-D pose warping (S3-76), metric depth encoding (S3-75), sparse pixel-to-point backprojection (S3-74), time-of-flight depth cleanup (S3-73), quasi-dense stereo correspondence (S3-72), depth-fusion trajectory estimation (S3-71), coded target rig calibration (S3-70), RGB-D template pose (S3-69), metric silhouette pose tracking (S3-68), measured-fringe phase unwrapping (S3-67), stereo depth consistency across baselines (S3-66), metric scene-scale recovery (S3-65), calibrated depth silhouette measurement (S3-64), stereo exposure and color consistency (S3-63), synchronized recorded RGB-D (S3-62), binary stereo correspondence (S3-61), local cloud feature registration (S3-58), depth component measurement (S3-57), registered depth fusion (S3-56), depth-backed region reprojection (S3-55), multi-camera rig calibration (S3-54), camera depth evaluation (S3-53), stereo disparity evaluation (S3-48), disparity speckle removal (S3-47), stereo disparity search and support (S3-46), stereo calibration residuals (S3-45), uncalibrated stereo rectification (S3-44), epipolar match refinement (S3-43), planar pose hypotheses (S3-42), planar fiducial target generation (S3-37), sparse multi-view reconstruction (S3-33), fixed-camera and joint robot-world calibration (S3-32), camera/projector reconstruction (S3-30), phase-shift structured light (S3-29), fused-depth mesh extraction (S3-27), cloud projection and visibility (S3-24 and S3-52), support-plane separation (S3-23), depth cleanup (S3-19), wide-angle stereo (S3-14), the two single-camera fits (S3-04 and S3-05) and profile revisions (S3-08) are qualified on synthetic controls. Continue offline hand-eye work in [milestone 2](https://github.com/votecoffee/OpenCVDataflowGUI/milestone/2). Extend stereo and prioritize cloud interoperability, cleanup, segmentation, comparison, mesh output and bounded reconstruction in [milestone 6](https://github.com/votecoffee/OpenCVDataflowGUI/milestone/6). | Held-out targets meet declared geometric tolerances. Recorded sequences demonstrate frame, unit and memory bounds. Live robot pose exchange follows offline geometry and acquisition timestamp validation. |
| 4 | Contrib expansion | **102/102 complete (100%)**. Gradient-based image quality (S4-08), color and radial perceptual hashes (S4-10), gray-world white balance (S4-12), fast global smoothing (S4-13), joint bilateral filtering (S4-14), rolling guidance filtering (S4-15), extended inpainting (S4-16), DCT denoising (S4-17), fast line detection (S4-18), compact binary descriptors (S4-19), DAISY (S4-20), Dual TV-L1 (S4-22), DeepFlow (S4-23), Dense RLOF (S4-24), WeChat QR (S4-25), adaptive manifold filtering (S4-37), weighted median filtering (S4-38), anisotropic diffusion (S4-39), contour ellipse detection (S4-42), the Fast Hough line transform (S4-43), structured edge detection (S4-44), EdgeBoxes proposals (S4-45), line feature descriptors and matching (S4-46), grid motion filtering (S4-47), additional binary patch descriptors (S4-48), scale-aware interest points (S4-49), shape context contour comparison (S4-50), Hausdorff contour distance (S4-51), thin-plate spline registration (S4-52), static saliency maps (S4-53), motion saliency (S4-54), motion history and time surfaces (S4-55), adaptive foreground models (S4-56), sparse-to-dense flow interpolation (S4-57), PCAFlow and SimpleFlow (S4-58), edge-aware interpolation of image matches (S4-59), closed-form trimap matting (S4-60), Retina contrast and motion (S4-61), BM3D denoising (S4-62), Durand HDR tone mapping (S4-63), local histogram texture smoothing (S4-64), percentile white balance (S4-65), learned white balance (S4-66), native text component detection (S4-67), Tesseract OCR (S4-68), Pei–Lin shape normalization (S4-69), fuzzy restoration (S4-70), hierarchical segmentation (S4-71), multiscale image registration (S4-72), low-light enhancement (S4-73), boosted descriptors (S4-74), local texture descriptors (S4-75), synthetic background sequences (S4-76), robust correspondence interpolation (S4-77), variance-adaptive smoothing (S4-78), Edge Drawing (S4-79), tree-based Morse regions (S4-80), classical multi-frame super-resolution (S4-81), Fourier contour alignment (S4-82), run-length binary morphology (S4-83), sparse RLOF tracking (S4-84), joint color template correlation (S4-85), multiscale local-contrast edges (S4-86), angular projection profiles (S4-87), bilateral texture smoothing (S4-88), scan-based superpixels (S4-89), spatial texture covariance (S4-90), PCT texture signatures and SQFD (S4-91), LOGOS visual-word verification (S4-92), stroke-width text detection (S4-93), native HMM OCR (S4-94), appearance-assisted contour matching (S4-95), saved image hash catalogs (S4-96), BING objectness proposals (S4-97), fast Retina tone mapping (S4-98), registration from matched lines (S4-99), masked fuzzy restoration (S4-100), measured color reference spaces (S4-101), and independent color profile verification (S4-102) are complete. The fast bilateral solver (S4-36) is qualified on Eigen-enabled OpenCV and ships with SciPy for standard wheels. L0 image smoothing (S4-40) is qualified with OpenCV cosine transforms and SciPy. Extended gradients (S4-41) ship native Deriche and qualified Paillou with either SciPy or the optional OpenCV bridge. Select extra-module tools by workflow value, starting with segmentation, texture, restoration and specialized feature or motion methods from the [coverage backlog](opencv-coverage.md). | Each selected tool has a qualified Python path on a supported build and ships with a CPU fixture, example and documented limits. |
| 5 | Application-specific ToolBlocks | Package reusable tray orientation, conveyor pick selection, depth-assisted bin picking, surface and bead inspection, OCR/code grading, color checks and robot-frame measurements. | Each package has documented ports and calibration assumptions, known-good and known-bad validation sets, and repeatable ticket verdicts and reasons. Hardware-dependent acceptance is tracked separately. |

The optional Simple3DMeasure 0.1.0.dev2 plugin supplies observed line fitting,
angle, separation, probe distance and span measurements, with
[generated and recorded section examples](<../examples/Simple Plugins/3d_measure/dev/lines/README.md>).
S3-129 qualifies native XYZ `fitLine` with selectable losses and retained-point
identity. The Simple3DMeasure recorded sections use supplied fixture poses, with
automatic edge detection and independent dimensional accuracy tracked separately.

Stage 1 is in progress. Cosine and Fourier transforms, inverse reconstruction,
radial Fourier filtering, custom spectrum masks, complex spectrum products, Fourier correlation,
per-channel intensity LUTs, local and tilted window statistics,
unary intensity transforms, binary image arithmetic, pixel comparison, and
nonzero pixel coordinates are available alongside intensity profiles and
selected image summary statistics. Feature covariance fitting and Mahalanobis
scoring cover joint variation and numeric outlier checks. Principal component
fitting, projection, and reconstruction are available for numeric tables.
Singular value decomposition exposes the spectrum, vector bases, and low-rank
approximations of numeric tables. Real eigendecomposition exposes square-matrix
eigenpairs and checks their residuals.
Image validity checks locate nonfinite and out-of-range samples and emit masks
for downstream measurement. NaN and infinity can be replaced by channel with
configured values inside a mask or region.
Image joins build horizontal or vertical comparison views with per-panel
coordinates and source frames. Image tiling builds repeatable inspection
fixtures from a single reference.
Masked patch placement copies pixels into a canvas and reports the affected
area and coordinate mapping.
Subpixel cropping samples around a fractional match or pose origin with
a patch-to-source transform and a border coverage mask.
Point-set Hough detection reports line votes and support spans from sparse
image coordinates. Raster Hough detection reports the strongest polar lines
and support spans from binary or intensity-weighted edge maps.
Line collection clipping measures visible spans inside rectangular inspection
windows and retains source IDs for downstream sorting and drawing.
Hough circle detection emits fitted radii and native strengths for collection
filtering, ranking, and filled disk masks.
Fitted ellipse and enclosing-circle selections follow measured geometry for
interior and perimeter inspections.
Fixed-side convex contour approximation reports the polygon and area added
over the source hull, including when a configured budget stops reduction early.
Polar image warping straightens circular inspection features and can rewrap
an intact polar grid to its original Cartesian frame.
Iterative phase correlation estimates fractional-pixel motion between two
images and supplies an inverse translation for alignment.
Matched-feature registration estimates translation with outlier rejection,
per-pair residuals and configurable inlier acceptance.
Fixed-point coordinate maps reduce map storage for reusable remapping and
carry the lens correction frame through the packed path.
Checkerboard capture checks measure edge width and exposure before
forwarding accepted calibration images.
Scaled absolute conversion maps signed responses to an 8-bit magnitude image
for display and thresholding.
Channel routing assembles selected channels from one or two images without
changing their sample values.
Weight-map blending combines aligned images with a separate contribution at
each pixel.
Scalar colorization turns distance, response and depth maps into display
images with reusable palette and range controls.
Image transposition swaps axes without interpolation and tracks the
coordinate transform through crops and pyramids.
Labeled distance transforms divide an image into zones by its nearest seeds.
Pixel comparisons and ranges turn signed segmentation labels into masks.
Image norms measure signal magnitude and absolute or relative reference differences
over selected pixels. Seeded synthetic images and additive noise provide
repeatable fixtures across serial and parallel branches. Matrix structure tools
construct scaled identities and custom diagonals, complete symmetric matrices,
and report diagonals and traces.
[Stitch overlapping views](<../examples/opencv tools/stitch_image_pair/README.md>)
builds a registered two-view mosaic and emits coverage and source mappings.
[Choose a content-aware seam](<../examples/opencv tools/stitch_seam/README.md>)
demonstrates graph-cut selection of individual source samples in an overlap,
with a bounded seam work grid for larger overlaps.
[Stitch an ordered inspection scan](<../examples/opencv tools/stitch_scan_sequence/README.md>)
automatically registers adjacent views and checks the fit and coverage of each join.
[Tiled inspection mosaics](<../examples/opencv tools/tiled_scan_mosaic/README.md>)
separate registration from rendering, accept up to 64 bounded source views, and
produce selected windows with coverage and source-coordinate metadata.
[Close the loop on an inspection scan](<../examples/opencv tools/stitch_scan_loop/README.md>)
demonstrates bounded drift correction when the last view overlaps the first.
[Correct exposure in an inspection scan](<../examples/opencv tools/stitch_scan_exposure/README.md>)
demonstrates overlap-based exposure correction and feathering on 16-bit tiles.
DIS optical flow adds a dense motion estimator with native preset and patch
controls, masked outputs, and an offline PCB replay.
[Camera motion stabilization](<../examples/opencv tools/camera_stabilization/README.md>)
corrects translation or similarity jitter with bounded sequence memory,
coverage, and a measured synthetic replay.
[Recorded camera stabilization](<../examples/opencv tools/recorded_camera_stabilization/README.md>)
measures before and after over the same covered pixels and verifies
recovery after a coverage rejection.
[Check stabilization on a second plane](<../examples/opencv tools/stabilization_validation/README.md>)
tracks an independent area from the anchor and rejects accumulated drift.
[Check stabilization on recorded depth variation](<../examples/opencv tools/recorded_stabilization_validation/README.md>)
verifies rejection and recovery on depth-separated patches of a recorded scene.
[Smooth a recorded camera path](<../examples/opencv tools/offline_camera_stabilization/README.md>)
uses centered look-ahead within finite segments and preserves frame tickets.
[Continuous centered stabilization](<../examples/opencv tools/continuous_camera_stabilization/README.md>)
extends the same smoothing to a bounded rolling window, retains each frame's
ticket and timestamp, and flushes the remaining tail when playback ends.
The [coverage backlog](opencv-coverage.md) tracks the remaining inspection
workflows. Specialized array formats and additional matrix utilities are
deferred until a concrete workflow needs them.

## Structured-light example candidates

The [example dataset catalog](example-datasets.md#rgb-d-calibration-and-point-clouds)
tracks the physical and simulated capture sets for these workflows, including
Accurate Structured Light Scanning Simulation and 3DLF-Scan.

- **Structured-light APIs and toolkits.** Use OpenCV's Gray-code and sinusoidal
  pattern references to guide generation and decoding examples. Use SLStudio
  as a reference for synchronized camera/projector capture, and SLTK for
  calibration and point-cloud processing. [OpenCV Structured Light API](https://docs.opencv.org/4.13.0/d1/d90/group__structured__light.html) ·
  [SLStudio](https://github.com/jakobwilm/slstudio) · [SLTK](https://github.com/jhdewitt/sltk)

Build on the existing Gray-code workflow and use the
[example data policy](../examples/README.md#image-policy) when preparing fixtures.
[Current 3D workflows](vision-3d.md#motion-fusion-and-structured-light)

## Implemented prototype

- Node canvas, typed connections, configurable port visibility, inspector and previews.
- Single and continuous execution, worker-thread scheduling, save/load, trusted plugins.
- Plugin-owned inspector dialogs with validated drafts and frame-aware image snapshots.
- Opt-in modeless plugin dialogs for capturing outputs across graph runs.
- Plugin output subscriptions for preview and capture tools.
- Plugin input captures that follow graph wires and preserve processed-image provenance.
- Single-call plugin captures of retained image, cloud and data inputs from one completed execution.
- Paired selected input/output plugin captures from one completed execution, including private payloads and explicit retention guards.
- Separate modeless read-only plugin review popups in Results, without training or draft staging.
- Reusable image and pyramid-level picker for plugin dialogs.
- Acquisition, basic processing, contour inspection, image and structured result sinks.
- Reusable nested ToolBlocks, public-terminal mapping, editor navigation and JSON definitions.
- Toolbox tree grouped by block type and subtype; monochrome and per-channel histograms.
- Grid-derived planar mapping, lens calibration/undistortion, white/color balance and profile files.
- Typed depth planes, depth-file input, RGB-D pairing and sampling with physical units.
- OpenCV 5 camera/pose geometry, stereo, RGB-D registration and organized normals,
  typed point clouds, PLY/PCD files, CPU viewer, ICP/PPF, ArUco and Gray-code tools.
- Two-frame RGB-D odometry and bounded posed TSDF fusion using OpenCV 5 ptcloud.
  See [3D workflows](vision-3d.md) for tested scope and build limits.
- Base OpenCV conversion, geometry, filters, segmentation, morphology, image math and gradients.
- Component measurements, template matching, portable sample jobs and a headless repeat/report runner.
- Additional contrast/channel/mask tools, corners, Hough lines/circles and distance transform.
- Affine/perspective geometry, pyramids/filtering, FAST/ORB descriptors, matching and image registration.
- Explicit enum dropdowns and expanded algorithm controls, plus a generated parameter reference.
- Separable/box filtering, corner response/refinement, phase correlation, affine estimation, remap and polar fields.
- Circle/rectangle/polygon regions, shared mask selection, selected processing and result filtering.
- Interactive region drawing, resize/move handles, polygon vertex editing and captured-frame previews.
- Nested region union/intersection/difference/XOR/inversion and selected-area/coverage measurements.
- Affine/projective region transforms, image-geometry direction/size checks and transformed inspection jobs.
- Optional port payloads, image/root coordinate provenance, bundled Gaussian pyramids and per-input level selection.
- Three/four-channel split/merge, channel extraction/replacement and explicit pyramid up/down tools.
- Blob/contour/Hough/LSD collections, geometric and Hu descriptors, range/region filtering, stable sorting and ranked overlays.
- Topology-aware contour/blob rasterization with ID/index selection, subtree holes/islands and binary source-grid masks.
- Geometric circle/arc fits with robust consensus, ordered angles, radial residuals and conditional uncertainty.
- Trainable geometric and ORB/SIFT patterns, persisted/importable models, pose outputs and wired trainers.
- Oriented edge bands with thickness, continuity, strength, intensity, contrast and coverage filtering.
- Image-plane poses, feature-derived frames, local pattern/pose offsets and pose-relative inspection regions.
- Interactive pose-local region and mask editors, captured frame pairs and optional-frame Shape mask blocks.
- OpenCV 5 contrib runtime, retained native G-API nodes and normalized line-detector vector outputs.
- Acquisition tickets, bounded join/batch/FIFO buffers, serial group expansion, case routing and explicit branch concurrency.
- Parallel per-pose ToolBlock inspections, aggregate outcomes, scoped part tickets and N-pass/N-failure stopping.
- Bounded input-image FIFO queues, serialized frame leases, optional background acquisition and Stop/Resume retention.
- Ordinary Grayscale/Gaussian blur/Canny defaults and examples; legacy blocks under OpenCV > Advanced > G-API.
- Per-connection outcomes, per-input failure gates, bounded shared ticket history,
  explicit final judgments and a live searchable ticket-results window.
- Stop/Resume retains the last completed result, including results held for throttled UI updates.
- Explicit ticket/deadline, latest, trigger-latest and first-arrival input coordination,
  freshness guards and a synthetic shared part-counter example.
- Versioned job recipe catalog, scalar/model outputs, temporary parameter/model bindings,
  queued-frame revision pinning and GUI recipe/training-asset management.
- Grouped workspaces, saved viewport, minimap, typed colors, finite image sets and
  verdict filmstrips.
- Per-block diagnostics, ticket timing, concurrency views, running counts,
  failure reasons, scored validation sets and Debug/Balanced/Lean run profiles.
- ONNX inference, classification/embeddings, SIFT LightGlue and Annoy index search.

The point-cloud baseline shipped in `f15cf75`. It includes typed clouds, retained
pixel correspondence, calibrated projection, filtering, PLY/PCD interchange and
the viewer. [Completed milestone](https://github.com/votecoffee/OpenCVDataflowGUI/milestone/1),
[acceptance issue](https://github.com/votecoffee/OpenCVDataflowGUI/issues/1).

## Application milestones

| Milestone | Work | Exit criteria and dependencies |
| --- | --- | --- |
| [SimpleITK medical imaging](simpleitk-roadmap.md) | M1 interoperability, M3 volumetric processing and M4 registration and reusable applications are complete. M2 has GDCM DICOM acquisition and verified metadata sidecars, with finite and tiled volume replay still open in [#19](https://github.com/votecoffee/OpenCVDataflowGUI/issues/19). | Preserve physical geometry, tags and ticket provenance across acquisition, volume replay and persistence. Qualify paths against native behavior or public reference data. |
| [scikit-image inspection and volumes](scikit-image-roadmap.md) | Restoration, segmentation, morphology, features, registration/tomography, color/intensity, and native volume operations. | Runnable examples cover native parity, known geometry or intensity truth, payload preservation, and supported dimensions. |
| [Optional vision backends and tooling](optional-vision-backends-roadmap.md) | Recognition, image formats, ML runtimes, point clouds, video and RGB-D sources, calibration, diagnostics, and numeric acceleration. | Each entry has a qualified runtime path and a runnable example or benchmark, with result checks against fixtures or existing tools. |
| [Reliable acquisition and replay](https://github.com/votecoffee/OpenCVDataflowGUI/milestone/3) | Independent camera workers, bounded queues, timestamp-window matching, backend enumeration and triggers, multi-source recordings and validation bundles. [#5](https://github.com/votecoffee/OpenCVDataflowGUI/issues/5), [#6](https://github.com/votecoffee/OpenCVDataflowGUI/issues/6) | A stalled source cannot stall another source or coordination deadlines. Replay reproduces ticket outcomes and failure reasons. Physical synchronization needs separate backend and trigger evidence. |
| [Editor and reusable jobs](https://github.com/votecoffee/OpenCVDataflowGUI/milestone/4) | Recoverable autosaves, editor undo/redo, and versioned project migration satisfy [#7](https://github.com/votecoffee/OpenCVDataflowGUI/issues/7). ToolBlocks now expose typed processing parameters. Continue explicit boundaries, dynamic bindings, and versioned plugin contracts in [#8](https://github.com/votecoffee/OpenCVDataflowGUI/issues/8). | Existing and nested jobs round-trip with their layout and interfaces. Interrupted saves can be recovered. Start alongside acquisition. |
| [Production runtime and validation](https://github.com/votecoffee/OpenCVDataflowGUI/milestone/5) | Program lifecycle scripts and owned services now provide first-run startup and program/application-close cleanup. The [Windows operator runtime](operator-runtime.md) adds an offline installer, operator/CLI parity, process-tree deadlines and durable SQLite ticket history with retention. Continue portable job/asset manifests, richer routing and hardware pilot acceptance. [#9](https://github.com/votecoffee/OpenCVDataflowGUI/issues/9), [#10](https://github.com/votecoffee/OpenCVDataflowGUI/issues/10), [#11](https://github.com/votecoffee/OpenCVDataflowGUI/issues/11) | Operator and headless runs agree on the same package. An unattended replay pilot survives restart and sink failures, preserves decision provenance, and reports latency, throughput and memory. Depends on replay and compatible job files. |
| [Measured execution and browser feasibility](https://github.com/votecoffee/OpenCVDataflowGUI/milestone/8) | Opt-in compiled ToolBlocks and a scoped OpenCV.js/WebAssembly viewer study. [#4](https://github.com/votecoffee/OpenCVDataflowGUI/issues/4), [#16](https://github.com/votecoffee/OpenCVDataflowGUI/issues/16) | Compilation preserves output semantics and selected diagnostics and shows a repeatable end-to-end benefit after amortization. The browser study ends in a go/no-go decision based on module coverage, transport, latency and memory. [Benchmark criteria](opencv-backend.md#compiled-toolblocks-future). |

Editor autosave recovery now writes two rotating snapshots of applied edits
and layout. The editor can recover the paired snapshot when the selected one
is damaged, then open it as an unsaved copy with its original asset base.
The regression fixtures cover nested jobs, interrupted publication,
workspace metadata and the offscreen recovery workflow.
[Recovery guide](workflow-guide.md#recover-unsaved-edits)

The editor now supports undo and redo for connections, layout, applied block
configuration and nested ToolBlocks. Layout-only undo retains current block
results. Offscreen tests cover drag coalescing, the saved baseline, a failed
restore, and program service ownership. [Editor guide](workflow-guide.md#undo-and-redo-project-edits)

Project migration upgrades legacy version 1 files to revision 1 with scoped
reports and optional separate destination copies. Compatibility fixtures include
an original published inspection project and a nested ToolBlock. The migration
checks retain layout, validation paths, and sealed assets across Save As.
[Migration workflow](workflow-guide.md#open-older-projects)

Promoted parameters expose typed instance settings in the parent inspector and
saved project API. Promotion mappings survive nesting, renames, XML presets,
and standalone definition copies. Child recipes retain precedence over the
promoted default. [ToolBlock contract](toolblocks.md#promoted-parameters)

Continue reusable jobs in [#8](https://github.com/votecoffee/OpenCVDataflowGUI/issues/8)
and acquisition/replay in [#5](https://github.com/votecoffee/OpenCVDataflowGUI/issues/5)
and [#6](https://github.com/votecoffee/OpenCVDataflowGUI/issues/6).

Plugin review follow-up: integrate and qualify each plugin's completed-model/fit
review factory through the delivered Results action and paired snapshot API.
Retain immutable completion-bound evidence without a configured-recipe reload
or repeated search. Plugin-specific acceptance remains with its own fixtures.
