# Optional vision backend roadmap

These planned integrations add vision libraries, acquisition backends, file
formats, diagnostics, and performance tooling. Qualify desktop backends on
Windows x64 with the project's Python 3.14 and NumPy environment. Qualify
device-specific backends on their supported targets. Load optional packages at
execution time, preserve existing project defaults, and report the backend
and version used in run receipts. Track these milestones independently of
[OpenCV coverage](vision-coverage-checklist.md) and
[scikit-image coverage](scikit-image-roadmap.md).

| ID | Backend | First deliverable |
| --- | --- | --- |
| VB-01 | `pytesseract` | Available in `cv.tesseract_ocr`. Select the optional adapter for word data, language discovery, and orientation/script detection. |
| VB-02 | `pyzbar` | Available in `inspect.read_zbar`. Decode QR and linear symbols with native bytes, polygons, orientation when available, and quality. |
| VB-03 | `pupil-apriltags` | Available in `inspect.pupil_apriltags`. Detect AprilTags and qualify calibrated tag-to-camera poses. |
| VB-04 | `mahotas` | Available for Zernike moments and parameter-free threshold adjacency on images and SimpleITK volumes. |
| VB-05 | `insightface` | Local face detection and five-point landmarks are available in `ml.insightface_detect`. Alignment and pairwise comparison remain planned. |
| VB-06 | `rasterio` | Windowed GeoTIFF read and affine export are available. Target-grid reprojection remains planned. |
| VB-07 | `cellpose` | 2D CPU Cellpose-SAM segmentation, instance labels, selection and diagnostics are available. |
| VB-08 | `onnxruntime` | [Standalone CPU inference](onnxruntime-cpu.md) is available for single-image, named multi-input, and batched ONNX blocks, with provider, cold/warm timing, and contract evidence. |
| VB-09 | `open3d` | CPU [voxel sampling, normals and local ICP](open3d-cloud-tools.md), [mesh component selection](open3d-mesh-tools.md) and [face repair](open3d-mesh-repair.md) are available. |
| VB-10 | `vidgear` | Qualify file and network video acquisition and a bounded video writer. |
| VB-11 | `pydicom` | [Series inventory and stored-sample frame, volume, classic series, and Enhanced concatenation readers](pydicom-headers.md) support native integers and qualified RLE Lossless, JPEG Baseline, JPEG Lossless, JPEG-LS, JPEG 2000, and HTJ2K profiles. |
| VB-12 | `pyrealsense2` | Add recorded and live RGB-D sources with stream calibration and timestamps. |
| VB-13 | `icecream` or `visual-logging` (`vlogging`) | Evaluate a developer diagnostics adapter for value inspection or image-rich HTML reports. |
| VB-14 | `rembg` | Produce foreground masks, alpha mattes, and cutouts with a pinned local model. |
| VB-15 | `camcal` | Resolve the upstream project and qualify import of its camera calibration results. |
| VB-16 | `multical` | Import and validate a multi-camera rig calibration from ChArUco or AprilGrid observations. |
| VB-17 | `@numba.njit` | Benchmark compiled numeric kernels in existing blocks. |
| VB-18 | `picamera2` | Add a Raspberry Pi OS camera source with libcamera controls and per-frame sensor metadata. |
| VB-19 | `shapely` | Add polygon operations and calibrated clearance measurements for 2D inspection regions. |
| VB-20 | `thermal-parser` | Read per-pixel temperatures from supported FLIR and DJI radiometric JPEGs. |
| VB-21 | `astropy` | Read and write 2D FITS images with units, validity masks, uncertainty, and world coordinates. |

Start with OCR, barcode decoding, and fiducials. They can reuse existing result
contracts and fixtures. Qualify each entry with a runnable project using the
registered blocks or a repeatable benchmark. Include headless reference checks
and contained errors for unavailable runtimes. Use original fixtures or
assets with documented reuse rights.

Qualify the ONNX Runtime provider contract before expanding the InsightFace and
rembg integrations. Develop pydicom alongside the
[SimpleITK DICOM milestone](simpleitk-roadmap.md#m2--acquisition-metadata-persistence-and-volume-review).
Use recorded inputs for initial RealSense and VidGear checks. Track diagnostics
and acceleration as development tooling with their own acceptance checks.

## VB-01 — pytesseract

The `cv.tesseract_ocr` block uses the same crops, confidence filtering, output
boxes, and language-data pins for both adapters. Select **pytesseract** after
installing the `ocr` extra. An owned worker isolates its executable and
tessdata settings under a single OCR deadline. The report includes available
languages, runtime versions, and optional orientation and script diagnostics.

[pytesseract documentation](https://github.com/madmaze/pytesseract)
· [OCR workflow](ocr.md)
· [Runnable comparison project](<../examples/Optional packages/Tesseract/pytesseract_ocr.json>)

## VB-02 — pyzbar

`inspect.read_zbar` uses the same output contracts and result graphics as
the other barcode readers. The saved chart verifies QR, rotated Code 128,
EAN-13 and explicit UPC-A on the Python 3.14 Windows x64 wheel. The tests
also compare binary QR bytes to the native decoder output and check mask
selection. The qualified wheel reports orientation. Other native libraries
can omit it, which the block records in its report.

The app declares the optional `zbar` extra. The upstream wheel supplies its
own runtime and license notices.

[Barcode contracts](barcode-reading.md)
· [Runnable ZBar example](<../examples/Optional packages/ZBar/README.md>)
· [pyzbar runtime, outputs, and licensing](https://github.com/NaturalHistoryMuseum/pyzbar/blob/master/README.rst)

## VB-03 — pupil-apriltags

`inspect.pupil_apriltags` exposes five tag families, threads, quad
decimation and smoothing, edge refinement, and fractional sharpening.
The block emits native IDs, families, corners, centers, homographies,
Hamming distances, and margins. The optional pinhole camera input uses
the shared IPPE-square solver and measured tag size for tag-to-camera
transforms in meters. Reprojection and ambiguity checks qualify the
pose outputs. The example checks two tilted tags at known poses.

The pinned release was built from source for Windows x64 with Python 3.14.
The optional extra installs a separate pthreads runtime for DLL loading.
Family choices are bounded to keep the native Hamming lookup allocations
practical in parallel graphs.

[pupil-apriltags API](https://pupil-apriltags.readthedocs.io/en/stable/api.html)
· [AprilTag size convention](https://github.com/AprilRobotics/apriltag#pose-estimation)
· [Runnable calibrated example](<../examples/Optional packages/Pupil AprilTags/README.md>)

## VB-04 — mahotas

`mahotas.zernike_moments` measures image-space shape on a fitted or
fixed disk, with a measured or manual center and binary or intensity
weights. `mahotas.pftas` and `mahotas.pftas_volume` compute 54 or 162
adjacency features with Otsu or a fixed threshold. Selections are cropped
to filled rectangles or cuboids so the native calculation sees real
neighbors. Volume reports include the SimpleITK physical grid. All three
emit numeric vectors, ordered feature names, and the backend version.
Qualified Mahotas 1.4.19 on Windows x64, Python 3.14 and NumPy 2.5.4.

Use the existing Gray-level co-occurrence and Local binary patterns blocks
for offset-controlled 2D co-occurrence and mask-aware LBP histograms.
Mahotas Haralick adds 13-direction volume texture and extra statistics.
Mahotas LBP uses a compact rotation-group histogram that can be useful
when reproducing an existing Mahotas feature vector. Track those as
follow-ups for volume Haralick and Mahotas-compatible model interchange.
[Mahotas feature reference](https://mahotas.readthedocs.io/en/latest/features.html)
· [Mahotas source and license](https://github.com/luispedro/mahotas)
· [Runnable shape and texture example](<../examples/Optional packages/Mahotas/README.md>)

## VB-05 — insightface

`ml.insightface_detect` runs a local hash-pinned SCRFD model in an
isolated Python worker on ONNX Runtime CPU. It reports the selected provider,
model identity, and preprocessing revision, and returns source-space boxes and
optional five-point landmarks. The isolation accommodates InsightFace's
OpenCV dependency alongside the app's contrib wheel. Qualify the wire
contract with a repository-authored ONNX fixture before selecting trained
weights. [Tool guide](insightface-detection.md)
· [Runnable geometry example](<../examples/Optional packages/InsightFace/README.md>)

Next, add face alignment and optional comparison of explicitly supplied face
pairs. Keep embeddings tied to the model and preprocessing revision. Verify
crop-to-source geometry and pairwise metric behavior with licensed weights.
Upstream licenses its supplied pretrained models for noncommercial research.
[InsightFace Python and license](https://github.com/deepinsight/insightface/blob/master/python-package/README.md)
· [Model terms and custom models](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md)

## VB-06 — rasterio

`input.geotiff` reads bounded windows with selected bands, native depths,
and per-band validity. `output.geotiff` verifies an affine export with CRS,
nodata, and wired masks. A projected, rotated synthetic raster demonstrates
metadata propagation through an additional crop. The Windows Python 3.14
qualification uses Rasterio 1.5.2, GDAL 3.12.2, and PROJ 9.7.1.
Explicit reprojection and resampling to a reference grid remain planned.
[Tool guide](geotiff.md) · [Window and crop example](<../examples/Optional packages/Rasterio/README.md>)

## VB-07 — cellpose

`ml.cellpose_segment` uses a hash-pinned local Cellpose-SAM checkpoint
in a separate Python 3.14 CPU runtime. It emits int32 labels, mask, count,
and optional cell score and flow-color outputs. Wired selections retain
whole instances according to their overlap, and the label plane connects
to the existing measurement blocks. On the BBBC039v1 example crop,
28 detections matched 28 of 30 manual labels at IoU of at least 0.5.
[Tool guide](cellpose.md)
· [Runnable BBBC039 example](<../examples/Optional packages/Cellpose/README.md>)

Qualify other backbones, GPU execution, and calibrated 3D stacks separately.
Record package, checkpoint, and training-data terms for each public use.
[Cellpose project and model terms](https://github.com/MouseLand/cellpose)

## VB-08 — onnxruntime

The [CPU implementation](onnxruntime-cpu.md) reuses tensor preparation,
[sealed model contracts](model-contracts.md), and execution receipts.
The [runnable controls](<../examples/Optional packages/ONNX Runtime/README.md>)
cover explicit binding, dynamic batch tails, and tensor agreement with
known arithmetic and OpenCV DNN. Session creation and warm forward timings
are recorded separately. OpenCV DNN remains the default for saved jobs.

Follow-up work covers memory qualification on representative model sizes,
per-node timing and placement, and an explicit GPU provider/fallback policy.
[ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)
· [Execution providers](https://onnxruntime.ai/docs/execution-providers/)

## VB-09 — open3d

[Voxel sampling and normal estimation](open3d-cloud-tools.md) use Open3D CPU
from the existing point-cloud ports. The [headless plane project](<../examples/Optional packages/Open3D/README.md>)
checks voxel membership, color and intensity averages, normal orientation and
compatibility with the existing point-cloud measurements.

The [known-pose ICP project](<../examples/Optional packages/Open3D/registration/README.md>)
compares Open3D point-to-point and point-to-plane with the existing `3d.icp`
block. All three branches share the seed and verification radius.
The runnable benchmark reports warm block timing and error against known truth.

[Mesh component selection](open3d-mesh-tools.md) bridges indexed triangles to
Open3D for edge-connected surface measurements. Cleanup selects complete
components and retains vertex color, normals, texture coordinates and source
row references. A runnable fixture checks surface area against the existing
topology block. [Face repair](open3d-mesh-repair.md) removes small and duplicate
faces, makes winding consistent, and can recompute unit vertex normals.
The damaged-box example qualifies the repaired shell against known area and
volume. RGB-D integration remains planned.
[Open3D tutorials and Python API](https://www.open3d.org/docs/latest/)
· [Existing registration tools](registration-tools.md)

## VB-10 — vidgear

Evaluate CamGear for recorded files and network streams and WriteGear as a
video sink. Reuse the [network video](network-video.md) and
[bounded acquisition](input-queues.md) contracts. Expose stream timeout,
reconnect policy, queue bounds, and encoder settings where supported.
Carry source timestamps when available and label host arrival times separately.
Compare replay order and dropped-frame reporting on saved clips and a
controlled local stream. Test end-of-file and stalled-source shutdown,
including encoder finalization.
[VidGear documentation](https://abhitronix.github.io/vidgear/latest/)

## VB-11 — pydicom

The [header inspector](pydicom-headers.md) reports stored sample layout,
transfer syntax and selected frame attributes with shared, per-frame or
dataset provenance. The [frame decoder](pydicom-headers.md#decode-a-frame-into-simpleitk)
reads one native or RLE Lossless monochrome frame to a singleton SimpleITK
image on its patient grid and preserves stored samples. The [SimpleITK/GDCM source](simpleitk.md#read-a-dicom-series)
reads validated single-frame stacks. The [directory inventory](pydicom-headers.md#inventory-a-dicom-directory)
reports declared instances and frames per series plus identity conflicts.
Its explicit Series Instance UID can drive the SimpleITK/GDCM source.

The [multi-frame source](pydicom-headers.md#assemble-a-multi-frame-volume)
sorts the native or RLE frames of one instance by patient position and
assembles a regular SimpleITK volume. It preserves the mapping to source
frame numbers and rejects mixed dimensions, duplicate positions and irregular
spacing. The RLE source checks aggregate compressed size and loads one
fragment at a time.

The [stored-sample series reader](pydicom-headers.md#assemble-a-classic-series-from-stored-samples)
assembles selected classic native and RLE Lossless instances and verifies their
identities, reference frame and physical slice positions. It retains the
per-file rescale, display and transfer syntax separately from the voxel values.
The selected files can mix native and RLE when their stored sample layouts agree.

The [Enhanced concatenation reader](pydicom-headers.md#assemble-an-enhanced-dicom-concatenation)
assembles native and RLE parts with matching totals, offsets, source identities
and shared frame metadata. It retains the mapping to each source instance
and both local and concatenation frame numbers.

The optional GDCM codec supports monochrome JPEG-LS Lossless and Near-Lossless,
including signed samples, and JPEG 2000
with tiled, multipart, and multi-layer layouts in the selected-frame,
multi-frame volume, classic series, and Enhanced concatenation readers.
Stack readers index compressed fragments and check the combined byte limits
before decoding. The decoder checks main-header tile-length tables and uses
a complete table to recover part counts omitted from tile-part headers. It
supports per-resolution precinct sizes under a frame packet limit and checks
reversible COD and unquantized QCD overrides in first tile-part headers.
The general JPEG 2000 syntax (`.91`) also accepts irreversible coding with an
explicit quantization step per sub-band and reports declared compression history.

The optional pylibjpeg-openjpeg backend reads HTJ2K Lossless Only (`.201`)
and HTJ2K Lossless RPCL (`.202`) for single-tile, single-layer reversible
monochrome data. The `.202` profile accepts multiple tile parts and checks
the required progression, tile-length table, and base resolution.
The general `.203` syntax supports reversible and irreversible monochrome data
with one tile part and explicit quantization for irreversible coding. The
readers report declared lossy compression history. Qualify additional HTJ2K
layouts and scalar-derived quantization.

Qualify additional JPEG 2000 Part 1 layouts (multipart tiles without declared
counts or length tables, component-specific coding, and progression changes).
Qualify JPEG-LS Near-Lossless with custom sample ranges and partial preset
thresholds. Retain stored-sample semantics, ordering, geometry, and instance
identity wherever applicable.

Pillow decodes unsigned 8-bit monochrome JPEG Baseline (`.50`) after
checking baseline frame dimensions, coding tables, and the sequential scan.
The frame, volume, classic series and Enhanced concatenation readers also
decode RGB and YBR_FULL_422 JPEG Baseline to RGB vectors on the original
patient grid. Color stacks use one declared layout and count all three
components toward the decoded byte limit. The same readers preserve unsigned
native RGB with 8-bit or 9–16-bit precision in planar or interleaved order.
Native full-range 8-bit YCbCr, including horizontal 4:2:2, is converted to
RGB while retaining the source photometric interpretation. Qualify
additional color codestream layouts and further JPEG transfer syntaxes.
GDCM also reads monochrome JPEG Lossless (`.57`, predictors 1–7) and
first-order JPEG Lossless SV1 (`.70`) with a single Huffman scan, zero
point transform and signed or unsigned stored samples. Both profiles accept
restart intervals aligned to whole rows and validate their marker count and
sequence before decoding. Both also preserve unsigned 8-bit interleaved
RGB in a single scan with or without row restarts. Qualify higher-bit-depth
RGB, YCbCr, and separate-component lossless scans.
DICOM export and de-identification remain in the medical roadmap.
[pydicom pixel data documentation](https://pydicom.github.io/pydicom/stable/tutorials/pixel_data/introduction.html)

## VB-12 — pyrealsense2

Start with recorded RGB-D playback, then expose live camera selection and
negotiated stream profiles. Emit paired color and depth, depth scale, stream
intrinsics and extrinsics, frame number, timestamp, and clock domain.
Offer explicit depth-to-color alignment and retain the output frame identity
for `3d.depth_cloud`. Reuse bounded queues and ticketed replay, and verify
frame association, units, and shutdown with a recording. Qualify live
hardware, synchronization, and device reconnect separately.
[RealSense Python API](https://realsenseai.github.io/librealsense/python_docs/_generated/pyrealsense2.html)

## VB-13 — IceCream or visual-logging

Compare two adapters for the existing [per-block diagnostics](diagnostics.md).
Use `icecream` for value inspection, with bounded array summaries routed
through the block logger. Evaluate `visual-logging` (`vlogging`) for an
opt-in HTML report with selected result images and existing ticket and block
labels. Choose the first integration based on the debugging workflow.
Verify severity/profile filtering, size limits, independent block logs,
and headless report generation.
[IceCream configuration](https://github.com/gruns/icecream#configuration)
· [visual-logging API and examples](https://github.com/dchaplinsky/visual-logging)

## VB-14 — rembg

Add a foreground-extraction block using a pinned local model and a reusable
inference session. Publish a soft alpha matte, a thresholded mask, and an
optional cutout on the source grid. Expose model choice and matting controls
for the selected provider, with model identity and inference backend in
diagnostics. Validate on synthetic composites and openly licensed product
images, measuring mask overlap and edge behavior. Record asset hashes and
model terms and verify that the project runs offline with its pinned assets.
[rembg documentation and model options](https://github.com/danielgatis/rembg)

## VB-15 — camcal

Resolve the intended upstream and obtain a representative calibration export
before choosing an adapter. The checkerboard-based CAMcal is one candidate.
Map intrinsics, distortion model, image size, and available extrinsics into
the existing [calibration revision contract](calibration-revisions.md).
Verify axis, unit, and pixel conventions by reprojecting known checkerboard
observations. Confirm the selected tool's license and supported export formats
as part of qualification.
[Checkerboard CAMcal project](https://people.scs.carleton.ca/~c_shu/Research/Projects/CAMcal/)

## VB-16 — multical

Qualify the `multical` multi-camera workspace with ChArUco and AprilGrid
captures. Import its calibration JSON into the existing rig workflow
alongside `input.multicamera_observations` and `3d.validate_multicamera`.
Preserve camera identity, distortion models, the reference camera, transform
direction, and per-camera reprojection residuals. Validate on matched
capture sets with known rig geometry and held-out observations. Check
OpenCV 5 interoperability and qualify an isolated solver environment if
the dependency versions require one.
[multical inputs, targets, and outputs](https://github.com/oliver-batchelor/multical)

## VB-17 — Numba `@numba.njit`

Profile existing blocks and select numeric hot loops with repeatable
fixtures. Compile the candidate kernel with `@numba.njit` and retain the
reference implementation for parity checks and environments without the
optional compiler. Measure cold compilation, steady-state time, memory,
and end-to-end graph throughput. Exercise representative dtypes, shapes,
and strides. Set cache and thread policies for each qualified kernel and
expand the approach when measured graph performance improves.
[Numba compilation options](https://numba.readthedocs.io/en/stable/user/jit.html)

## VB-18 — picamera2

Add a headless Raspberry Pi OS acquisition source using Picamera2 and
libcamera. Reuse the [bounded camera queues](input-queues.md) and ticket
contract. Start with processed color frames, camera selection, stream size
and frame rate, and supported exposure, gain, and focus controls. Take
metadata from the same capture request as the image. Preserve the sensor
timestamp, its clock domain, and the applied exposure and gain.

Verify capture request cleanup, timeout and stop behavior, and frame metadata
with simulated or recorded inputs first. Qualify live capture on a pinned
Raspberry Pi OS, Python, libcamera, and camera module combination. Evaluate
raw Bayer output separately with explicit packing, bit depth, and pixel order.
[Raspberry Pi camera documentation](https://www.raspberrypi.com/documentation/accessories/camera-software.html#picamera2)
· [Picamera2 manual](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf)

## VB-19 — Shapely

Convert [vector regions](regions.md) and closed contours into planar polygons.
Start with intersection, union, difference, buffer, and minimum distance for
clearance and overlap checks. Require a common coordinate frame and report the
units of distance and area. Preserve holes and multipart results when converting
back to regions and masks. Surface invalid input geometry and make any repair
an explicit option.

Qualify the Windows GEOS runtime. Verify known pixel and calibrated distances
and areas, touching and disjoint shapes, holes, and self-intersecting contours.
[Shapely manual](https://shapely.readthedocs.io/en/stable/manual.html)

## VB-20 — thermal-parser

Qualify SanNianYiSi's `thermal_parser` for saved radiometric JPEGs from supported
FLIR and DJI cameras. Publish a floating-point temperature plane, its units,
validity, and available camera and radiometry settings. Keep pseudocolor as a
separate preview. Reuse region and mask selection for hotspot thresholds and
temperature measurements. Preserve the thermal sensor grid for overlays.

Compare selected pixels and region statistics with vendor reference exports
using matching radiometry settings. Cover unsupported camera files and missing
metadata. Verify native runtime loading and check redistribution terms for the
vendor libraries separately from the Python wrapper.
[thermal_parser upstream](https://github.com/SanNianYiSi/thermal_parser)

## VB-21 — Astropy

Start with 2D FITS image input and output with explicit HDU selection.
Preserve calibrated sample values, physical units, selected header metadata,
and any supplied mask, uncertainty, and WCS using the `CCDData` contract.
Expose an image for existing graph blocks and carry its scientific metadata
alongside it. Verify metadata reattachment after intensity processing and
update WCS for supported crops. Mark WCS unavailable when a spatial transform
cannot be represented by the adapter.

Use generated FITS fixtures to check scaling, mask polarity, uncertainty
round-trips, and pixel-to-world coordinates before and after a crop.
[Astropy FITS documentation](https://docs.astropy.org/en/stable/io/fits/)
· [CCDData contract](https://docs.astropy.org/en/stable/nddata/ccddata.html)
· [Astropy WCS documentation](https://docs.astropy.org/en/stable/wcs/)
