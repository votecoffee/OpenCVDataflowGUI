# OpenCV coverage backlog

This inventory compares the built-in graph registry with the public Python
bindings in the pinned OpenCV 5 contrib wheel. Priorities reflect reuse across
industrial vision jobs and the workflows in the [roadmap](roadmap.md). They
are qualitative estimates. The [block parameter reference](block-parameters.md)
lists the tools that can be placed on a graph today. The
[roadmap](roadmap.md#vision-tool-priorities) ranks work by value to inspection
jobs and by how naturally inputs and results fit a graph.

The [image, video and point-cloud coverage checklist](vision-coverage-checklist.md) selects
the stage 1–4 commitments from this backlog. It provides the denominator and
completed counts for roadmap percentages. The [OpenCV scope map](opencv-scope-map.md)
records module and subgroup dispositions, including point-cloud API availability.

## Stage 1 — Existing array tools and deferred work

The graph already covers common array arithmetic, range and mask operations,
channel routing, geometric transforms, reductions and extrema, matrix
solvers and decompositions, and reversible Fourier and cosine transforms.
[Measure image norms](<../examples/opencv tools/image_norm/README.md>) adds
absolute and reference-relative reductions across selected pixels, including
L1, L2, squared L2, infinity, Hamming and Hamming2.
[Combine Fourier spectra](<../examples/opencv tools/spectrum_product/README.md>)
exposes complex bin multiplication and conjugation for custom filters,
circular convolution and circular correlation.
[Fourier component reconstruction](<../examples/opencv tools/fourier_components/README.md>)
(S1-135) adds full, phase-only and zero-phase magnitude reconstruction for
grayscale/color images and typed spectra. It exposes phase validity, DC and
normalization controls, with independent impulse references and explicit
source-window and coordinate behavior.
[Seeded random images and noise](<../examples/custom tools/seeded_noise/README.md>)
provide Gaussian and uniform fixtures and selected perturbations using a
private generator per activation.
[Matrix structure tools](<../examples/opencv tools/matrix_structure/README.md>)
construct diagonal matrices, extract diagonals and traces, and mirror
the upper or lower half of a square matrix.

The existing matrix blocks remain available for saved jobs and numerical
workflows. Further numeric table utilities and specialized array layouts
are deferred until an inspection use case needs them. User Python blocks
can handle specialized calculations with job-specific interfaces. The
binding inventory helps identify candidates and verify availability.

## P1 — Common tools and workflow gaps

[Differential exposure comparison](<../examples/opencv tools/differential_exposure/README.md>)
(S1-116) adds robust local/global per-channel gain/offset models for already aligned
images, separate fitting/inspection selections and raw/adjusted residuals with
coverage-qualified defect judgments. Controlled lighting, independent window fits
and a known 20-pixel defect qualify the appearance workflow. Stable fitting areas
and defect-scale validation remain necessary; this is not radiometric calibration.

[Coverage-mask resizing](<../examples/opencv tools/mask_resampling/README.md>)
(S1-118) adds whole-grid pixel-cell area integration, explicit inclusive thresholds,
fractional coverage output and verified resize-coordinate provenance. Exact
rational overlap references qualify arbitrary resize ratios, holes, thin invalid
lines and mixed-axis scaling. It complements existing Resize/Transform region
sampling; general area integration through nonlinear/projective warps remains
outside this block's contract.

[Masked illumination and texture correction](<../examples/opencv tools/masked_photo_correction/README.md>)
(S1-88) exposes native gradient-domain edits with intersected selections,
exact original surroundings/alpha, explicit native erosion masks and change maps.
An independently measured synthetic surface checks reduced variation/texture,
boundary location and the accompanying contrast loss. These uint8 appearance
edits preserve source coordinates and tickets; they do not recover clipped glare
or provide radiometric calibration.

[Masked color editing](<../examples/opencv tools/masked_color_change/README.md>)
(S1-89) now qualifies native channel-gradient controls against an independent
constant-boundary step. [Contrast-preserving decolorization](<../examples/opencv tools/contrast_preserving_gray/README.md>)
(S1-90) exposes both native outputs, ordinary grayscale, selected writes and
source payloads. Equal-gray patches separate in a controlled fitting context;
a two-color-only native collapsed map fails with processed images withheld.
Both retain explicit uint8/color, selection and alpha contracts.

[Dense-flow frame warping](<../examples/opencv tools/dense_flow_warp/README.md>)
(S1-95) now qualifies pull and bounded forward-field inversion, native sampling
controls, source support and independently checked RGB16 pixels. Separate invalid,
uncovered and round-trip-disagreement masks accompany an optional coverage gate.
Source tickets, target grid/pyramid metadata and reusable donor-map provenance are
explicit; arbitrary invertibility and physical occlusion are not claimed.

[Color-distribution region tracking](<../examples/opencv tools/color_region_tracking/README.md>)
(S1-108) qualifies MeanShift/CamShift with explicit teaching, native termination
controls, hue/HS models and HSV/alpha/work-area support. Original translation and
growing-ellipse references check centers and scale. Misses withhold primary events;
expiry requires explicit reseeding. Copyable stream memory, current-ticket poses,
optional model export and Debug/Lean replay are checked. CamShift describes color
mass with an ambiguous principal axis; production identity reliability remains
unqualified.

[Variational flow refinement](<../examples/opencv tools/flow_refinement/README.md>)
(S1-109) adds a paired-image block for an explicit A-to-B seed, all seven native
controls and independent motion/residual references. Source/donor support,
intersected output selections, border exclusions and optional quality gates keep
invalid sampling out of statistics. Source tickets/grids and both pair identities
are retained; the supported field feeds existing forward warping. This is local,
single-scale refinement; masks do not restrict the native energy and diagnostic
support is not confidence or visibility proof.

[Image metadata round trips](<../examples/opencv tools/metadata_roundtrip/README.md>)
(S1-07) now expose optional raw-chunk connections on existing file and memory
codecs plus fresh tag creation. Native PNG/JPEG file and buffer writes verify
canonical metadata on readback; unsupported chunks fail before publication.
EXIF orientation, ICC compatibility, source ticket/grid ownership and explicit
fresh metadata after geometry changes have controlled references. Exact RGBA16
copies and repeated XMP framing are qualified; opaque tag repair remains outside
this baseline.

[Native QR label generation](<../examples/opencv tools/qr_encoding/README.md>)
(S1-112) now wraps native modes, correction, version and structured count. It
normalizes native borders, preserves integer module edges, bounds rendering and
supplies distinct sheet/symbol grids with source ticket/companion payloads.
Known ASCII/UTF-8 labels read back natively; optional ZXing checks Kanji. Native
structured-append generation yields a group, while S1-162 ordered recovery remains
planned.

[Animated image codecs](<../examples/opencv tools/animation_codecs/README.md>)
(S1-111) now share bounded APNG/GIF/WebP file and buffer operations. Verified
readback checks frame count, timing, loops and lossless visible samples;
independent fixtures check order and lossy output. Memory packets retain frame
tickets, coordinates, logical color formats and labels. GIF quantization is
explicit, changed native frame counts are rejected, and file publication
preserves existing outputs. Grayscale/BGRA APNG posters are separate from timed
frames. AVIF remains unavailable and native RGB posters are guarded. Six examples
include ordinary per-frame inspection and an intentional timing error.
See [the animation contract](animation-codecs.md).

[Large-radius stack smoothing](<../examples/opencv tools/stack_blur/README.md>)
(S1-159) adds independent odd X/Y sizes, explicit clamp/reject sizing, float32
working arithmetic, original-depth output, selected writes and alpha policy.
Controlled probes exclude this build's problematic native integer paths.
Known triangular impulse/border references and matched-variance Gaussian fixtures
measure noise, edge position and edge broadening. The recorded 1920x1080 benchmark
compares single-thread native-call medians over 31/127/255 kernels; graph copies,
validation and graphics remain outside those timings. See [the block contract](stack-blur.md).
Next, qualify conservative mask resampling (S1-118) on top of the existing resize
and region-warp tools, with explicit area coverage, thresholds and source mappings.

[Lateral chromatic aberration correction](<../examples/opencv tools/chromatic_aberration/README.md>)
(S1-146) now loads or defines a versioned native polynomial and aligns red/blue
to green's unchanged pixel grid. Color depth/order, straight alpha and acquisition
payloads are preserved. Selected output processing retains original surroundings,
while conservative donor support excludes replicated borders. Low support
withholds the corrected image; resource and grid mismatch checks fail explicitly.
The original uint16 RGB fixture restores all 36,895 supported reference pixels
exactly and demonstrates an intentional insufficient-support failure. Real-lens
fitting remains an external captured-calibration step. [Contracts](chromatic-aberration.md)

[Reference-guided shadow correction](<../examples/custom tools/reference_shadows/README.md>)
(S1-145) now detects neutral darker components and applies one qualified robust
gain per region. Trusted fit support, chromatic agreement, area/hole policies,
spread and clipping limits keep the hypothesis explicit. Invalid models withhold
corrected pixels while retaining masks and reasons. Original 16-bit RGB replay
verifies exact clear/shadow recovery, defect contrast and hard-edge preservation;
spatially varying or chromatic shadows remain outside this qualified model.

[Unicode inspection annotations](<../examples/opencv tools/unicode_annotations/README.md>)
(S1-144) now compose FreeType glyph coverage on uint8/uint16/float images,
with selectable font/face, size, outline and direction. Frame-aware graphics
retain coordinates, tickets, sample depth and alpha in headless and parallel
execution. The bundled licensed Noto Sans qualifies Latin, Greek and Cyrillic;
other scripts need a covering font, and complex shaping requires Pillow Raqm.
Existing ASCII result labels keep their Hershey rendering.

[Signal/background contrast](<../examples/custom tools/region_contrast/README.md>)
(S1-143) now reports selected means/noise, quadrature or background-only CNR,
signed mean-based normalized contrasts and optional selected-channel limits.
Explicit/complement selections, overlap policies and raw-unit noise floors
avoid ambiguous evidence. Undefined values are withheld with reasons, while
stable centered/scaled reductions retain HDR, tiny and low-contrast samples.
Original 16-bit RGB captures verify separate channel values and expected
strong/weak outcomes; an overlap-error project verifies invalid-selection events.

[Controlled distortion fixtures](<../examples/custom tools/distortion_fixture/README.md>)
(S1-142) now generate shear/projective and lens-like stress with explicit
output-to-input maps, continuous analytic probes, private seeded bounds and
conservative support. Typed maps retain the new coordinate frame through
ordinary and packed remappers. Independent 16-bit color branches verify donor
equations and resampling; unsafe fields and native float64 cubic boundary
corruption fail explicitly. Fixed-map quantization is reported rather than
assuming identical pixels across map representations.

[Foreground component debounce](<../examples/custom tools/foreground_debounce/README.md>)
(S1-141) now confirms consecutive, mutually unique component observations,
including disjoint moving masks. Explicit threshold, connectivity, area, centroid
motion, area-ratio and optional box-IoU gates control association. Missing or
ambiguous evidence restarts confirmation; no old masks/tickets are emitted.
Bounded sequence state, selection/context reset, drawable confirmation graphics
and current-grid blob collections are qualified against independent replay pixels.

[Controlled video encoder qualification](<../examples/opencv tools/video_codec_roundtrip/README.md>)
(S1-140) now checks finalized lossless and lossy streams for frame count, EOF,
order, FPS, media time and color. Six native cases cover FFmpeg FFV1/MJPG
in BGR and grayscale, mp4v BGR MP4, and integer-rate OpenCV MJPEG BGR.
Known corrupt grayscale and rounded fractional-FPS OpenCV MJPEG combinations
fail before frame submission, including automatic backend selection. The
headless qualification command retains clips and explicit reports, with
unavailable codecs remaining unqualified. Recording info identifies the
actual backend and acknowledges submission rather than successful encoding.

[Log-polar similarity registration](<../examples/opencv tools/logpolar_registration/README.md>)
(S1-139) now verifies rotation, isotropic scale and translation after spectral
proposals. Symmetric near-equal poses withhold primary geometry; an explicit
orientation prior can resolve the permitted search. Original color examples
check independent inverse geometry and supported image residuals.

[Focus stacking and level selection](<../examples/opencv tools/focus_stack/README.md>)
(S1-138) now fuse registered image batches with local energy, hard or weighted
selection, captured-neighborhood coverage, ambiguity fallback and original
focus-level indices. Original color examples verify independent sharp pixels,
including upstream ECC registration on a shared sharp region. These diagnostics
do not establish physical depth or part visibility.

[Capture-stack flat-field references](<../examples/custom tools/flat_field_reference/README.md>)
(S1-137) now estimate bright/dark maps using mean or median, per-pixel capture
support, optional saturation/noise rejection and calibration selections. Floating
raw-unit references feed the existing correction block without rounding away
capture precision. Original RGB projects verify exact correction on held-out pixels.

[Binary mask boundary and area inspection](<../examples/opencv tools/mask_boundary/README.md>)
(S1-136) now measures directed and combined boundary distances, holes and disconnected
parts, tolerance bands and missing/extra area. Query selection retains full boundary
targets, while explicit border/empty-set policies prevent invented geometry. Original
tab/notch projects demonstrate independent pass/fail limits in the current pixel grid.

| Rank | Outstanding capability | OpenCV primitives and graph work |
| --- | --- | --- |
| 1 | Inspection image stitching | [Stitch overlapping views](<../examples/opencv tools/stitch_image_pair/README.md>) builds a two-view mosaic from a shared frame or wired registration, with coverage and overlap masks. [Stitch an ordered scan](<../examples/opencv tools/stitch_scan_sequence/README.md>) automatically registers up to eight adjacent views and reports fit and overlap quality. [Correct exposure in an inspection scan](<../examples/opencv tools/stitch_scan_exposure/README.md>) demonstrates overlap-based gain or offset correction and distance-weighted feathering. [Close the loop on an inspection scan](<../examples/opencv tools/stitch_scan_loop/README.md>) constrains accumulated drift when the final view overlaps the first. [Choose a content-aware seam](<../examples/opencv tools/stitch_seam/README.md>) uses bounded graph-cut selection on registered pairs or ordered scans, with automatic seam scaling for larger overlaps. [Tiled inspection mosaic](<../examples/opencv tools/tiled_scan_mosaic/README.md>) registers up to 64 views without a dense canvas and renders selected windows with coverage, overlap and source transforms. Priority, feather and [multiband composition](<../examples/opencv tools/multiband_mosaic/README.md>) preserve window boundaries with appropriate halos. Native CPU and Float64 paths retain coverage, expose precision differences and guard workspace; the source batch remains bounded. |
| 2 | Camera motion stabilization | [Camera stabilization](<../examples/opencv tools/camera_stabilization/README.md>) estimates translation or similarity motion from background tracks, smooths or locks the trajectory, and emits a coverage mask and frame transforms. [Recorded camera stabilization](<../examples/opencv tools/recorded_camera_stabilization/README.md>) measures a real sequence on matched support and verifies recovery after coverage rejection. [Check stabilization on a second plane](<../examples/opencv tools/stabilization_validation/README.md>) detects accumulated drift in a held-out inspection region on synthetic parallax. [Check stabilization on recorded depth variation](<../examples/opencv tools/recorded_stabilization_validation/README.md>) verifies the gate on a recorded translation excerpt with depth-separated patches. [Smooth a recorded camera path](<../examples/opencv tools/offline_camera_stabilization/README.md>) adds centered look-ahead for finite batches with per-frame coverage and transforms. [Continuous centered stabilization](<../examples/opencv tools/continuous_camera_stabilization/README.md>) processes longer clips with bounded look-ahead and state, per-frame tickets/timestamps, scene segmentation and automatic tail flush. The source example has 144 lossless frames. |
| 3 | Separate touching parts and isolate foreground | [Watershed separation](<../examples/opencv tools/watershed/README.md>) includes distance peaks, editable point seeds, mask seeds, and a synthetic touching-parts example. Production calibration and validation fixtures remain open. |
| 4 | Reference comparison and defect scoring | The basic workflow is available, including histogram backprojection and a reusable registered defect inspection. [Flat-field correction](<../examples/custom tools/flat_field/README.md>) normalizes illumination using bright and optional dark references. Validated defect-specific inspection recipes remain open. |
| 5 | Multi-result template search and pick selection | Explicit visible-feature evidence and depth-based occlusion checks remain open. Multi-result matching and image-plane pick selection support score, pose angle, clearance and deterministic downstream ranking. [Subpixel refinement](<../examples/opencv tools/subpixel_template/README.md>) is available for template centers and poses. |
| 6 | Calipers, widths, contours and shape fitting | [Line-pair metrology](<../examples/custom tools/line_pair_metrology/README.md>) measures corners, acute/obtuse angles and parallel gaps with source-frame alignment, physical workplane units, coverage and tolerance judgments. Planar workplane rectification supports physical-unit strip recipes. [Path intensity profiles](<../examples/custom tools/path_intensity_profile/README.md>) sample open and closed paths with mask and region selection. [Contour profile tolerance](../examples/applications/contour_profile/README.md) measures both directions between aligned outlines in pixels. Pose-relative paired-edge calipers now measure width, center offset and gaps across straight parallel scans. [Hull and convexity defect inspection](../examples/applications/contour_defects/README.md), contour similarity, [contour approximation](<../examples/opencv tools/contour_approximation/README.md>), point-to-contour distance and dedicated shape fits are available. |
| 7 | File video and replay | Timed playback, live network streams, independent source readiness and deeper codec validation. Local video replay and writing are available with frame ranges, stride, frame tickets, timestamp provenance and stop/loop modes. See [video file workflows](video-files.md). |
| 8 | Industrial text and code workflows | Trainable OCR workflow assets, qualification of direct part marks on production images, and a separate barcode grading workflow. OCR and decoded-text checks are available alongside OpenCV QR/linear readers and optional ZXing Data Matrix and multi-format decoding. See [OCR workflows](ocr.md). |
| 9 | Color tolerance and coating checks | Production color-chart qualification remains open. [Multi-reference Lab classification](../examples/applications/lab_color_classification/README.md) is available. Color-chart detection, fitted correction matrices, selected Lab statistics and CIE76/CIEDE2000 tolerance checks are available. See [color measurement](color-measurement.md). |
| 10 | Motion and conveyor tracking | PLC/camera hardware synchronization, timestamp-window pairing, calibrated world coordinates and production validation. Multi-part association and frame-latched encoder prediction support tracking beyond the camera view in image coordinates. CSRT/KCF track seeded boxes, and MOG2/KNN, sparse LK, Farneback and DIS provide motion primitives. |
| 11 | Robot and calibration workflows | Fixed-camera and robot-world/hand–eye calibration, frame composition tied to acquisition timestamps, held-out robot target checks and calibration revision selection. PnP and basic ArUco pose are available. [Validate lens calibration](<../examples/opencv tools/validate_lens_calibration/README.md>) checks fixed pinhole profiles on separate grid observations. [ChArUco board](<../examples/opencv tools/charuco_board/README.md>) emits identified board coordinates from partial views and feeds pose estimation. [ChArUco lens calibration](<../examples/opencv tools/charuco_lens_calibration/README.md>) fits a pinhole model from batches with different visible corners. [ChArUco calibration validation](<../examples/opencv tools/validate_charuco_calibration/README.md>) reports held-out errors by corner ID. [Hand–eye calibration](<../examples/opencv tools/hand_eye_calibration/README.md>) fits an eye-in-hand transform from paired poses and checks target consistency. |

## P2 — Common extensions

| Family | Outstanding capability |
| --- | --- |
| Image restoration | [Conditional linear-motion PSF estimation](<../examples/custom tools/motion_blur_estimation/README.md>) (S1-84) now qualifies bounded single-image hypotheses, disjoint validation and gated Wiener restoration on controlled isotropic textures; arbitrary blind kernels remain outside its family. [Adaptive background correction](<../examples/custom tools/adaptive_background/README.md>) estimates smooth shading from one image. [Wiener deblur](<../examples/custom tools/wiener_deblur/README.md>) uses Gaussian, [linear motion](<../examples/custom tools/motion_deblur/README.md>), circular defocus, or custom point-spread functions. [TV-L1 denoising](<../examples/opencv tools/tvl1_denoising/README.md>) supports single images and aligned observation batches. [Temporal non-local means](<../examples/opencv tools/temporal_nlm/README.md>), single-frame non-local means, [DCT denoising](<../examples/opencv tools/dct_denoising/README.md>), Telea/Navier–Stokes inpainting, [xphoto inpainting](<../examples/opencv tools/extended_inpainting/README.md>), [guided filtering](<../examples/opencv tools/guided_filter/README.md>), [domain transform filtering](<../examples/opencv tools/domain_transform_filter/README.md>), [fast global smoothing](<../examples/opencv tools/fast_global_smoother/README.md>), [joint bilateral filtering](<../examples/opencv tools/joint_bilateral_filter/README.md>), and [rolling guidance filtering](<../examples/opencv tools/rolling_guidance_filter/README.md>) are available. [Fast bilateral solver](<../examples/opencv tools/fast_bilateral_solver/README.md>) fills supported guide components from sparse, confidence-weighted observations. [Adaptive manifold filtering](<../examples/opencv tools/adaptive_manifold/README.md>), [weighted median filtering](<../examples/opencv tools/weighted_median/README.md>), and [anisotropic diffusion](<../examples/opencv tools/anisotropic_diffusion/README.md>) provide edge-preserving denoising. |
| Registration extensions | Sparse alignment diagnostics and perspective panorama workflows. Single-scale and multiscale ECC support intensity alignment with masks. |
| Feature detection and correspondence | Qualify custom BRISK sampling layouts as extensions of S1-43, with persisted pattern metadata and a matching fixture. Native HOG emits one-window descriptors and cell direction graphics. [Descriptor radius matching](<../examples/opencv tools/descriptor_radius/README.md>) retains multiple candidates per keypoint within a distance limit. [Compact binary descriptors](<../examples/opencv tools/compact_binary_descriptors/README.md>) compute BRIEF and FREAK at wired keypoints for Hamming matching. [MSER](<../examples/opencv tools/mser_regions/README.md>) detects stable grayscale and color regions. [Standard BRISK](<../examples/opencv tools/brisk_registration/README.md>) supports Hamming matching. [Affine-invariant SIFT/ORB](<../examples/opencv tools/affine_features/README.md>) add bounded tilt-roll sampling, source-space support ellipses and known-view repeatability checks. ORB/FAST and [standalone SIFT](<../examples/opencv tools/sift_registration/README.md>) are available. [AKAZE](<../examples/opencv tools/akaze_registration/README.md>) supports binary and float descriptors. ORB, SIFT, and AKAZE matching support ratio and cross-check modes, with homography inlier scoring downstream. [FLANN KD-tree matching](<../examples/opencv tools/flann_registration/README.md>) accepts SIFT, [standalone KAZE](<../examples/opencv tools/kaze_registration/README.md>), and float AKAZE descriptors. |
| Shape and topology | [Ballard generalized Hough](<../examples/opencv tools/generalized_hough/README.md>) locates fixed-scale, fixed-orientation template shapes. [Guil generalized Hough](<../examples/opencv tools/generalized_hough_guil/README.md>) searches rotation and scale and emits oriented poses. Ellipse/arc and additional polygon models, shape context and Zernike-style descriptors where available. [Intensity-weighted moments](<../examples/opencv tools/weighted_moments/README.md>) (S1-131) compare selected contrast-weighted and geometric centers/covariance, preserve numerical scale and frame context, and produce reusable poses with independent axis validity. [Contour hierarchy](<../examples/opencv tools/contour_hierarchy/README.md>) exposes parent and child links, nesting depth, and holes. [Rotated rectangle overlap](<../examples/opencv tools/rotated_rectangle_overlap/README.md>) fits part footprints and measures their intersection. [Convex polygon overlap](<../examples/opencv tools/convex_overlap/README.md>) measures continuous intersection, contact, and IoU from vertices or contour hulls. [Enclosing convex polygon](<../examples/opencv tools/enclosing_polygon/README.md>) fits bounded-side footprints and reports hull fill. [Delaunay triangulation](<../examples/opencv tools/delaunay_triangulation/README.md>) builds a planar mesh from point sites or measured centers. [Voronoi cells](<../examples/opencv tools/voronoi_cells/README.md>) partitions the image around sites and emits a selected-cell mask. [Minimum spanning tree](<../examples/custom tools/minimum_spanning_tree/README.md>) finds minimum-cost connections in weighted graphs and point meshes. Connected components and Find blobs expose OpenCV's default, SAUF, BBDT, and Spaghetti labeling algorithms. |
| Segmentation and texture | Native Sobel-based ridge response supports bright and dark features. Multiscale Sato filtering emits ridge strength and the strongest Gaussian scale per pixel. Frangi filtering remains open. Gray-level co-occurrence measures directional contrast and other texture properties from selected pixel pairs. Local binary patterns provide scikit-image texture codes and histograms for OpenCV comparison. SLIC, SLICO, MSLIC, LSC, and SEEDS emit integer superpixel labels and boundary masks. Measure label regions turns label IDs into filterable area, centroid, bounds, extent, and mean-luminance records. Mask from filtered labels returns the original pixels for the retained IDs. Niblack, Sauvola, Wolf, and NICK support locally adaptive thresholding. Graph-based segmentation emits a label plane and boundaries. Selective Search emits candidate boxes that work with collection filtering, sorting, and drawing. [Pyramid mean-shift filtering](<../examples/opencv tools/mean_shift_filter/README.md>) flattens local color variation before segmentation. [Local structure tensors](<../examples/opencv tools/structure_tensor/README.md>) provide selected normal/tangent maps, eigenvalues, coherence and explicit validity with an axial summary. [Gabor orientation bank](<../examples/opencv tools/gabor_orientation_bank/README.md>) compares multiple angles and reports orientation confidence. [Gabor texture response](<../examples/opencv tools/gabor_texture/README.md>) supports signed and quadrature responses with independently configurable orientations. [Pixel K-means](<../examples/opencv tools/kmeans/README.md>) is available. |
| Spectral and intensity processing | [Laplacian pyramids](<../examples/opencv tools/laplacian_pyramid/README.md>) (S1-124) expose signed floating/native CPU bands, level selection and odd-size reconstruction with optional floating-band gains. [Aligned image comparison](<../examples/opencv tools/aligned_image_comparison/README.md>) (S1-119) provides selected ECC/normalized correlation, per-channel scores, explicit constant handling and normalized residuals. [Linear channel transform](<../examples/opencv tools/channel_transform/README.md>) mixes channels with an editable or wired matrix and optional per-channel offsets. [Color normalization](<../examples/opencv tools/normalize_color/README.md>) supports shared or independent channel scales and optional mask or region selection. [DCT/IDCT](<../examples/opencv tools/dct_round_trip/README.md>) supports reversible monochrome transforms. [DFT/IDFT and radial filtering](<../examples/opencv tools/fourier_filter/README.md>) support band selection. [Slanted-edge sharpness](<../examples/custom tools/slanted_edge_sharpness/README.md>) (S1-175) estimates ESF/LSF/SFR, MTF50/10 and edge width, with ROI/mask support, sampling controls and explicit failures for unsuitable edges. [Hann window](<../examples/opencv tools/hann_window/README.md>) exposes 2D or row tapering before a transform. [Per-channel intensity LUTs](<../examples/opencv tools/intensity_lut/README.md>) support uint8 and uint16. [Intensity transforms](<../examples/opencv tools/intensity_transform/README.md>) include log, exp, square root, power, and clipping. [Image arithmetic](<../examples/opencv tools/image_arithmetic/README.md>) combines two images or an image and a scalar. [Pixel comparisons](<../examples/opencv tools/pixel_comparison/README.md>) produce masks from relational tests. [Find nonzero pixels](<../examples/opencv tools/nonzero_pixels/README.md>) extracts bounded coordinate lists and full-mask bounds. [Intensity profiles](<../examples/opencv tools/intensity_profile/README.md>) reduce rows or columns by channel and can return extrema coordinates. [Image summary statistics](<../examples/opencv tools/image_statistics/README.md>) measure masked channel statistics, arbitrary percentiles, and extrema locations. [Custom Fourier gain masks](<../examples/opencv tools/fourier_gain/README.md>) support per-bin gains and conjugate pairing. [Fourier correlation](<../examples/opencv tools/fourier_correlation/README.md>) measures linear or circular image displacement. [Tilted window statistics](<../examples/opencv tools/tilted_statistics/README.md>) measure batches of 45-degree rectangles. [Local window statistics](<../examples/opencv tools/local_statistics/README.md>) use summed-area tables for rectangular mean, standard deviation, and sample-count maps. |
| White balance | [Gray-world white balance](<../examples/opencv tools/gray_world_white_balance/README.md>) uses OpenCV xphoto with a saturation threshold, mask or region support, and unsigned 8-bit and 16-bit output. |
| Image metrics | [Absolute image error](<../examples/opencv tools/absolute_image_error/README.md>) provides MAE, RMSE, maximum absolute error, and error maps. [Earth Mover’s Distance](<../examples/opencv tools/earth_movers_distance/README.md>) measures histogram shifts using bin-center distances. [Gradient similarity](<../examples/opencv tools/gradient_quality/README.md>) scores uneven gradient changes and emits native source-aligned maps. BRISQUE scores image quality without a reference. Laplacian variance and Tenengrad check focus within an inspection region or mask. Binary perceptual hashes support near-duplicate checks. [Color and radial hashes](<../examples/opencv tools/perceptual_descriptors/README.md>) preserve native descriptors and use method-specific distance or similarity thresholds. Other no-reference scores and defect score calibration remain open. |
| Motion and background | Kalman filtering and tracking across missing detections remain open. [Dual TV-L1](<../examples/opencv tools/dual_tvl1_flow/README.md>), [DeepFlow](<../examples/opencv tools/deepflow/README.md>), [Dense RLOF](<../examples/opencv tools/dense_rlof/README.md>), Farneback, DIS and dense-grid Lucas–Kanade can emit forward–backward consistency masks. Dense-grid Lucas–Kanade also reports interpolation support. MOG2, KNN, GSoC and LSBP provide adaptive foreground masking. |
| Calibration models and target tooling | [Random-pattern targets](<../examples/opencv tools/random_pattern_calibration/README.md>) emit metric correspondences from partial views. [Capture-set audits](<../examples/opencv tools/calibration_capture_audit/README.md>) compare coverage, pose diversity and repeated fits with held-out target reprojection. [Calibrated measurement uncertainty](<../examples/opencv tools/measurement_uncertainty/README.md>) propagates correlated pinhole, pose and pixel errors. [Wide-angle object pose](<../examples/opencv tools/wide_angle_pose/README.md>) checks fisheye and omnidirectional pose in source pixels. [Relative pose and sparse reconstruction](<../examples/OpenCV Python Samples/essential_matrix_reconstruction/README.md>) recovers a calibrated two-view pose and cloud from image matches. Further fisheye/omnidir fitting, multi-camera extrinsics and sparse bundle adjustment remain open. [Circle grid calibration](<../examples/opencv tools/circle_grid_calibration/README.md>) supports symmetric and staggered targets for planar mapping and lens fitting. [Lens correction maps](<../examples/opencv tools/lens_correction_maps/README.md>) exposes reusable pinhole undistortion and rectification maps in the graph. [Lens map displacement](<../examples/opencv tools/lens_map_displacement/README.md>) measures and visualizes correction magnitude, direction, and source coverage. [Lens map files](<../examples/custom tools/lens_map_files/README.md>) saves and reloads complete map pairs with output intrinsics. [Lens fit report](<../examples/opencv tools/lens_fit_report/README.md>) adds per-view reprojection RMS and native uncertainty estimates. |
| Depth and stereo | Alternative stereo algorithms and dense calibration evaluation. [RGB-D pose warping](<../examples/opencv tools/rgbd_pose_warp/README.md>) validates destination depth, color and occlusion (S3-76). [Metric depth encoding](<../examples/opencv tools/metric_depth_encoding/README.md>) qualifies typed uint16 round trips with error and clipping diagnostics (S3-75). [Sparse depth backprojection](<../examples/opencv tools/sparse_depth_backprojection/README.md>) lifts ordered pixels into metric camera XYZ and reports skipped requests (S3-74). [Time-of-flight cleanup](<../examples/custom tools/tof_depth_cleanup/README.md>) qualifies confidence and edge-aware rejection on synthetic RGB-D replay (S3-73). Stereo BM/SGBM supports [WLS confidence and left–right consistency](<../examples/opencv tools/stereo_confidence/README.md>). [Depth hole filling](<../examples/custom tools/depth_hole_filling/README.md>) and [confidence-weighted depth smoothing](<../examples/opencv tools/depth_smoothing/README.md>) are available. |
| Point cloud and reconstruction | The [point-cloud API audit](opencv-scope-map.md#point-cloud-and-mesh-api-families) tracks native and fallback paths for import/export, indexing, sampling, segmentation, plane fitting, registration and hypothesis ranking, mesh I/O, rasterization and bounded fusion. [Native XYZ line fitting](<../examples/opencv tools/cloud_line_fit/README.md>) supports robust axis fitting and preserves source row identity. Existing ICP, PPF, depth/point-cloud conversion and TSDF cover the baseline. |
| DNN task adapters | Multi-input model binding, dynamic shapes and batching, detection/rotated detection, NMS, semantic/instance masks, keypoints and OCR postprocessing, confidence calibration, portable preprocessing and CPU-vs-accelerator validation. Existing ONNX inference, classification and embeddings provide the base. |
| Classical ML | [OpenCV C-SVC training, prediction and model I/O](classical-ml.md) are available (S2-20), with six kernels, explicit class mappings, persisted normalization and checked image-feature contracts. An original local HOG study verifies disjoint held-out images after graph-native training and reload. Remaining work includes reusable K-means prediction, KNearest, trees/forests, boosting, EM, regression, one-class models and broader dataset evaluation. [Numeric K-means fitting](<../examples/opencv tools/kmeans/README.md>) is available. |
| Media and image formats | [Source-over alpha composition](<../examples/opencv tools/alpha_composition/README.md>) (S1-132) handles straight/premultiplied layers, association-aware chaining, external alpha, typed/color conversions and selected background-preserving composition. [Paired-frame interpolation](<../examples/opencv tools/frame_interpolation/README.md>) (S1-130) uses bidirectional flow and validated inverse remaps, reports support and explicit hole fill, and carries compatible media/explicit timestamps and both source identities. [Packed MIPI sensor frames](<../examples/opencv tools/packed_raw_sensor/README.md>) (S1-127) unpack RAW10/12 with explicit strides, headers, bit alignment and optional pixel frames. Metadata-aware Bayer processing follows integer crops/flips/rotations. [High-bit-depth codecs](<../examples/opencv tools/high_bit_depth_codecs/README.md>) (S1-126) provide exact PNG/JP2 uint16 round trips, explicit lossless/lossy JP2 modes and PNG filter/buffer controls. [Floating-point codecs](<../examples/opencv tools/float_image_codecs/README.md>) preserve TIFF float32/64 precision and qualify Radiance RGBE loss; EXR remains unqualified on this build (S1-125 partial). [Bayer demosaicing](<../examples/opencv tools/bayer_demosaicing/README.md>) supports four tile patterns, three interpolation modes, and crop parity. [In-memory PNG and JPEG](<../examples/opencv tools/in_memory_image_codecs/README.md>) provide typed packets and explicit compression settings. [TIFF page replay](<../examples/opencv tools/tiff_page_sequence/README.md>) emits ticketed pages from a multipage file. [Multipage TIFF output](<../examples/opencv tools/multipage_tiff_output/README.md>) writes ordered lossless image batches. [Raw YUV decoding](<../examples/opencv tools/raw_yuv/README.md>) handles seven packed 8-bit 4:2:0 and 4:2:2 layouts. [Image metadata and EXIF orientation](<../examples/opencv tools/exif_orientation/README.md>) report decoded chunk types and selected EXIF fields and can orient JPEG/PNG inputs. Metadata writing, other sensor formats, and additional codecs and numerical formats remain open. |

[Feature covariance and Mahalanobis distance](<../examples/opencv tools/feature_covariance/README.md>) cover joint variation and numeric outlier checks.
[Solve linear system](<../examples/opencv tools/linear_system/README.md>) provides exact and least-squares
solutions with multiple observation columns, numerical rank, and residuals.
[Solve linear program](<../examples/opencv tools/linear_program/README.md>) optimizes continuous
nonnegative variables with linear constraints and emits solver status and constraint slack.
[Solve polynomial roots](<../examples/opencv tools/polynomial_roots/README.md>) supports analytic real
roots through degree three, iterative complex roots, and relative residual judgments.
[Multiply matrices](<../examples/opencv tools/matrix_multiply/README.md>) applies weighted real matrix
products with an optional addend and independent transposition controls.
[Invert matrix](<../examples/opencv tools/matrix_inverse/README.md>) supports LU, Cholesky and SVD
with numerical rank, reciprocal conditioning, and determinants for square matrices.
[Singular value decomposition](<../examples/opencv tools/matrix_svd/README.md>) exposes the spectrum,
thin or full factors, low-rank reconstruction and relative truncation error.
[Eigendecomposition](<../examples/opencv tools/matrix_eigen/README.md>) exposes symmetric and
nonsymmetric real eigenpairs, numerical basis rank, and residual checks.
[Check image samples](<../examples/opencv tools/image_validity/README.md>) reports nonfinite and
out-of-range pixels with source-aligned masks, a first location, and a fraction limit.
[Replace nonfinite samples](<../examples/opencv tools/nonfinite_replacement/README.md>) repairs
NaN and signed infinity by channel, preserves the image encoding and depth units,
and emits a mask of changed pixels.
[Join images](<../examples/opencv tools/join_images/README.md>) builds horizontal or vertical
comparison views with padding and per-panel coordinate context.
[Paste image patch](<../examples/opencv tools/paste_patch/README.md>) performs a masked
copy at a canvas offset and reports both rectangles and the copied pixels.
[Subpixel patch extraction](<../examples/opencv tools/subpixel_crop/README.md>) samples a
rectangular patch at a fractional center and preserves coordinate provenance.
[Hough lines from points](<../examples/opencv tools/point_set_lines/README.md>) finds lines
from sparse coordinates and exposes vote counts for collection sorting.
[Hough polar lines](<../examples/opencv tools/hough_polar_lines/README.md>) supports binary
and intensity-weighted raster voting with masks and regions.
[Fast line detection](<../examples/opencv tools/fast_line_detection/README.md>) emits directed segments and sortable geometry from intensity images or precomputed edge maps.
[DAISY descriptors](<../examples/opencv tools/daisy_descriptors/README.md>) sample
local gradient histograms on a grid or at wired keypoints for L2 matching.
[L0 image smoothing](<../examples/custom tools/l0_smoothing/README.md>) compares SciPy and OpenCV DCT on a known 16-bit step.
[Recursive gradients](<../examples/opencv tools/recursive_gradients/README.md>) compare signed edge responses on both axes.
[Find contour ellipses](<../examples/opencv tools/contour_ellipses/README.md>) routes normalized fits through collection filters and region creation.
[Fast Hough lines](<../examples/opencv tools/fast_hough_lines/README.md>) turns accumulator peaks into source-image lines.
[Structured forest edges](<../examples/opencv tools/structured_edges/README.md>) publishes a pinned model's thinned responses and orientations.
[EdgeBoxes proposals](<../examples/opencv tools/edge_boxes/README.md>) ranks image-space boxes from those responses or Canny and Sobel fields.
[Binary line descriptors](<../examples/opencv tools/line_descriptors/README.md>) keeps source endpoints with Hamming matches.
[Grid motion filtering](<../examples/opencv tools/grid_motion/README.md>) retains spatially consistent ORB matches before affine fitting.
[Binary patch descriptors](<../examples/opencv tools/binary_patch_descriptors/README.md>) Compare native LATCH, BEBLID and TEBLID matches on the same transformed ORB keypoints.
[Harris-Laplace interest points](<../examples/opencv tools/harris_laplace/README.md>) Measure corner repeatability and detected scale after doubling an image.
[Shape context contour comparison](<../examples/opencv tools/shape_context/README.md>) Compare a reference silhouette, a mild deformation and a different shape against one limit.
[Ranked Hausdorff contour distance](<../examples/opencv tools/hausdorff_distance/README.md>) Measure known translation and compare full-rank and 90th-percentile response to a tab.
[Thin-plate spline registration](<../examples/opencv tools/thin_plate_spline/README.md>) Warp a deformed plate and inspect independent held-out landmarks and image error.

[Adaptive foreground models](<../examples/opencv tools/adaptive_foreground_models/README.md>) Compare MOG, GMG and CNT on the same empty-conveyor clip, including warmup and each model's recovery.
[Motion history and direction](<../examples/opencv tools/motion_history/README.md>) Measure per-pixel age and timed decay while a part moves first rightward and then downward.

[Edge-aware flow from image matches](<../examples/opencv tools/edge_aware_matches/README.md>) Interpolate sparse point pairs and verify opposing displacements across a known seam.

[Trimap alpha matting](<../examples/custom tools/trimap_matting/README.md>) Recover soft opacity from foreground and background seeds and compare against analytic truth.
[Retina contrast and motion](<../examples/opencv tools/retina_preprocessing/README.md>) Inspect native detail and motion responses to an exposure step and part movement.
[BM3D denoising](<../examples/opencv tools/bm3d_denoising/README.md>) Compare a noisy step edge, the hard-threshold estimate and the Wiener result.
[Durand HDR tone mapping](<../examples/opencv tools/durand_tonemap/README.md>) Compare local and global display mapping on three textured bands with known radiance.

[Learned white balance](<../examples/opencv tools/learned_white_balance/README.md>) Compare a pinned embedded model with a neutral reference under three different casts.
[Oil painting texture smoothing](<../examples/opencv tools/oil_painting/README.md>) Compare native gray-intensity grouping with Gaussian smoothing and verify selected writes on a textured two-color surface.
[Percentile white balance](<../examples/opencv tools/percentile_white_balance/README.md>) Compare native histogram and exact percentile fits on a cast step chart with clipped tails.

[Native text components and groups](<../examples/opencv tools/native_text_regions/README.md>) Find and group contrast-varied printing and compare the boxes with independent glyph bounds.

[Pei–Lin affine shape normalization](<../examples/opencv tools/peilin_normalization/README.md>) Align independently rasterized affine-equivalent silhouettes and measure their overlap.
[Fuzzy filtering and inpainting](<../examples/opencv tools/fuzzy_restoration/README.md>) Compare smoothing and three bounded repair modes on a ramp with known noise and missing pixels.
[Hierarchical feature-selection segmentation](<../examples/opencv tools/hfs_segmentation/README.md>) Separate two textured panels and feed the integer label map into region measurements.

[Multiscale mapper registration](<../examples/opencv tools/mapper_registration/README.md>) Refine a coarse similarity estimate and check reference-grid residual and source-coordinate maps.
[BIMEF low-light enhancement](<../examples/opencv tools/low_light_enhancement/README.md>) Compare automatic and fixed exposure with gamma using shadow contrast, noise and saturation.

[BoostDesc matching](<../examples/opencv tools/boost_descriptors/README.md>) Compare BGM, BinBoost and LBGM on a rotated, scaled and relit reference pair.
[VGG and LUCID texture descriptors](<../examples/opencv tools/texture_descriptors/README.md>) Compare VGG float and byte descriptors with LUCID color descriptors on a known shift and relighting.

[Synthetic background sequences](<../examples/opencv tools/synthetic_background_sequence/README.md>) Replay 24 ticketed frames and compare thresholded foreground against exact native masks.
[Robust correspondence interpolation](<../examples/opencv tools/ric_correspondences/README.md>) Recover a known motion seam from noisy correspondences and mask unsupported pixels before warping.
[Variance-adaptive edge smoothing](<../examples/opencv tools/variance_smoothing/README.md>) Measure flat-area noise and step contrast against a clean reference and a Gaussian comparison.
[Edge Drawing paths and primitives](<../examples/opencv tools/edge_drawing/README.md>) Trace ordered paths, filter lines by geometry and inspect circle and ellipse fits on a known plate.
[Tree-based Morse region repeatability](<../examples/opencv tools/tbmr_repeatability/README.md>) Compare TBMR and MSER centers and size ratios on a nested region target resized by 1.5×.
[Classical multi-frame super-resolution](<../examples/custom tools/multi_frame_super_resolution/README.md>) Reconstruct a 2× image from five shifted observations and measure error against bicubic and known truth.
[Fourier contour alignment](<../examples/opencv tools/fourier_contours/README.md>) Align a rotated and scaled outline, then reject an altered outline using a residual limit.
[Sparse RLOF point tracking](<../examples/opencv tools/sparse_rlof/README.md>) Recover a known translation from wired points and reject inconsistent tracks on an occluded version.
[Joint color template matching](<../examples/opencv tools/color_template/README.md>) Locate the correct color insert among equal-luminance shapes and withhold the pose for the wrong color.
[Local-contrast edges under uneven lighting](<../examples/opencv tools/local_contrast_edges/README.md>) Check boundary precision and continuity against known geometry and a standard Canny baseline.
[Radon angular projection](<../examples/opencv tools/radon_projection/README.md>) Recover stripe directions and offsets or inspect a slanted edge from the native sinogram.
[Bilateral texture smoothing](<../examples/opencv tools/bilateral_texture/README.md>) Measure surface texture reduction, edge position and selected writes on a known step.
[ScanSegment superpixels](<../examples/opencv tools/scan_superpixels/README.md>) Segment a synthetic panel, measure boundary recall and recover a mask from selected labels.
[PCT texture signatures and SQFD](<../examples/opencv tools/pct_texture_signatures/README.md>) Build seeded position, color and texture signatures and judge a normal patch and a directional defect.
[LOGOS visual-word matching](<../examples/opencv tools/logos_visual_words/README.md>) Verify geometric support for a translated part and reject a look-alike with a shared visual vocabulary.
[Stroke-width text detection](<../examples/opencv tools/stroke_width_text/README.md>) Find grouped text boxes in both polarities and reject isolated strokes on the same synthetic plate.
[Native HMM OCR](<../examples/opencv tools/native_hmm_ocr/README.md>) Read pinned single-word crops with native path scores, source bounds and strict lexicon judgment.
[Appearance-assisted contour comparison](<../examples/opencv tools/shape_context_appearance/README.md>) Compare matching and altered markings on two panels with the same geometric deformation.
[Saved image hash catalogs](<../examples/opencv tools/image_hash_catalog/README.md>) Build a catalog with stable IDs and search it using method-specific scores and rejection limits.
[BING objectness proposals](<../examples/opencv tools/bing_objectness/README.md>) Compare the model order and raw-score order on a three-part scene with known boxes.
[Single-frame Retina tone mapping](<../examples/opencv tools/retina_tonemap/README.md>) Compare a 16-bit plate against linear conversion using known marks, clipping and false-edge controls.
[Register images from matched lines](<../examples/opencv tools/line_registration/README.md>) Fit a source-to-reference transform from fragmented lines and verify five held-out marks.
[Fuzzy restoration with support masks](<../examples/opencv tools/fuzzy_support/README.md>) Resume a partial masked repair and verify that original measured pixels stay unchanged.
[Fit correction from measured Lab and wide-gamut RGB](<../examples/opencv tools/measured_color_reference/README.md>) Fit from D50 Lab and linear Adobe RGB references and score held-out color patches.
[Verify a saved color correction profile](<../examples/opencv tools/verify_color_profile/README.md>) Verify a checksum-bound profile on separate stable and drifted chart captures.
[Spatial texture covariance](<../examples/custom tools/spatial_texture_covariance/README.md>) Compare sliding patch covariance on normal and directionally defective textures.
[Run-length binary morphology](<../examples/custom tools/run_length_morphology/README.md>) Compare sparse opening with dense OpenCV and check that the decoded result matches exactly.
[Tesseract OCR on printed labels](<../examples/Optional packages/Tesseract/README.md>) Read six words from three detected labels and report confidence and source-image boxes.
[PCAFlow and SimpleFlow](<../examples/opencv tools/pca_simple_flow/README.md>) Compare pixel displacement and round-trip agreement on a known image translation.
[Sparse-to-dense optical flow](<../examples/opencv tools/sparse_to_dense_flow/README.md>) Compare grid spacing and smoothing at a known boundary between opposing motions.
[Motion saliency](<../examples/opencv tools/motion_saliency/README.md>) Compare native Bin Wang and Retina transient masks during warmup, part motion and exit.
[Static saliency maps](<../examples/opencv tools/static_saliency/README.md>) Compare spectral residual and fine-grained maps and masks with a known part silhouette.
[Clip line segments](<../examples/custom tools/clip_line_segments/README.md>) trims measured
lines to image or rectangular region bounds and measures the visible span.
[Hough circle collections](<../examples/opencv tools/hough_circle_collections/README.md>) expose
native strengths for Gradient and Gradient ALT and support radius filtering.
[Polar image warp](<../examples/opencv tools/polar_image_warp/README.md>) unwraps circular
features onto linear or semilog grids, tracks source coverage, and can rewrap
an intact grid into its original frame.
[Tile image](<../examples/opencv tools/tile_image/README.md>) repeats full images in a grid
with compact layout data and source-frame provenance.
[Transpose image](<../examples/opencv tools/transpose_image/README.md>) swaps image axes
with exact main- or anti-diagonal reflection and coordinate mapping.
[Route image channels](<../examples/opencv tools/route_channels/README.md>) copies, reorders,
and duplicates channels across matching input images, with optional zero fill.
[Labeled distance transform](<../examples/opencv tools/labeled_distance/README.md>) computes
pixel distances, nearest-seed labels, and a mask for one selected zone.
[Masks from signed labels](<../examples/opencv tools/label_masks/README.md>) shows exact
pixel comparisons and inclusive ranges on int32 segmentation outputs.
[Blend with weight maps](<../examples/opencv tools/blend_weight_maps/README.md>) blends aligned
images using pixel weights and optional mask and region selection.
[Gram matrix](<../examples/opencv tools/gram_matrix/README.md>) computes row or column dot products
with optional centering, reusable offsets, and sample or population normalization.
[Find nearest rows](<../examples/opencv tools/nearest_rows/README.md>) adds exact top-K feature-table
search, candidate masks, mutual nearest matching, and numeric or packed-byte distances.
[Sort numeric table](<../examples/opencv tools/numeric_table_sort/README.md>) ranks whole records or
individual columns and rows, preserving input order for ties and returning source indices.
[Cartesian and polar fields](<../examples/opencv tools/polar_fields/README.md>) convert in both directions and preserve angle units.
[Iterative phase correlation](<../examples/opencv tools/iterative_phase_correlation/README.md>)
estimates subpixel translation and emits a correction for the moving image.
[Matched-feature translation](<../examples/opencv tools/translation_registration/README.md>)
fits a translation with RANSAC or LMeDS and reports per-pair residuals.
[Packed remap coordinates](<../examples/opencv tools/packed_remap/README.md>) supports nearest
and subpixel fixed-point maps and retains lens correction provenance.
[Checkerboard capture quality](<../examples/opencv tools/chessboard_quality/README.md>)
measures edge width and brightness in both board directions.
[Paired Sobel and derivative-fed Canny](<../examples/opencv tools/canny_derivatives/README.md>) expose signed gradients and accept custom derivative fields.
[Scale absolute to 8-bit](<../examples/opencv tools/scale_absolute/README.md>) applies gain
and offset in stored units, saturates large magnitudes, and supports mask and
region selection.
[Principal components](<../examples/opencv tools/principal_components/README.md>) supports fitted dimensionality reduction and reconstruction.

## P3 — Specialized families

| Family | Outstanding capability |
| --- | --- |
| Photo and exposure | Decolorization, motion deblur, `xphoto` white-balance variants and learning-based super-resolution. Exposure stacks support MTB alignment, Mertens fusion, Debevec and Robertson response calibration and HDR merge, and four tone-mapping operators. Seamless clone and edge-aware photo filters have blocks. |
| Recognition | [WeChat QR](<../examples/opencv tools/wechat_qr/README.md>) compares model-free decoding and pinned ONNX models on tiny and low-contrast labels. QR encoding, multiple-code layout, cascade and HOG detector workflows, saliency, line descriptors, image retrieval/vocabulary and OpenCV-specific OCR variants. Face-specific models are outside the inspection baseline. |
| Sequence | Additional tracker families, controlled native background sequence generation, and advanced video stabilization. |
| Geometric utilities | Expanded robust estimators, graph matching, rectification variants, affine-invariant feature variants, panorama detail steps and coordinate-space diagnostics. |
| Diagnostics and visualization | Display overlays as reusable blocks, density maps, 3D axes and camera frusta, disparity confidence views and inspection measurement plots. Review feature matches draws inlier and outlier layers on a comparison canvas. [Colorize scalar image](<../examples/opencv tools/colorize_scalar/README.md>) provides built-in or custom palettes, fixed and automatic ranges, and invalid-pixel masking. |
| Contrib and domain tools | Fuzzy and bioinspired processing, structured-light modes beyond Gray code, saliency, radial-variance and color-moment hashing, and optional SfM, mesh/visualization and hardware-specific modules where the Python build supplies them. |

## P4 — Infrastructure and build-dependent features

- CUDA/OpenCL/UMat acceleration, hardware decoder/encoder backends, camera
  device controls, DNN targets, and alternate runtimes require explicit build
  probes and end-to-end measurements.
- OpenCV.js/WebAssembly and compiled ToolBlocks belong to the
  [execution roadmap](opencv-backend.md).
- Drawing helpers, matrix constructors, getters/setters, serializers, backend
  controls and overloaded aliases generally belong inside higher-level nodes.
  Wheel bindings do not establish device support or calibration accuracy.

## Exact callable inventory

The [binding inventory](opencv-bindings.tsv) includes functions, classes and
public methods declared on those classes. Filter by priority and
`no static reference` to find candidates. `literal reference` means a
`cv2.…` expression occurs in application source. `method name only` means
the method name occurs somewhere in application source and may have a
different owner. `alias_of` identifies bindings that point to the same
Python object and the corresponding methods. The scan cannot decide whether a
reference is internal, configurable on a graph, dynamically resolved, or
equivalent to a tool already built from other primitives. The prioritized
tables above make that distinction for the main workflows.

Run `python scripts/opencv_binding_inventory.py` from the repository using its
pinned environment to refresh the TSV. Add `--check` to verify it. Constants,
private symbols and Python helper modules are omitted. OpenCV features absent
from this wheel must be evaluated against the intended distribution separately.
See the [OpenCV 5 documentation](https://docs.opencv.org/5.0/).

## Available code readers

**Read QR codes** supports multi, single and curved QR modes. **Read linear
barcodes** exposes native detector scales, gradient/downsampling thresholds
and optional super-resolution model files. Both take uint8 images with
optional masks and regions. Keep the full code and its quiet zone inside the
selection. Both return decoded text, symbology, original image-space corners,
center, count and an optional overlay. A minimum read count can fail the block
and report a reason. The automated fixtures decode QR and EAN-13. Supported
linear symbologies and decode behavior depend on the OpenCV implementation.
See the [OpenCV barcode documentation](https://docs.opencv.org/5.0/main_modules/objdetect_barcode.html).


## Available segmentation and comparison tools

**Seeded flood fill** returns a mask, area and bounds. It supports fixed
or floating intensity tolerances, 4/8-connectivity and a mask or region
that acts as a barrier. **Marker-controlled watershed** accepts a uint8
seed mask or a nonnegative int32 label image. It returns labels, a boundary
mask and a mask for one selected label or all foreground labels.
**Watershed seeds from distance peaks** converts a binary foreground mask
into int32 markers. It uses label 1 for known background, label 0 for
unassigned pixels and labels 2 and up for foreground peaks. Connect
`markers` to **Marker-controlled watershed**, select `labels` as the
marker mode and set the background label to 1. Connect the original
grayscale or color image to the watershed image input.
**Watershed seeds from points** and **Watershed seeds from masks** construct the
same label map from manually or programmatically selected cores. The watershed
block includes a color preview and a per-label foreground area table.
See the [OpenCV distance-transform watershed tutorial](https://docs.opencv.org/5.0/tutorials/imgproc/imgtrans/distance_transformation/distance_transform.html).
**Morphological reconstruction** propagates a monochrome marker under
an upper image bound by dilation or above a lower bound by erosion.
It reports the number of geodesic steps and withholds the image when
the iteration limit is reached before convergence.
**GrabCut foreground** accepts a rectangle, a binary probable-foreground mask
or native four-state markers. It initializes a new model for each activation.
**GrabCut seeds from masks** builds those markers from aligned binary masks.
Any nonzero pixel selects the class of its input. Unmarked pixels start in
the configured probable class. Definite masks override probable masks.
A foreground and background overlap at the same certainty is an error.
Connect **Markers** to GrabCut's **Markers** input and select **Labels** mode.
The builder reports each class count and can emit a color preview.
[OpenCV GrabCut reference](https://docs.opencv.org/5.0/main_modules/imgproc_segmentation.html)
**Find quadrilateral in mask** checks outer contours in descending area.
It requires a convex four-vertex approximation and can reject contours
near the image edge or whose area changes too much during approximation.
It outputs clockwise corners starting at the smallest x+y, with an upper
corner chosen on a tie. This is an image-space order. Use a separate
orientation cue when the part can appear upside down.
Connect **Corners** to **Transform from control points** with a known
destination rectangle, then warp the original image with **Warp perspective**.
Expose **Result graphics** and use **Overlay result graphics** to review
the numbered corners.
**Thin binary mask** exposes Zhang–Suen and Guo–Hall skeletonization.
The optional scikit-image blocks expose Zhang, Lee, Guo–Hall, and medial-axis
skeletonization, plus length-based pruning of terminal branches. See the
[skeleton pruning example](<../examples/skimage tools/skeleton_pruning/README.md>).
**Fill holes in a binary mask** fills enclosed background components, with an
optional maximum hole area and configurable background connectivity.

**Compute image hash** wraps OpenCV average, perceptual, block-mean,
and Marr–Hildreth binary hashes. Use **Compare image hashes** to count
differing bits between matching methods and settings. The distance check
can accept near-duplicate frames. Crop upstream to compare one region,
and choose the bit limit using examples from the job.
[OpenCV image hashing API](https://docs.opencv.org/5.0/extra_modules/img_hash.html)

**Measure BRISQUE quality** uses a local OpenCV SVM model and its matching
range file. It reports a 0–100 score, with lower values indicating better
quality according to the model. An optional maximum score checks the
capture. Use an upstream crop to score an inspection window. Compare
scores for similar scenes and resolutions with the same model.
[OpenCV image quality API](https://docs.opencv.org/5.0/extra_modules/quality.html)

**Compare image quality** compares two registered images using SSIM, PSNR or
MSE and an optional pass threshold. A region or mask selects pixels for the
score. SSIM uses neighborhoods from the full images, so nearby unselected
pixels can affect a selected pixel's similarity. SSIM and MSE return full
maps. The score uses equal weighting across selected pixels and channels.


## Available template matching

**Find template instances** searches for fixed-scale, fixed-orientation
copies with a normalized matching method, minimum score, result limit,
overlap suppression and optional mask/region inputs. It returns ranked
bounds, centers, scores and a list of center poses. The pose list connects
directly to **Inspect each pose in parallel**. Open the [25-part example](<../examples/opencv tools/template_instances/template_instances.json>)
or run it with `opencv-dataflow-run "examples/opencv tools/template_instances/template_instances.json"`.


## Available histogram and shape measurements

**Compare histograms** accepts matching Histogram outputs and offers all six
OpenCV comparison metrics, optional count normalization, per-channel results
and a threshold on the mean or worst channel. Use identical bin edges and
ranges in both source histograms. **Histogram backprojection** maps one
modeled channel to a float32 image of per-pixel weights. It supports an
optional region or mask, uniform histogram bins, and peak, probability or
raw-count weighting. Convert the reference and sample channels to the same
numeric scale before comparing or backprojecting.
See the [OpenCV backprojection tutorial](https://docs.opencv.org/5.0/tutorials/imgproc/histograms/back_projection/back_projection.html).

**Fit line, ellipse or enclosing circle** fits points or one detected object.
It reports image-space geometry and root mean squared distance to the fitted
boundary, with an optional residual tolerance. Circle mode returns the
smallest enclosing circle.
[Region from fitted shape](<../examples/custom tools/fitted_shape_region/README.md>) turns
ellipse or enclosing-circle fits into reusable image selections with an axis margin.

**Compare contours (Hu moments)** measures similarity between ordered point
lists or selected contour/blob collection items. **Contour hull and convexity
defects** reports hull vertices, solidity and concavity depths from a
whole-pixel contour. **Test points against contour** classifies points as
inside, on the edge or outside, and can filter them by signed distance to the
boundary. See the [OpenCV shape-analysis reference](https://docs.opencv.org/5.0/main_modules/geometry_shape.html).

[Fit circle or arc](<../examples/opencv tools/circle_arc_fitting/README.md>)
(S1-134) fits geometric circles to ordered image points or selected contour/blob
boundaries, using normalized CPU least squares and optional RANSAC consensus.
It reports radial error, signed arc sweep, observed angular envelope, gap/order
checks, numerical conditioning and conditional radial-noise uncertainty. Short
or unstable support withholds primary geometry; arc order and RMSE have separate
judgments. Masks/regions, mapped image frames, tickets, original pixels and
pyramid context are retained. Geometric circles feed **Region from fitted shape**.
The original noisy/outlier and short-arc projects compare independent polar truth.
This solves a different problem from the native minimum enclosing circle.

Connect the fitting **Image** and a same-ticket **Reference pose** to measure
the distance between the taught origin and the fitted center. **Maximum center
offset** sets an inclusive limit in fitting-grid pixels. A negative limit keeps
the measurement available with no center-position judgment. The report keeps
signed X/Y displacement and Euclidean distance when the fit qualifies.
[VisA PCB fitted rim replay](../examples/applications/pose_inspection/README.md#check-the-fitted-center-against-the-taught-datum).

In a two-object fixture with one hole, the pinned OpenCV 5.0.0
`findContoursLinkRuns` binding reported the hole contour without a parent link.
The standard contour path remains the supported option for hierarchy.
[Approximate convex contour](<../examples/opencv tools/convex_contour_approximation/README.md>)
exposes fixed-side reduction with an added-area budget and verifies enclosure.

[Rasterize contours with holes](<../examples/opencv tools/contour_rasterization/README.md>)
(S1-133) converts contour or blob collections to binary masks. Select by current
index or detection ID and keep descendant holes/islands. Independent subtrees
union; explicit solid and even-odd modes support other polygon semantics.
Missing or inconsistent hierarchy links raise validation errors. Filled and
outline modes expose binary connectivity, fixed-point precision, offsets,
mask/region clipping and optional pixel-count judgments. Collection origins,
frames, tickets and pyramid context are retained; the optional source image
keeps its pixels, depth and encoding. Original cutout references verify exact
topology and selected areas. This is a raster mask, not fractional alpha coverage.

[Rasterize open polylines](<../examples/Simple Plugins/laser_profile/wheelset_centerlines/README.md>)
uses `polylines` to place measured pixel paths on a binary mask while preserving
gaps between fragments. The wheelset replay uses the mask to compare the fit
with published centerline labels in the original image grid.


## Available alignment and restoration

**Align images (ECC)** registers a sample to a reference with single-scale or
multiscale enhanced correlation. It exposes translation, rigid, affine and
homography models, optional masks for both frames, an optional initial
transform and a minimum coefficient. It emits the aligned image and the
sample-to-reference transform. The inverse mapping is available on its
geometry output.

Import the [Registered defect inspection ToolBlock](../examples/user_tools/registered_defect_inspection/registered_defect_inspection.toolblock.json)
to align a sample to a known-good reference, threshold the absolute
difference and report connected defects. Its optional region is in reference
coordinates. The included settings use translation, a residual threshold of
35 intensity levels and a minimum defect area of 12 pixels. Tune these
settings in the nested graph for your images.

**Non-local means denoise** offers channel-based and luminance/chroma modes.
A region or mask limits where denoised pixels are written. **Inpaint selected
pixels** reconstructs a masked area from neighboring pixels with Telea or
Navier–Stokes.


## Fixture pose inspection

**Verify fixture poses** assigns each measured pose to a nonoverlapping pocket
using its image-grid origin. It checks occupancy and orientation, with optional
projected footprint clearance. Add an `expected_origin` in `[x, y]` pixels
inside a slot to check how far the measured part sits from that taught origin.
Set **Position tolerance** to the maximum Euclidean offset. A slot without a
taught origin keeps its existing checks. The report gives signed offsets and
separate position and clearance results.
[Photographed part seating replay](../examples/applications/tray_orientation/README.md#verify-where-the-part-sits-in-its-pocket).

## Defect area and dimensions

**Compare mask boundaries and area** measures missing and extra foreground
on aligned masks. Its connected-component limits can judge both area and the
width or height of each patch's image-axis bounding box. Set **Maximum missing
component size** and **Maximum extra component size** as `[width, height]`
in current-grid pixels. Set an axis to `-1` to omit that check. Limits include
their endpoints. **Area basis** selects all differences or only those beyond
the boundary tolerance. **Connectivity** determines when pixels belong to
the same patch.
[Equal-area VisA PCB replay](../examples/applications/pcb_local_mask_inspection/README.md#reject-long-defects-with-a-small-area).

## Available conveyor pick selection

**Select pick candidate** accepts the match records from shape, texture or
fixed-scale template matching. It projects a configured part rectangle and
clearance margin around each pose. Candidates can be rejected for a low
score, an out-of-range angle, a center outside the pick region, a clearance
rectangle outside the image, or interference with another detected part.
An optional uint8 mask adds obstacle evidence outside the candidate's own
footprint. Other supplied detections contribute obstacle footprints even
when their scores or angles make them ineligible for selection.

The block returns one pose, eligible count, per-candidate rejection reasons
and an optional overlay. Ranking uses the configured image-space downstream
vector or the match score, with stable input order as the final tie breaker.

Supply **Observed** with a same-ticket uint8 validity mask to measure how much
of each clearance ring was observed. Nonzero pixels are observed. Set
**Minimum observed ring fraction** to an inclusive lower bound or zero to
disable the judgment. Missing evidence fails a candidate when the bound is
positive. The **Occupancy** mask still counts obstacles independently.
[Conveyor clearance evidence replay](../examples/applications/conveyor_pick/README.md#require-observed-clearance-before-ranking).
The [conveyor pick example](../examples/applications/conveyor_pick/conveyor_pick.json) supplies a
synthetic obstacle mask and runs with
`opencv-dataflow-run examples/applications/conveyor_pick/conveyor_pick.json`. The check measures visible
image-plane clearance. Depth, gripper reachability and swept-volume collision
checks remain separate work.


## Available bead and mask clearance checks

**Paired-edge bead calipers** samples parallel intensity scans and finds
opposing edges around a bright or dark bead. Set the scan endpoints across
the expected bead and the span along it. An optional pose makes the scans
follow the part. Width and center offset are measured in image pixels
without a pose and in local pose pixels with a pose. Edge coordinates are
always reported in the working image.

The block checks minimum edge gradient, width, center offset, passing-scan
fraction and the longest run of missing scans. A mask or region must cover
the full scan, including any interpolation neighbors that contribute.
Set **Target center offset** to a signed distance from the scan midpoint.
Positive offsets run toward End. **Max center offset** sets the allowed
absolute error around that target. The measurement rows expose width and
center tolerance separately. [Real weld position replay](../examples/applications/bead_calipers/README.md#check-where-the-bead-was-deposited)

Missing scans, including scans outside the image or selection, count
toward the gap. **Maximum rejected run** independently limits consecutive
scans that did not pass, including missing measurements and measured width
or center failures. A passing scan ends a run. The limit is inclusive, and
`-1` disables that judgment. The `longest_rejected_run` output remains
available. [Weld rejected-run replay](../examples/applications/bead_calipers/README.md#reject-clusters-of-out-of-tolerance-scans).

The [caliper example](../examples/applications/bead_calipers/bead_calipers.json) measures
a 126-pixel synthetic strip and runs with
`opencv-dataflow-run examples/applications/bead_calipers/bead_calipers.json`.

**Inspect radial edges** samples outward from an image-space center or a
taught pose. It selects the first or strongest dark-to-bright or
bright-to-dark transition in a radial search interval. A separate radius
band judges the selected edge. A validity mask can withhold spokes with
incomplete evidence. [Photographed PCB opening replay](../examples/applications/pose_inspection/README.md#check-the-opening-rim)

**Mask clearance at reference** samples an exact Euclidean distance transform
at registered reference pixels. It reports missing foreground separately from
covered samples outside clearance limits. The distance is from pixel center to
nearest background pixel center, with a one-pixel background pad at image edges.
It estimates local margin in pixels around the expected path. Use paired-edge
calipers to measure edge-to-edge width. A mask or region limits sample locations
while retaining the full foreground neighborhood. The two output masks include
every affected sample. The review draws at most 256 points per status.

**Inspect path continuity** consumes an ordered Path intensity profile. It
checks a selected channel against an inclusive range, measures contiguous
out-of-range lengths in path pixels, and merges a gap across a closed path's
start. Each sample represents the interval between neighboring midpoints,
clipped at open endpoints. Unavailable samples split runs and are checked
separately. Gap lengths are estimates at the configured sampling resolution.
The gap list includes every run, while the overlay draws the 256 longest.

**Unwrap path strip** uses OpenCV remapping to straighten a band around an
open or closed path. Columns advance along the centerline, and rows sample
across its local normal. It emits a validity mask and X/Y source-coordinate
maps on a distinct strip grid. Invalid coordinates are -1 and invalid pixels
are zero. Closed paths include the closing segment without a duplicate end
column. Keep the strip narrow on tight bends to limit overlap. Along-step
spacing describes the centerline and cross-step spacing is in source pixels.

**Inspect strip width** measures the contiguous foreground run across each
column's nominal center. It needs an observed background sample on each side.
Masked samples and clipped edges are reported as unmeasurable, while observed
background at the center is reported as missing. Connect the strip sampling
data and validity mask for source-pixel widths. The width estimate is the
sample count times the cross-step. Coverage and width tolerance have separate
limits and ticket reasons.

**Map strip graphics to source** projects outlines, labels and markers
through the strip's X/Y maps into the original camera frame. It samples
outlines along their length and splits them at invalid map samples. The
output remains drawable objects for Overlay result graphics and filmstrip
review. Layers from a different frame or ticket and unsupported primitives
such as fills and arrows are counted as skipped.

**Group strip defects** turns adjacent columns of the same failure type
into runs with column ranges, lengths, and width extrema when available.
With strip sampling data, lengths follow the source centerline and runs of
the same type can span the start of a closed path. A minimum report length
filters short runs without changing the width verdict. Run graphics can be
mapped back onto the source image.

**Judge strip defects** checks the complete grouped report against per-kind
maximum run counts and lengths. Unlisted kinds have a zero-run limit. At
least one width must be measurable. Turn off **Enforce limits** on the width
block to let this policy supply the upstream verdict for Final ticket judgment.
Bind the policy's `limits` parameter to a versioned recipe field to switch
acceptance criteria without changing measurement or report settings.

**Rectify workplane** uses a planar calibration to produce a uniform physical
grid and a validity mask. Wire its scale to **Unwrap path strip** on that grid
and wire its validity mask to the strip's mask input. Strip width and defect
length then use the calibration's mm, cm, m or in units. The strip geometry
controls still use rectified pixels. Set the same units on **Judge strip
defects**. The perspective transform preserves the link to the camera grid
for overlays. This measurement applies on the calibrated plane.

**Validate planar calibration** measures held-out fiducial errors against a
fixed planar mapping. It checks both physical RMS and worst-point error and
emits the checked mapping only on pass. Connect that output to Rectify
workplane to withhold calibrated measurements when validation fails.

**Fit planar calibration** produces a planar mapping from ordered pixel and
physical references. It supports direct and robust homography fits and reports
fitting inliers and physical RMS. Configure ArUco IDs to establish point order.
Use distinct IDs for held-out validation before rectification.

**Inspect workplane rectangle** checks the long and short sides of a fitted
rectangle using the workplane's physical scale. Its optional long-axis check
is modulo 180 degrees and rejects ambiguous near-square fits. It withholds
numeric measurements if the footprint touches invalid coverage or the image
edge. The measured footprint can be drawn on the original camera image.

**Inspect planar point spacing** maps two detected points from the camera
grid through a planar calibration and checks their physical distance. It
withholds the distance when a usable pair is unavailable. It draws the
endpoints and dimension on the camera image without rectifying the image.
Both points must lie on the calibrated plane.

**Inspect workplane ellipse** checks the fitted minor and major diameters,
their difference, and the contour-to-ellipse RMS error in physical units.
Wire an ellipse from the shape fit and the image, scale and validity mask
from the same workplane. It withholds measurements if the fitted footprint
touches the workplane edge or invalid coverage.
