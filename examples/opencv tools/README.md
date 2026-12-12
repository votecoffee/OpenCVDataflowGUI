# OpenCV tools

These examples demonstrate OpenCV image/video processing, features, calibration,
restoration, ML and 3D operations. Short pipelines around an OpenCV module also
belong here: stitching, stabilization, Fourier filtering and channel routing
are library workflows even when several blocks cooperate.

Browse the [complete OpenCV example index](../README.md#opencv-tools). Each
folder explains the relevant project, controls, expected result and any optional
dependency or asset preparation. Lena examples retain their explicit download
step and the local image remains excluded from Git.

For a first introduction to running and editing graphs, use the
[Demos guided tour](../demos/README.md). [Custom tools](<../custom tools/README.md>)
contains project-defined inspection algorithms and other-library integrations.

[Gradient-based image quality](gradient_quality/README.md) compares aligned
clean, blurred, and noisy images using gradient similarity maps.

[Color and radial perceptual hashes](perceptual_descriptors/README.md) compare
a reference part with rotated, resized, and changed samples.

[Gray-world white balance](gray_world_white_balance/README.md) estimates gains
from saturation-filtered or selected neutral patches in 8-bit and 16-bit charts.

[Fast global smoother](fast_global_smoother/README.md) compares self-guided
and registered-guide filtering with a controlled noisy edge.

[Joint bilateral filtering](joint_bilateral_filter/README.md) uses a registered
8-bit guide to preserve a faint stripe in a noisy 16-bit image.

[Rolling guidance filtering](rolling_guidance_filter/README.md) compares one
and four passes on a textured plate with a cutout.

[Extended inpainting](extended_inpainting/README.md) compares three repairs against a known periodic texture and identifies the estimated pixels.

[DCT denoising](dct_denoising/README.md) checks noise reduction and edge retention using whole-frame and circle-limited writes.

[Fast line detection](fast_line_detection/README.md) measures three known edge orientations and sorts detected segments by length.

[Compact binary descriptors](compact_binary_descriptors/README.md) compare BRIEF and FREAK against a known translation.

[DAISY descriptors](daisy_descriptors/README.md) match two regular grids against a known translation and verify every pair.

[Dual TV-L1 flow](dual_tvl1_flow/README.md) compares consecutive-frame displacement and round-trip consistency against Farneback.

[DeepFlow](deepflow/README.md) measures a moving textured patch and compares visible and hidden points against independent occlusion labels.

[Dense RLOF](dense_rlof/README.md) compares fixed and cross support on a known color-image translation.

[WeChat QR](wechat_qr/README.md) compares standard QR, model-free WeChat and an optional pinned-model project on tiny and low-contrast labels.

[Fast bilateral solver](fast_bilateral_solver/README.md) Recover intensities 53 and 187 from sparse samples. The unsupported band keeps value 83.

[Adaptive manifold filtering](adaptive_manifold/README.md) Compare a registered guide with joint bilateral smoothing on a noisy 16-bit step.

[Weighted median filtering](weighted_median/README.md) Compare guide weights and sample exclusion. The damaged patch is recovered exactly.

[Anisotropic diffusion](anisotropic_diffusion/README.md) Compare iterations and edge sensitivity on a noisy target with a known 121-level step.

[Recursive gradients](recursive_gradients/README.md) Compare signed Deriche and Paillou responses at rising and falling edges along both axes.

[Find contour ellipses](contour_ellipses/README.md) Find three rotated ellipses in clutter and use the collection to filter and build a fitted region.

[Fast Hough lines](fast_hough_lines/README.md) Recover three source lines from accumulator peaks, then isolate the vertical line.

[Structured forest edges](structured_edges/README.md) Prepare the pinned reference forest and compare thinned responses with known boundaries.

[EdgeBoxes object proposals](edge_boxes/README.md) Rank proposals around two known parts and retain high-scoring rectangles for inspection.

[Binary line descriptors](line_descriptors/README.md) Match part edges across known rotation and translation and review both endpoints.

[Grid motion match filtering](grid_motion/README.md) Compare unfiltered and GMS-filtered ORB matches and affine fits on an occluded image pair.

[Binary patch descriptors](binary_patch_descriptors/README.md) Compare native LATCH, BEBLID and TEBLID matches on the same transformed ORB keypoints.

[Harris-Laplace interest points](harris_laplace/README.md) Measure corner repeatability and detected scale after doubling an image.

[Shape context contour comparison](shape_context/README.md) Compare a reference silhouette, a mild deformation and a different shape against one limit.

[Ranked Hausdorff contour distance](hausdorff_distance/README.md) Measure known translation and compare full-rank and 90th-percentile response to a tab.

[Thin-plate spline registration](thin_plate_spline/README.md) Warp a deformed plate and inspect independent held-out landmarks and image error.

[Adaptive foreground models](<adaptive_foreground_models/README.md>) Compare MOG, GMG and CNT on the same empty-conveyor clip, including warmup and each model's recovery.
[Motion history and direction](<motion_history/README.md>) Measure per-pixel age and timed decay while a part moves first rightward and then downward.

[Edge-aware flow from image matches](<edge_aware_matches/README.md>) Interpolate sparse point pairs and verify opposing displacements across a known seam.

[Retina contrast and motion](<retina_preprocessing/README.md>) Inspect native detail and motion responses to an exposure step and part movement.
[BM3D denoising](<bm3d_denoising/README.md>) Compare a noisy step edge, the hard-threshold estimate and the Wiener result.
[Durand HDR tone mapping](<durand_tonemap/README.md>) Compare local and global display mapping on three textured bands with known radiance.

[Learned white balance](<learned_white_balance/README.md>) Compare a pinned embedded model with a neutral reference under three different casts.
[Oil painting texture smoothing](<oil_painting/README.md>) Compare native gray-intensity grouping with Gaussian smoothing and verify selected writes on a textured two-color surface.
[Percentile white balance](<percentile_white_balance/README.md>) Compare native histogram and exact percentile fits on a cast step chart with clipped tails.

[Native text components and groups](<native_text_regions/README.md>) Find and group contrast-varied printing and compare the boxes with independent glyph bounds.

[Pei–Lin affine shape normalization](<peilin_normalization/README.md>) Align independently rasterized affine-equivalent silhouettes and measure their overlap.
[Fuzzy filtering and inpainting](<fuzzy_restoration/README.md>) Compare smoothing and three bounded repair modes on a ramp with known noise and missing pixels.
[Hierarchical feature-selection segmentation](<hfs_segmentation/README.md>) Separate two textured panels and feed the integer label map into region measurements.

[Multiscale mapper registration](<mapper_registration/README.md>) Refine a coarse similarity estimate and check reference-grid residual and source-coordinate maps.
[BIMEF low-light enhancement](<low_light_enhancement/README.md>) Compare automatic and fixed exposure with gamma using shadow contrast, noise and saturation.

[BoostDesc matching](<boost_descriptors/README.md>) Compare BGM, BinBoost and LBGM on a rotated, scaled and relit reference pair.
[VGG and LUCID texture descriptors](<texture_descriptors/README.md>) Compare VGG float and byte descriptors with LUCID color descriptors on a known shift and relighting.

[Synthetic background sequences](<synthetic_background_sequence/README.md>) Replay 24 ticketed frames and compare thresholded foreground against exact native masks.
[Robust correspondence interpolation](<ric_correspondences/README.md>) Recover a known motion seam from noisy correspondences and mask unsupported pixels before warping.
[Variance-adaptive edge smoothing](<variance_smoothing/README.md>) Measure flat-area noise and step contrast against a clean reference and a Gaussian comparison.
[Edge Drawing paths and primitives](<edge_drawing/README.md>) Trace ordered paths, filter lines by geometry and inspect circle and ellipse fits on a known plate.
[Tree-based Morse region repeatability](<tbmr_repeatability/README.md>) Compare TBMR and MSER centers and size ratios on a nested region target resized by 1.5×.
[Fourier contour alignment](<fourier_contours/README.md>) Align a rotated and scaled outline, then reject an altered outline using a residual limit.
[Sparse RLOF point tracking](<sparse_rlof/README.md>) Recover a known translation from wired points and reject inconsistent tracks on an occluded version.
[Joint color template matching](<color_template/README.md>) Locate the correct color insert among equal-luminance shapes and withhold the pose for the wrong color.
[Local-contrast edges under uneven lighting](<local_contrast_edges/README.md>) Check boundary precision and continuity against known geometry and a standard Canny baseline.
[Radon angular projection](<radon_projection/README.md>) Recover stripe directions and offsets or inspect a slanted edge from the native sinogram.
[Bilateral texture smoothing](<bilateral_texture/README.md>) Measure surface texture reduction, edge position and selected writes on a known step.
[ScanSegment superpixels](<scan_superpixels/README.md>) Segment a synthetic panel, measure boundary recall and recover a mask from selected labels.
[PCT texture signatures and SQFD](<pct_texture_signatures/README.md>) Build seeded position, color and texture signatures and judge a normal patch and a directional defect.
[LOGOS visual-word matching](<logos_visual_words/README.md>) Verify geometric support for a translated part and reject a look-alike with a shared visual vocabulary.
[Stroke-width text detection](<stroke_width_text/README.md>) Find grouped text boxes in both polarities and reject isolated strokes on the same synthetic plate.
[Native HMM OCR](<native_hmm_ocr/README.md>) Read pinned single-word crops with native path scores, source bounds and strict lexicon judgment.
[Appearance-assisted contour comparison](<shape_context_appearance/README.md>) Compare matching and altered markings on two panels with the same geometric deformation.
[Saved image hash catalogs](<image_hash_catalog/README.md>) Build a catalog with stable IDs and search it using method-specific scores and rejection limits.
[BING objectness proposals](<bing_objectness/README.md>) Compare the model order and raw-score order on a three-part scene with known boxes.
[Single-frame Retina tone mapping](<retina_tonemap/README.md>) Compare a 16-bit plate against linear conversion using known marks, clipping and false-edge controls.
[Register images from matched lines](<line_registration/README.md>) Fit a source-to-reference transform from fragmented lines and verify five held-out marks.
[Fuzzy restoration with support masks](<fuzzy_support/README.md>) Resume a partial masked repair and verify that original measured pixels stay unchanged.
[Fit correction from measured Lab and wide-gamut RGB](<measured_color_reference/README.md>) Fit from D50 Lab and linear Adobe RGB references and score held-out color patches.
[Verify a saved color correction profile](<verify_color_profile/README.md>) Verify a checksum-bound profile on separate stable and drifted chart captures.
[Tesseract OCR on printed labels](<../Optional packages/Tesseract/README.md>) Read six words from three detected labels and report confidence and source-image boxes.
[PCAFlow and SimpleFlow](<pca_simple_flow/README.md>) Compare pixel displacement and round-trip agreement on a known image translation.
[Sparse-to-dense optical flow](<sparse_to_dense_flow/README.md>) Compare grid spacing and smoothing at a known boundary between opposing motions.
[Motion saliency](<motion_saliency/README.md>) Compare native Bin Wang and Retina transient masks during warmup, part motion and exit.
[Static saliency maps](<static_saliency/README.md>) Compare spectral residual and fine-grained maps and masks with a known part silhouette.

[Partial ArUco board recovery](aruco_board_recovery/README.md) recovers a
rejected marker and compares the recovered board pose with known geometry.

[Custom ArUco dictionaries](custom_aruco_dictionary/README.md) generates
and reloads a seeded dictionary and verifies correction of a damaged marker.

[Planar fiducial targets](fiducial_targets/README.md) generates printable
ArUco markers, ArUco grids and ChArUco boards and checks digital detection.

[Recover planar camera motion](planar_camera_motion/README.md) compares
image-only alternatives with motion resolved by a measured plane.

[Planar pose hypotheses](planar_pose_hypotheses/README.md) shows how close
reprojection scores can leave a plane orientation ambiguous.

[Epipolar match refinement](epipolar_refinement/README.md) scores noisy
pairs in two camera grids and checks corrected positions on a known rig.

[Uncalibrated stereo rectification](uncalibrated_stereo/README.md) uses
image matches to align scanlines and emit per-view and shared support masks.

[Stereo calibration quality](stereo_calibration_quality/README.md) checks
per-camera fit residuals and cross-camera prediction on held-out targets.

[Refine calibration target geometry](refine_calibration_target/README.md)
estimates repeatable target deviations and checks held-out reprojection.

[Marked and oversized checkerboards](marked_checkerboard/README.md) recovers
matched board coordinates from overlapping views and diagnoses a missing marker.

[Multi-camera rig calibration](multicamera_rig/README.md) fits a three-view
chain and validates it on disjoint captures.

[Inspect a camera projection matrix](projection_matrix/README.md) recovers a
known camera model and checks its reprojection in the example image.

[Three-camera collinear rectification](collinear_stereo/README.md) aligns three
pinhole views and compares two baselines against a known plane.

[Register cameras with disjoint views](nonoverlap_camera_registration/README.md)
fits fixed pinhole and fisheye pairs from separate panels of one target.

[Custom coded rig calibration](coded_multicamera_rig/README.md) decodes
partially visible marker IDs and checks a fitted rig on independent images.

[Stereo disparity search](stereo_disparity_search/README.md) derives a
smaller search from calibrated depth limits and verifies valid support.

[External stereo disparity filtering](external_disparity_wls/README.md)
compares masked edge-aware smoothing with a paired confidence check.

[Disparity speckle removal](disparity_speckles/README.md) shows how to remove
small islands from fixed-point and signed float disparity.

[Stereo disparity evaluation](disparity_reference/README.md) compares an
estimate with known truth across the whole field and a selected region.

[Quasi-dense stereo](quasi_dense_stereo/README.md) checks propagated pairs,
signed disparity and reconstructed depth in both baseline directions.

[Binary stereo cost diagnostics](binary_stereo_costs/README.md) plots
candidate costs with the support, tie and minimum for selected stereo pixels.

[Binary Census stereo](binary_stereo/README.md) compares Census/Hamming
matching and native SGBM on an exposure-shifted pair.

[Stereo exposure and color](stereo_color/README.md) matches a calibrated pair
from Census correspondences and compares native StereoBM on held-out pixels.

[Recorded RGB-D](recorded_rgbd/README.md) pairs staggered color and depth
frames, aligns depth and confidence, and builds a colored point cloud.

[Fisheye camera calibration](fisheye_calibration/README.md) shows a fit from
multiple grid images followed by held-out reprojection and rectification.
[Omnidirectional calibration](omnidir_calibration/README.md) fits the Mei camera
model and checks a separate target near the sensor edge.

[Calibration revisions](calibration_revisions/README.md) demonstrates named
rig versions, archived maps and a rejected capture mismatch.

[Random-pattern calibration](random_pattern_calibration/README.md) recovers
labeled metric correspondences from a partly hidden printable texture.

[Calibration capture audit](calibration_capture_audit/README.md) checks
image coverage, pose diversity and repeat fits on an independent target view.

[Calibrated measurement uncertainty](measurement_uncertainty/README.md)
checks the interval for a planar distance with correlated camera and pixel errors.

[Native XYZ line fitting](cloud_line_fit/README.md) fits a spatial axis through
clutter and compares the robust result with a least-squares negative control.

[Omnidirectional stereo reconstruction](omnidir_stereo_reconstruction/README.md)
compares perspective and angular metric reconstruction of the same scene.

[Wide-angle object pose](wide_angle_pose/README.md) fits fisheye and Mei
object poses and checks withheld reprojections in the original distorted views.

[Wide-angle stereo](wide_angle_stereo/README.md) uses both lens families
with held-out perspective rectification and metric reconstruction.

[RGB-D pose warp](rgbd_pose_warp/README.md) moves a registered frame and checks
depth, color and foreground visibility in the destination camera.

[Metric depth encoding](metric_depth_encoding/README.md) round-trips a physical
depth image through uint16 with scale, clipping and quantization error.

[Sparse depth backprojection](sparse_depth_backprojection/README.md) lifts ordered
pixels into calibrated XYZ and reports which requests have valid depth.

[Depth-backed region reprojection](depth_region_projection/README.md) transfers
a physical patch across different lens models and checks the projected support.

[Confidence-weighted depth smoothing](depth_smoothing/README.md) preserves a
sharp step and rejects unreliable depth samples before cloud reconstruction.

[Registered depth fusion](registered_depth_fusion/README.md) blends aligned
range images with confidence and retains a narrow foreground.

[Multi-baseline stereo depth](multi_baseline_depth/README.md) registers
three Q-derived depths and compares consensus and nearest-surface fusion.

[Camera depth evaluation](depth_reference/README.md) checks mixed-unit depth
error, validity and coverage over a known step.

[Calibrated depth silhouette](depth_silhouette/README.md) measures visible
length, width and thickness for two raised parts on a tilted datum.

[Depth component measurement](depth_components/README.md) labels touching
parts at different depths and filters the reconstructed mask by metric width.

[Support plane and foreground separation](depth_plane/README.md) extracts
raised parts above a tilted surface into a foreground-only point cloud.

[Organized multi-plane detection](organized_plane_detection/README.md)
labels two distinct planes, unmatched foreground, and invalid depth.

[Calibrated mesh projection](mesh_projection/README.md) rasterizes overlapping
triangles with a metric depth buffer and winding culling.

[Registered mesh texture](mesh_texture/README.md) bakes a calibrated camera
image onto a two-panel UV atlas and marks unseen texels.

[Calibrated cloud visibility](cloud_visibility/README.md) renders depth and
color and checks visible surfaces against observed camera depth.

[Local cloud feature registration](cloud_feature_registration/README.md)
registers noisy partial scans and measures correspondence error and overlap.

[ICP registration quality](icp_registration/README.md) refines an initial
pose and checks partial overlap, paired distances and local pose constraints.

[PPF surface ranking](ppf_surface_ranking/README.md) refines and reranks two
partly occluded surface matches among clutter.

[Deforming depth surface](deforming_depth_surface/README.md) tracks a
bending sheet and reconstructs visible 3D samples after an exposure drops.

[Depth-fusion trajectory](depth_trajectory/README.md) estimates a camera path
from a recording with a dropped depth exposure and verifies the fused surface.

[Measured fringe phase unwrapping](phase_unwrap/README.md) uses a shadow mask
and independent references for two disconnected regions.

[Metric silhouette pose tracking](silhouette_tracking/README.md) follows a known
part in video and compares its recovered pose against synthetic ground truth.

[RGB-D template pose](linemod_pose/README.md) selects a trained view and verifies
metric translation on an aligned depth grid.

[Phase-shift fringe replay](phase_shift/README.md) recovers absolute subpixel
projector coordinates and marks low-signal and inconsistent captures.

[Projector pattern prewarp](projector_inverse_rectification/README.md) prepares a
calibrated raster and checks its forward/inverse mapping on a synthetic target.

[Camera/projector reconstruction](camera_projector/README.md) fits separate
pixel grids and verifies metric depth on a held-out stepped scene.

[Robot-world and hand–eye calibration](robot_world/README.md) fits both
rigid transforms for fixed and robot-mounted cameras and checks held-out images.

[Bundler reconstruction import](bundler_reconstruction/README.md) loads
colored structure and cameras for metric projection of a held-out view.

[Sparse multi-view reconstruction](sparse_multiview/README.md) packs four
ChArUco views into a sparse cloud and compares fixed and refined camera poses.

[Metric scene-scale recovery](scene_scale/README.md) aligns a unitless cloud
and camera poses to a metric survey frame and checks eight holdout points.

[Metric matched 3D transforms](matched_3d_transforms/README.md) compares
translation, rigid, similarity and affine fits from metric landmarks with outliers.

[All examples](../README.md)

For ordered in-memory image groups, try [multipage TIFF buffers](multipage_memory/README.md).
For random pages and a bounded LRU cache, try [TIFF page access](tiff_page_access/README.md).
For temporal noise and channel/source covariance, try [pixel statistics](temporal_pixel_statistics/README.md).
For native QR finder backends, original-image corners and rectified modules, try [QR comparisons](qr_backends/README.md).
For ordered multipart payload recovery and deliberate rejection cases, try [structured-append QR](qr_structured_append/README.md).
For detector repeatability and matcher threshold curves, try [image feature evaluation](feature_evaluation/README.md).
For calibrated geometry, reordered/missing views and fixed canvas coordinates, try [mosaic layout reuse](mosaic_layout_reuse/README.md).
For independent registered frames, common-valid crops and serial inspections, try [registered-view replay](registered_view_replay/README.md).
For supported frequency gain/phase and exact blur/shift references, try [relative frequency response](frequency_response/README.md).
For saved corrections, content/timing checks and no-fit replay, try [motion trajectories](motion_trajectory/README.md).
For sharper registered neighbors, change gates and preserved target support, try [neighbor restoration](neighbor_restoration/README.md).
For validated row-dependent motion, video correction and current-part preservation, try [rolling-shutter correction](rolling_shutter/README.md).
For saved clean scenes, first-image foreground masks and guarded updates, try [background reference restoration](background_reference/README.md).
For reader/encoder checks and page counts, try [codec preflight](codec_probe/README.md).
For stored displacement and verified image pairs, try [flow file round trips](flow_file_roundtrip/README.md).
For seeded local tracking and explicit loss/reacquisition, try [MIL box tracking](mil_box_tracking/README.md).
For bounded native stream decoding and grouped inspections, try [video buffers](video_buffer/README.md).
For exact binary neighborhoods, try [hit-or-miss patterns](hit_or_miss/README.md).
For sparse-mask extraction and allocation limits, try [run-linked contours](run_contours/README.md).
For oriented part identities and bounded missed detections, try [image tracking](image_tracking/README.md).
For scheduled full-frame detection with local image refinement, try [detector refresh](detector_refresh/README.md).
For actual variable or unreliable clocks and independent time comparisons, try [video timing controls](video_timing/README.md).
For independent frame sampling with requested/actual time and bracket policies, try [video at time](video_time/README.md).
For live reception, bounded reconnects and sequence resets, try [network video](network_video/README.md).
For recorded media timing, stride and loop/reset inspection, try [paced video replay](paced_video/README.md).
For whole selections through lens correction, exact holes and border validity, try [selection remap](selection_remap/README.md).
For candidate appearance support before clearance/downstream selection, try [visible support](visible_support/README.md).
For motion-aware HDR, measured support and native exposure alignment, try [HDR motion](hdr_motion/README.md).
For unordered rotating views, fitted cameras, partial components and mapped measurements, try [rotating panoramas](rotating_panorama/README.md).
For explicit native solvers, fixed/refined intrinsics and reserved validation, try [panorama refinement](panorama_refinement/README.md).
For stabilized borders, neighboring samples and unchanged measured coverage, try [review border fills](stabilization_fill/README.md).
For requested capture settings, actual backend replies and strict/report-only policies, try [capture negotiation](capture_negotiation/README.md).
For wrapped QR labels, independent surface/module references and declared decoder misses, try [curved QR](curved_qr/README.md).
For detector head formats, source boxes, class-aware NMS and a pinned real-photo model, try [DNN detection](dnn_detection/README.md).
For paired images, numeric auxiliaries, four named inputs and explicit ticket/reference roles, try [multi-input inference](multi_input_inference/README.md).

For native image batches with dynamic dimensions, explicit tails and per-image tickets, try [batch inference](batch_inference/README.md).

For model/settings revisions, portable bundles, receipt verbosity and target fallback, try [model contracts](model_contracts/README.md).

For oriented boxes, rotated IoU, affine poses and local inspection regions, try [rotated detection](rotated_detection/README.md).

For per-pixel score/ID heads, source-grid masks, confidence and area checks, try [semantic segmentation](semantic_segmentation/README.md).

For separate object masks, preserved overlap, ROI/prototype heads and per-instance inspection, try [instance segmentation](instance_segmentation/README.md).

For ordered keypoints, heatmap fitting, partial results and local inspection poses, try [landmarks](landmarks/README.md).

For saved palettes, HOG vocabularies and unknown-sample inspection, try [reusable image clusters](reusable_clusters/README.md).

For native HOG training, held-out labels and unknown-image policies, try [K-nearest classification](knn_classification/README.md).

For native forest weights, feature importance and held-out class votes, try [random forest classification](rtrees_classification/README.md).

For labeled image sets, grouped splits, confusion matrices and explicit wrong/rejected/error controls, try [classifier evaluation](classifier_evaluation/README.md).

For temperature fitting, held-out reliability and an abstaining native ONNX classifier, try [confidence calibration](confidence_calibration/README.md).

For crop training, bounded false-positive mining and held-out full scenes, try [HOG detector training](hog_detector_training/README.md).

For class-aware vote grouping and stable detections, try [spatial votes](spatial_vote_grouping/README.md).

For known-good descriptor training and a sealed margin cutoff, try [one-class SVM inspection](one_class_svm/README.md).

For source-box labels, IoU matches, precision/recall/AP and duplicate/miss/error controls, try [detector evaluation](detector_evaluation/README.md).

For explicit Classic/New/Auto loading, frozen snapshots and native rejection controls, try [ONNX engine dispatch](dnn_engines/README.md).

For a pinned pretrained SSD model, separate output heads, source-image graphics and a hand-marked real photograph, try [SSD detection](ssd_detection/README.md).

For pinned raw/decoded YOLO layouts, portrait/landscape letterboxing, class-aware suppression and duplicate validation, try [YOLO detection](yolo_detection/README.md).

For parallel crop detectors, shared-ticket source mapping and duplicate suppression, try [tile detection fusion](detection_tile_fusion/README.md).

For optional appearance association and measured identity switches/misses/fragments, try [detection tracking](detection_tracking/README.md).

For point/box requests, inspectable native masks and exact source-grid shape checks, try [prompted segmentation](prompted_segmentation/README.md).
