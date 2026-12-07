# Examples

Start with the [Demos guided tour](demos/README.md) to learn the application.
Each example has its own folder and README; open its project with **File → Open…**.
Commands run from the repository root. Shared fixtures are in [assets](assets/README.md).
See [image sources and licenses](assets/photograph-sources.md) for bundled photographs.
Use the [example dataset catalog](../docs/example-datasets.md) to choose new source material.
Third-party examples retain their attribution and on-canvas comments.

## Image policy

**Demos, applications and industrial integration should lead with real captures
from openly licensed collections**, preferably industrial or workshop scenes.
Record the publisher, creators, license, source revision, file hashes and any
resize/crop/color changes. Credit the source in the README and on the canvas.
Use a source that supports the demonstrated task; preserve relevant depth,
intrinsics, timing and pose metadata.

OpenCV tools, Custom tools, Optional packages, Control flow tools, skimage tools and user_tools may
use synthetic inputs when they make a tool's behavior clear or give exact
reference measurements. Original generated fixtures remain useful automated
regressions. Data-only integration and controlled calibration/encoder examples
can retain explicitly labeled synthetic data until suitable paired captures
are available. Real photographs alone do not establish robot pose, physical
width, encoder or calibration ground truth.

The [showcase source record](assets/showcase/SOURCES.md) covers the real images
now used by all nine Demos, the Lab color applications and PLC photo replay.
The [application guide](applications/README.md) identifies real-photo workflows
and the remaining controlled fixtures.

## Choosing a category

Classify examples by their primary learning goal:

| Folder | Purpose |
| --- | --- |
| `demos` | Guided introductions to application capabilities and the editor/runtime workflow. |
| `opencv tools` | OpenCV operations and module workflows, including short processing chains. |
| `skimage tools` | scikit-image measurements, thresholding, restoration, morphology and mesh extraction. |
| [Optional packages](<Optional packages/README.md>) | Examples grouped by the optional library or backend they demonstrate. |
| `custom tools` | Project-defined inspection algorithms and tools. |
| `applications` | Complete inspection tasks such as picking parts, inspecting defects or reading labels. |
| `control flow tools` | Splitting, joining, branching, queues, batching, recipes and ticket coordination. |
| `industrial integration` | PLC, robot and industrial messaging interfaces, including [ROS 2 / Fast DDS](<industrial integration/ros2_fastdds/README.md>) and [self-starting ROS programs](<industrial integration/ros2_program_lifecycle/README.md>). |
| `Simple Plugins` | Examples for the dedicated Simple Plugins family. |
| `user_tools` | Authoring Python plugins and reusable ToolBlocks. |
| `SimpleITK Tools` | Medical image/volume interoperability, physical metadata and labeled MRI examples. |

Customer examples and material awaiting redistribution permission stay under the
local, Git-ignored `private` folder. Moving a public example does not change that policy.

## Demos

Start with the [guided application tour](demos/README.md). These bundled projects teach building graphs, configuring tools, viewing results, handling image sets and using validation.

| Example | Demonstrates |
| --- | --- |
| [Quick-start demo](demos/demo/README.md) | Inspect a real PCB photograph, select a node and inspect its images and values. |
| [Starter inspection](demos/starter_inspection/README.md) | Process a real PCB photograph, edit parameters and trace intermediate results. |
| [Editable inspection regions](<demos/regions/README.md>) | Use region editors and see one shared region control several processing branches. |
| [Object collections](<demos/object_collections/README.md>) | Inspect real tote foreground collections, filter/sort regions and compare linked views. |
| [Overlay result graphics](<demos/overlay_result_graphics/README.md>) | Combine drawable layers on the original image and choose which results to display. |
| [Image-set workspace](demos/image_set_workspace/README.md) | Use grouped layouts, filename tickets, Run all and verdict filmstrips. |
| [Validation image set](demos/validation_images/README.md) | Run labeled pass/fail/unknown cases and inspect validation scoring/reporting. |
| [Sequence memory](<demos/sequence_memory/README.md>) | Observe warmup and retained state on real recorded camera frames. |
| [RGB-D point cloud](<demos/rgbd_cloud/README.md>) | Project measured T-LESS RGB-D into a cloud and inspect native 3D previews/popouts. |

## Applications

See the [applications guide](applications/README.md) for complete inspection use cases.

| Example | Demonstrates |
| --- | --- |
| [Bead width calipers](applications/bead_calipers/README.md) | Measure paired edges and bead width with a synthetic image. |
| [Contour defect inspection](applications/contour_defects/README.md) | Replay passing and failing parts with shallow and deep edge notches. |
| [Contour profile tolerance](applications/contour_profile/README.md) | Compare aligned outlines for missing and excess material. |
| [Conveyor pick selection](applications/conveyor_pick/README.md) | Find 25 fixed-scale parts and select a candidate using clearance and downstream position. |
| [Conveyor tracking](applications/conveyor_tracking/README.md) | Find repeated parts in a synthetic moving sequence and track them using encoder displacement. |
| [Data Matrix reading](applications/datamatrix_reading/README.md) | Read the bundled synthetic Data Matrix and verify the decoded text. |
| [Lab color classification](applications/lab_color_classification/README.md) | Classify a measured image patch against a named Lab palette. |
| [Lab color matching](applications/lab_color_match/README.md) | Measure separate reference and sample regions and compare their Lab colors. |
| [PCB outline](applications/pcb_outline/README.md) | Check board presence and overlay its outline on two inspection photographs. |
| [Pose-relative inspection](applications/pose_inspection/README.md) | Train a geometric pattern and use its detected pose to position a circular inspection region. |
| [Shipping label barcode reading](applications/shipping_label_barcodes/README.md) | Replay four Dynamsoft shipping label photos for Code 128 and read MaxiCode in an isolated crop. |

## Simple Plugins

See the [Simple Plugins guide](<Simple Plugins/README.md>) for setup, real-data projects and plugin-specific examples.

| Example | Demonstrates |
| --- | --- |
| [SimpleClassify](<Simple Plugins/image_classification/README.md>) | Compare two classifier profiles on labeled VegQual produce crops. |
| [SimplePatternMatch on real PCB photographs](<Simple Plugins/pattern_matching/visa_pcb2/README.md>) | Train on one VisA PCB and transfer its mounting-hole datum to a separate photograph. |
| [SimplePatternMatch](<Simple Plugins/pattern_matching/asymmetric_brackets/README.md>) | Locate synthetic brackets with direct and wired recipes, and inspect the pose and edge overlays. |
| [SimplePatternMatch completed results](<Simple Plugins/pattern_matching/dev/completed_runtime/README.md>) | Review retained completed-run inputs, models and search evidence using the explicitly pinned plugin. |
| [SimplePathWidth completed results](<Simple Plugins/path_width/dev/completed_runtime/README.md>) | Review retained station/trend/profile evidence independently of training, using the explicitly pinned plugin. |
| [SimpleReferenceInspect completed results](<Simple Plugins/reference_inspect/dev/completed_runtime/README.md>) | Review retained reference/current maps, coverage and executed pose/exposure evidence with the explicitly pinned plugin. |
| [SimpleSegmentation completed results](<Simple Plugins/pixel_segmentation/dev/completed_runtime/README.md>) | Review retained inputs, native class votes, coverage, components and executed model evidence using the explicitly pinned plugin. |
| [SimpleClassify completed results](<Simple Plugins/image_classification/dev/completed_runtime/README.md>) | Review retained source images, full class rankings, confusion and executed model evidence independently of training, with the explicitly pinned plugin. |
| [Simple3DLocate completed results](<Simple Plugins/3d_locate/dev/completed_runtime/README.md>) | Review retained clouds, poses, support/visibility and executed model evidence with the pinned plugin and native fly-around viewer. |
| [SimpleSegmentation](<Simple Plugins/pixel_segmentation/README.md>) | Train foreground masks for brick mortar, a cup rim, PCB laminate, and inventory in real totes. |
| [SimpleFringeScan setup and execution](<Simple Plugins/fringe_scan/README.md>) | Retained native setup, references, ROI and known calibration; three one-block metric/phase execution examples with explicit expected availability judgments and source attribution. |
| [SimpleDeflectometry initial reviews](<Simple Plugins/deflectometry/README.md>) | Four file-only phase/change reviews, including an attributed CC BY-SA SOFAST camera self-comparison; optional standalone replay is documented separately. |
| [Simple3DMeasure](<Simple Plugins/3d_measure/README.md>) | Review plane measurements on real T-LESS clouds and known/raised/missing generated surfaces with native RGB flyaround. |
| [Simple3DMeasure completed results](<Simple Plugins/3d_measure/dev/completed_runtime/README.md>) | Review retained fits, source support, residuals and executed model/fixture evidence with the pinned plugin; validation is owner-reported. |
| [SimpleBinPicking completed results](<Simple Plugins/bin_picking/dev/completed_runtime/README.md>) | Review retained suction/jaw candidates, clearance and executed model evidence with the pinned plugin; review does not rerun planning and validation is owner-reported. |
| [SimpleLaserProfile completed results](<Simple Plugins/laser_profile/dev/completed_runtime/README.md>) | Review paired executed inputs, laser profiles, optional calibrated XYZ and sealed models with the pinned plugin; validation is owner-reported. |
| [SimpleSurfaceEnhance completed results](<Simple Plugins/surface_enhance/dev/completed_runtime/README.md>) | Review retained lighting stacks, numerical maps and executed settings with the pinned plugin; validation is owner-reported. |
| [SimpleFringeScan completed results](<Simple Plugins/fringe_scan/dev/completed_runtime/README.md>) | Review retained capture, coding/phase maps, calibrated correspondences and colored clouds with the pinned plugin; validation is owner-reported. |
| [SimpleDeflectometry completed results](<Simple Plugins/deflectometry/dev/completed_runtime/README.md>) | Review retained reflected-pattern maps, support and exact executed recipe without refitting; validation is owner-reported. |
| [SimpleFoundationPose CPU execution (experimental)](<Simple Plugins/foundation_pose/dev/WORKER_WORKFLOW.md>) | Supplied-mask, single-instance T-LESS controls; global and assisted execution examples retain rejected results with no accepted pose. [Native object setup](<Simple Plugins/foundation_pose/dev/NATIVE_SETUP.md>) adds retained CAD/image/mask teaching; model terms and unqualified physical-pick limits remain explicit. |
| [SimpleGDRNPP (experimental)](<Simple Plugins/gdrnpp/README.md>) | Review three rejected T-LESS pose results without inference, or explicitly load the isolated-worker setup plugin. [Completed pose review](<Simple Plugins/gdrnpp/dev/completed_runtime/README.md>) adds frozen real RGB-D results with linked support/pose/cloud inspection. [Cold/warm worker measurements](<Simple Plugins/gdrnpp/dev/worker_cycles/README.md>) and [same-client resource preparation](<Simple Plugins/gdrnpp/dev/resource_prepare/README.md>) provide supporting evidence. New-object training and broader pose accuracy remain open. |

The [SimpleSurfaceEnhance setup/execution examples](<Simple Plugins/surface_enhance/README.md>)
add retained lighting/reference/ROI teaching, independent previews and cached
normal/albedo/relighting execution. Five labeled rendered controls retain
fit/coverage views and attributed CC0 material inputs; file-only map reviews
remain available separately. Acquired-camera qualification is open.

## Industrial integration

[Connection health examples](<industrial integration/connection_health/README.md>)
include five disabled endpoint templates and three explicit offline status replays.

See the [industrial integration guide](<industrial integration/README.md>) for PLC, robot and MQTT examples. Hardware templates open with controller access disabled.

| Example | Demonstrates |
| --- | --- |
| [ControlLogix trigger and writeback](<industrial integration/controllogix_trigger_and_writeback/README.md>) | Trigger a ticketed inspection, write the part count, and verify readback. |
| [FANUC hand–eye calibration](<industrial integration/fanuc_hand_eye_calibration/README.md>) | Convert synthetic FANUC XYZ/WPR captures and fit the camera mount from ticket-paired poses. |
| [FANUC registers and frames](<industrial integration/fanuc_registers_and_frames/README.md>) | Wire R and PR reads, UFRAME and UTOOL offsets, flange-to-base composition, and reviewed register changes. |

## OpenCV tools

For independently prepared images/numeric tensors and complete named model bindings, try [multi-input inference](<opencv tools/multi_input_inference/README.md>).

For image batches, dynamic source sizes, explicit tail policies and ordered single-image results, try [batch inference](<opencv tools/batch_inference/README.md>).

For pinned model/settings bundles, execution receipts and explicit target fallback, try [model contracts](<opencv tools/model_contracts/README.md>).

For oriented detector heads, exact source footprints, suppression choices and pose-relative regions, try [rotated detection](<opencv tools/rotated_detection/README.md>).

For per-pixel labels, selected masks, confidence and source-grid mapping, try [semantic segmentation](<opencv tools/semantic_segmentation/README.md>).

For per-object masks, preserved overlap, ROI/prototype heads and individual inspection, try [instance segmentation](<opencv tools/instance_segmentation/README.md>).

For ordered heatmaps/direct coordinates, subpixel landmarks and local inspection poses, try [landmarks](<opencv tools/landmarks/README.md>).

For detector inference, decoded box collections and suppression, try [DNN detection](<opencv tools/dnn_detection/README.md>).

For wrapped-label decoding, sampled modules and source-geometry limits, try [curved QR](<opencv tools/curved_qr/README.md>).

For camera setting/readback policies without hardware, try [capture negotiation](<opencv tools/capture_negotiation/README.md>).

Examples of OpenCV image/video processing, calibration, ML and 3D operations, including short module workflows. See the [category guide](<opencv tools/README.md>).

| Example | Demonstrates |
| --- | --- |
| [HDR motion and measured support](<opencv tools/hdr_motion/README.md>) | Timed radiance, clipped moving parts, separate reference fills, coverage failure and native shifted-frame alignment. |
| [Unordered rotating-camera panoramas](<opencv tools/rotating_panorama/README.md>) | Native cameras, disconnected/partial policies, masks, 16-bit rendering and source points on the panorama grid. |
| [Panorama camera refinement](<opencv tools/panorama_refinement/README.md>) | Native solver controls, fixed/refined intrinsics and observations reserved from camera fitting. |
| [Stabilization border fills](<opencv tools/stabilization_fill/README.md>) | Separate measured/review images, neighboring frames, changed donors and explicit incomplete corners. |
| [Visible support before picking](<opencv tools/visible_support/README.md>) | Native candidate detection, exact appearance/coverage counts, touching/covered parts and separate clearance/downstream selection. |
| [Whole nonlinear selections](<opencv tools/selection_remap/README.md>) | Correct RGB16 images and selections together; exact holes, coverage, border validity, packed-map precision and masked measurements. |
| [25 template instances](<opencv tools/template_instances/README.md>) | Find a repeated fixed-scale template in a 25-part synthetic scene and emit a pose for each match. |
| [Joint color template matching](<opencv tools/color_template/README.md>) | Find a keyed insert and reject an equal-luminance wrong-color part that matches in grayscale. |
| [3D pose and triangulation](<opencv tools/pose_3d/README.md>) | Project synthetic 3D points into two cameras, recover a pose with PnP, and triangulate points. |
| [Absolute image error](<opencv tools/absolute_image_error/README.md>) | Compare mean, RMS, and maximum absolute error on two known deviations. |
| [Gradient-based image quality](<opencv tools/gradient_quality/README.md>) | Compare clean, blurred and noisy copies of a synthetic chart using GMSD scores and local similarity maps. |
| [Color and radial perceptual hashes](<opencv tools/perceptual_descriptors/README.md>) | Compare an original part to rotated, resampled and changed samples using native color distance and radial similarity. |
| [Saved image hash catalogs](<opencv tools/image_hash_catalog/README.md>) | Build a reference catalog, recover a JPEG near-duplicate by image ID, and reject an unrelated image. |
| [Gray-world white balance](<opencv tools/gray_world_white_balance/README.md>) | Recover neutral tones on 8-bit and 16-bit charts with a saturation cutoff or a reference region. |
| [Affine-invariant features](<opencv tools/affine_features/README.md>) | Match an original tilted inspection fixture using SIFT/ORB affine views, retain source-space support geometry, and verify against a known transform. |
| [AKAZE registration](<opencv tools/akaze_registration/README.md>) | Match binary AKAZE descriptors and recover a known image translation. |
| [Aligned image comparison](<opencv tools/aligned_image_comparison/README.md>) | Compare an intact part and a missing-bore fixture with a reference, per-channel correlation and normalized residuals. |
| [Bayer demosaicing](<opencv tools/bayer_demosaicing/README.md>) | Decode a synthetic 16-bit camera mosaic with bilinear and edge-aware interpolation. |
| [Binary mask boundary and area inspection](<opencv tools/mask_boundary/README.md>) | Compare full mask boundaries and missing/extra areas using tab/notch pass/fail fixtures. |
| [Coverage-mask resizing](<opencv tools/mask_resampling/README.md>) | Area-weighted validity masks with full/partial coverage thresholds, fractional resize chains and coordinate-frame rejection. |
| [Exposure-adjusted image comparison](<opencv tools/differential_exposure/README.md>) | Robust local/global gain and offset, separate fitting/inspection regions, raw/adjusted residuals, 16-bit color and coverage-qualified pass/fail cases. |
| [Blend with weight maps](<opencv tools/blend_weight_maps/README.md>) | Feather a boundary between a sharp image and its blurred copy. |
| [Brick edges](<opencv tools/brick_edges/README.md>) | Reduce surface texture with Gaussian blur and find mortar edges with Canny. |
| [BRISK registration](<opencv tools/brisk_registration/README.md>) | Detect and match BRISK keypoints before estimating a known image shift. |
| [Camera motion stabilization](<opencv tools/camera_stabilization/README.md>) | Replay known camera jitter and compare raw and corrected error against an anchor frame. |
| [Channels and image pyramids](<opencv tools/channels_pyramids/README.md>) | Split and reassemble BGR channels, then carry payloads and coordinate transforms through a four-level image pyramid. |
| [Partial ArUco board recovery](<opencv tools/aruco_board_recovery/README.md>) | Recover an initially rejected board marker, exclude a foreign ID and compare the measured pose with known geometry. |
| [Custom ArUco dictionaries](<opencv tools/custom_aruco_dictionary/README.md>) | Generate and reload a seeded dictionary, decode ordered markers and verify the configured bit-error budget. |
| [Planar fiducial targets](<opencv tools/fiducial_targets/README.md>) | Generate and verify a single marker, an ID-ordered ArUco grid and a legacy ChArUco board with physical print dimensions. |
| [Recover planar camera motion](<opencv tools/planar_camera_motion/README.md>) | Compare unscaled motions and recover one metric pose with a plane prior. |
| [Planar pose hypotheses](<opencv tools/planar_pose_hypotheses/README.md>) | Compare candidate poses on near-frontal and oblique views of the same target. |
| [Epipolar match refinement](<opencv tools/epipolar_refinement/README.md>) | Score noisy stereo points, filter bad matches and validate each accepted correction against known projections. |
| [Uncalibrated stereo rectification](<opencv tools/uncalibrated_stereo/README.md>) | Estimate rectification from matches, compare held-out vertical alignment and inspect shared support. |
| [Stereo calibration quality](<opencv tools/stereo_calibration_quality/README.md>) | Compare per-camera fit residuals and independently rendered holdouts. |
| [Multi-camera rig calibration](<opencv tools/multicamera_rig/README.md>) | Fit a three-camera visibility chain and measure cross-camera reprojection on disjoint captures. |
| [Inspect a camera projection matrix](<opencv tools/projection_matrix/README.md>) | Recover known intrinsics and poses and reproject synthetic check points. |
| [Three-camera collinear rectification](<opencv tools/collinear_stereo/README.md>) | Align three images and compare two baselines with independent metric depth. |
| [Register cameras with disjoint views](<opencv tools/nonoverlap_camera_registration/README.md>) | Fit fixed pinhole and fisheye pairs from separate target panels and verify held-out reprojection. |
| [Custom coded rig calibration](<opencv tools/coded_multicamera_rig/README.md>) | Decode synchronized captures of an irregular ArUco target and check a rig fitted with partial views. |
| [Stereo disparity search](<opencv tools/stereo_disparity_search/README.md>) | Compare manual and depth-based search ranges and check support around masks. |
| [External stereo disparity filtering](<opencv tools/external_disparity_wls/README.md>) | Smooth a noisy disparity step and compare paired confidence against known occlusion and holes. |
| [Disparity speckle removal](<opencv tools/disparity_speckles/README.md>) | Clean equivalent fixed-point and signed float maps and check the exact removed footprint. |
| [Stereo disparity evaluation](<opencv tools/disparity_reference/README.md>) | Compare a synthetic estimate against fixed-point truth and inspect whole-field and regional error, coverage and confidence. |
| [Binary stereo cost diagnostics](<opencv tools/binary_stereo_costs/README.md>) | Plot candidate costs for a textured match, a flat tie and a masked right-view occlusion. |
| [Binary Census stereo](<opencv tools/binary_stereo/README.md>) | Compare integer Census matching and native SGBM on a known shift, an exposure change and a masked patch. |
| [Scan-to-mesh inspection](<custom tools/scan_mesh_comparison/README.md>) | Inspect exact offsets from a nominal panel, separating dimensional defects, boundary hits and unsupported rows. |
| [Cloud dimensional comparison](<custom tools/cloud_dimensional_comparison/README.md>) | Inspect known positive and negative scan deviations and distinguish dimensional defects from missing and extra points. |
| [Registered scan merge](<custom tools/cloud_scan_merge/README.md>) | Combine mixed-unit scans in a common frame and trace retained rows after overlap suppression. |
| [OBJ and PLY triangle mesh interchange](<custom tools/mesh_interchange/README.md>) | Compare two attributed meshes with the same triangles, normals, RGB and texture coordinates. |
| [Triangle mesh validity and measurement](<custom tools/mesh_validity/README.md>) | Measure a closed box and diagnose its open and nonmanifold controls. |
| [Mesh simplification for bounded review](<custom tools/mesh_simplification/README.md>) | Reduce a curved panel under a displacement bound while retaining its perimeter, opening and vertex attributes. |
| [OBJ point-cloud interchange](<custom tools/cloud_obj_interchange/README.md>) | Compare equivalent OBJ and PLY clouds with ordered XYZ, RGB, normals, and frame and unit metadata. |
| [Organized PCD interchange](<custom tools/organized_pcd/README.md>) | Compare ASCII and binary scans with RGB, normals and holes in a preserved pixel grid. |
| [Organized depth mesh](<custom tools/organized_depth_mesh/README.md>) | Compare local surface meshes at a depth step and a missing patch. |
| [Oriented cloud extents](<custom tools/oriented_cloud_extents/README.md>) | Measure a rotated cuboid and compare PCA with known fixture axes. |
| [Virtual point-cloud sections](<custom tools/cloud_sections/README.md>) | Measure widths at two fixture-relative heights and verify a missing profile bin. |
| [Surface measurement against a datum](<custom tools/cloud_datum/README.md>) | Distinguish nominal, uniformly raised and warped scans using signed deviations and coverage. |
| [Cloud inspection attributes](<custom tools/cloud_inspection_attributes/README.md>) | Trace intensity, confidence and the original row indices through a merge, filter and sample. |
| [Point-cloud normals and curvature](<custom tools/cloud_surface_quality/README.md>) | Measure local surfaces on a plane and sphere, reject degenerate rows and pass the accepted fits into region growing. |
| [Cylinder and bore measurement](<custom tools/cloud_cylinder/README.md>) | Measure known shaft and bore diameters from noisy partial scans with labeled clutter. |
| [Robust plane and sphere fitting](<custom tools/cloud_model_fitting/README.md>) | Recover two known metric surfaces from PLY scans with labeled clutter and compare inlier and outlier indices. |
| [Normal-based cloud region growing](<custom tools/cloud_region_growing/README.md>) | Separate two touching faces by normal direction and isolate high-curvature seam rows. |
| [Euclidean point-cloud clustering](<custom tools/cloud_clustering/README.md>) | Separate three measured pads and reject small and oversized groups while preserving scan row IDs. |
| [Point-cloud outlier rejection](<custom tools/cloud_outlier_rejection/README.md>) | Compare radius and statistical filtering on a folded panel with six known noise points. |
| [Tiled radius filtering](<custom tools/tiled_cloud_radius/README.md>) | Check cross-tile neighborhoods and export dense rows from a large binary PLY scan. |
| [Recorded point-cloud sequence](<custom tools/recorded_cloud_sequence/README.md>) | Replay PLY, PCD and OBJ scans and verify timestamp provenance through batching and unbatching. |
| [Voxel representatives](<custom tools/voxel_representatives/README.md>) | Pick measured representatives from a cloud with independently sized X, Y and Z voxels. |
| [Point-cloud sampling](<custom tools/cloud_sampling/README.md>) | Compare equal-budget random and farthest-point samples of a colored cloud. |
| [Perturbed point-cloud fixture](<custom tools/perturbed_cloud_fixture/README.md>) | Generate a known scan pose and noise, trace sampled rows and test registration and tolerances. |
| [Scanner range image](<custom tools/scanner_range_image/README.md>) | Rasterize angular scan returns and compare nearest, farthest and strongest ownership. |
| [Point-cloud octree queries](<custom tools/cloud_octree_query/README.md>) | Find nearest and radius neighbors on an imported metric cloud with stable point IDs. |
| [RGB-D pose warp](<opencv tools/rgbd_pose_warp/README.md>) | Reproject registered depth and color through a known pose and inspect which source wins at occlusion. |
| [Metric depth encoding](<opencv tools/metric_depth_encoding/README.md>) | Encode a metric image to uint16 and decode it with preserved scale, invalid codes and error statistics. |
| [Sparse depth backprojection](<opencv tools/sparse_depth_backprojection/README.md>) | Lift selected depth pixels into metric camera XYZ with per-request diagnostics. |
| [Quasi-dense stereo](<opencv tools/quasi_dense_stereo/README.md>) | Propagate corner matches and reconstruct two planes with positive and negative disparity. |
| [Time-of-flight depth cleanup](<custom tools/tof_depth_cleanup/README.md>) | Replay a moving depth step, flag suspect samples and reconstruct the retained depths. |
| [Stereo exposure and color](<opencv tools/stereo_color/README.md>) | Fit correction in one region of a calibrated pair and compare StereoBM in a held-out region. |
| [Recorded RGB-D](<opencv tools/recorded_rgbd/README.md>) | Replay staggered color and depth, align confidence with the nearest surface and build a colored point cloud. |
| [ChArUco board](<opencv tools/charuco_board/README.md>) | Identify corners on a cropped target and recover the board pose. |
| [ChArUco calibration validation](<opencv tools/validate_charuco_calibration/README.md>) | Check the fitted profile on a separate cropped board and identify the worst corner. |
| [Omnidirectional stereo reconstruction](<opencv tools/omnidir_stereo_reconstruction/README.md>) | Compare perspective and angular metric clouds for two colored planes with known depth and a masked right patch. |
| [Wide-angle stereo](<opencv tools/wide_angle_stereo/README.md>) | Fit fisheye and omnidirectional rigs, rectify a held-out view pair and recover metric depth. |
| [Depth-backed region reprojection](<opencv tools/depth_region_projection/README.md>) | Transfer a synthetic physical patch from fisheye to omnidirectional pixels and measure its target coverage. |
| [Confidence-weighted depth smoothing](<opencv tools/depth_smoothing/README.md>) | Reduce noise on two depth planes separated by a sharp step and project retained samples into a point cloud. |
| [Camera depth evaluation](<opencv tools/depth_reference/README.md>) | Compare meter and millimeter depth maps, quantify a shifted step, and inspect independent validity holes. |
| [Registered depth fusion](<opencv tools/registered_depth_fusion/README.md>) | Blend common surfaces by confidence, recover complementary depth and retain a two-pixel-wide foreground feature. |
| [Multi-baseline stereo depth](<opencv tools/multi_baseline_depth/README.md>) | Register three stereo baselines and compare consensus, occlusion and outliers against held-out depth. |
| [Support plane and foreground separation](<opencv tools/depth_plane/README.md>) | Recover a tilted work surface, measure signed distances, and backproject only the raised foreground. |
| [Organized multi-plane detection](<opencv tools/organized_plane_detection/README.md>) | Label a frontal plane, a tilted plane, unmatched foreground and missing depth on one calibrated grid. |
| [Depth component measurement](<opencv tools/depth_components/README.md>) | Separate touching foreground parts by depth, compare physical widths and rebuild an exact source mask. |
| [Calibrated depth silhouette](<opencv tools/depth_silhouette/README.md>) | Measure two raised parts against a tilted datum and flag every deliberately missing edge sample. |
| [Calibrated mesh projection](<opencv tools/mesh_projection/README.md>) | Render overlapping triangles to RGB and metric depth with clipping, winding culling and coverage. |
| [Registered mesh texture](<opencv tools/mesh_texture/README.md>) | Bake a camera image into two UV islands and compare nearest and bilinear occlusion support. |
| [Calibrated cloud visibility](<opencv tools/cloud_visibility/README.md>) | Render a color cloud in the camera grid and compare visible and occluded samples to reference depth. |
| [Local cloud feature registration](<opencv tools/cloud_feature_registration/README.md>) | Align partial noisy scans, inspect one-to-one inliers and verify a known pose. |
| [ICP registration quality](<opencv tools/icp_registration/README.md>) | Refine a seed pose, check partial overlap, and reject an unconstrained plane match. |
| [PPF surface ranking](<opencv tools/ppf_surface_ranking/README.md>) | Refine and rerank two partly occluded surface matches among clutter. |
| [Calibration revisions](<opencv tools/calibration_revisions/README.md>) | Select rig revisions, verify capture identity and reload a pinned lens map. |
| [Fisheye camera calibration](<opencv tools/fisheye_calibration/README.md>) | Fit a wide-angle camera from eight board views, validate a held-out image and rectify with the fitted profile. |
| [Omnidirectional camera calibration](<opencv tools/omnidir_calibration/README.md>) | Fit a Mei-model camera, validate a held-out target near the sensor edge and rectify to a perspective grid. |
| [ChArUco lens calibration](<opencv tools/charuco_lens_calibration/README.md>) | Batch eight target views and fit a lens profile from their visible corners. |
| [Refine calibration target geometry](<opencv tools/refine_calibration_target/README.md>) | Compare a released warped target with a fixed nominal target on independent views and points. |
| [Marked and oversized checkerboards](<opencv tools/marked_checkerboard/README.md>) | Recover the marked origin and match physical corners across full and partially visible boards. |
| [Check image samples](<opencv tools/image_validity/README.md>) | Detect a missing depth patch and use the valid-pixel mask to measure the corresponding intensity pixels. |
| [Check stabilization on a second plane](<opencv tools/stabilization_validation/README.md>) | Detect accumulated drift in a separate inspection region while the background fit still passes. |
| [Check stabilization on recorded depth variation](<opencv tools/recorded_stabilization_validation/README.md>) | Verify drift rejection and recovery using depth-separated patches in a recorded camera sequence. |
| [Checkerboard capture quality](<opencv tools/chessboard_quality/README.md>) | Measure blur and contrast across a sharp checkerboard and a defocused copy. |
| [Choose a content-aware seam](<opencv tools/stitch_seam/README.md>) | Compare averaging with graph-cut selection on 16-bit views and try automatic seam scaling for larger overlaps. |
| [Chromatic aberration correction](<opencv tools/chromatic_aberration/README.md>) | Load or define a native calibration, restore exact 16-bit RGB reference pixels, inspect conservative support and test a failed coverage limit. |
| [Masked photo correction](<opencv tools/masked_photo_correction/README.md>) | Change selected illumination and flatten weak texture; measure known boundary position and contrast, native gradient support and exact surroundings. |
| [Masked color change](<opencv tools/masked_color_change/README.md>) | Scale selected color gradients; check independent interior color, retained boundaries and exact surroundings. |
| [Contrast-preserving gray](<opencv tools/contrast_preserving_gray/README.md>) | Separate equal-gray color patches, compare both native outputs with ordinary grayscale and review a contained native mapping failure. |
| [Circle and arc fitting](<opencv tools/circle_arc_fitting/README.md>) | Compare robust and ordinary circle fits with outliers, build a circle-relative region, and reject a five-degree arc. |
| [Circle grid calibration](<opencv tools/circle_grid_calibration/README.md>) | Detect a staggered dot target and map its centers to physical coordinates. |
| [Close the loop on an inspection scan](<opencv tools/stitch_scan_loop/README.md>) | Compare adjacent registration with a bounded correction when the scan returns to its first view. |
| [Coffee histograms](<opencv tools/coffee_histograms/README.md>) | Compare hue, saturation, and value with a grayscale histogram and percentile markers. |
| [Color chart calibration](<opencv tools/color_chart_calibration/README.md>) | Detect a bundled synthetic color chart, fit a correction model, and apply it to the image. |
| [Camera color correction with measured references](<opencv tools/measured_color_reference/README.md>) | Fit D50 Lab and Adobe RGB references by patch ID and compare their corrections on held-out colors. |
| [Verify a saved color correction profile](<opencv tools/verify_color_profile/README.md>) | Check one saved revision against stable and drifted captures and review excluded patches. |
| [Color normalization](<opencv tools/normalize_color/README.md>) | Compare shared and independent channel scaling inside a region while preserving outside pixels. |
| [Colorize scalar image](<opencv tools/colorize_scalar/README.md>) | Show how far each foreground pixel lies from the edge of a synthetic part. |
| [Continuous centered stabilization](<opencv tools/continuous_camera_stabilization/README.md>) | Smooth a 144-frame camera path with bounded look-ahead and automatic tail flush while retaining frame tickets. |
| [Contour approximation](<opencv tools/contour_approximation/README.md>) | Simplify the dense outline of a chamfered part into six polygon vertices. |
| [Contour hierarchy](<opencv tools/contour_hierarchy/README.md>) | Follow parent and child links through nested outlines, holes, and islands. |
| [Contour rasterization](<opencv tools/contour_rasterization/README.md>) | Select a part with its holes and islands, compare explicit solid filling, and verify exact source-grid masks. |
| [Convex contour approximation](<opencv tools/convex_contour_approximation/README.md>) | Compare a four-sided footprint with a six-sided approximation under an area budget. |
| [Convex polygon overlap](<opencv tools/convex_overlap/README.md>) | Compare a detected part hull with an editable polygon and display the intersection. |
| [Correct exposure in an inspection scan](<opencv tools/stitch_scan_exposure/README.md>) | Compare raw and exposure-matched 16-bit mosaics with feathered seams. |
| [Delaunay triangulation](<opencv tools/delaunay_triangulation/README.md>) | Connect five detected dot centers and overlay their four triangles and eight edges. |
| [Derivative-fed Canny](<opencv tools/canny_derivatives/README.md>) | Inspect both Sobel derivatives and compare the resulting edges with ordinary Canny. |
| [Descriptor radius matching](<opencv tools/descriptor_radius/README.md>) | Keep multiple BRISK candidates within a Hamming distance limit and estimate the image shift. |
| [DIS optical flow](<opencv tools/dis_optical_flow/README.md>) | Measure motion of a textured patch with a known displacement. |
| [Discrete cosine transform](<opencv tools/dct_round_trip/README.md>) | Inspect DCT coefficients and verify the reconstructed image against the source. |
| [DNN color embeddings](<opencv tools/dnn_embeddings/README.md>) | Use a bundled ONNX model that averages RGB channels, then expose classification and vector outputs. |
| [Domain transform filter](<opencv tools/domain_transform_filter/README.md>) | Compare three edge-preserving smoothing modes on the same noisy image. |
| [Earth Mover's Distance](<opencv tools/earth_movers_distance/README.md>) | Measure a known shift between histograms with different sample counts. |
| [Eigendecomposition](<opencv tools/matrix_eigen/README.md>) | Project a measurement onto covariance axes and check the spectrum of a nonsymmetric mixing matrix. |
| [Enclosing convex polygon](<opencv tools/enclosing_polygon/README.md>) | Fit and compare a triangle and quadrilateral around a detected contour. |
| [EXIF orientation](<opencv tools/exif_orientation/README.md>) | Read a JPEG's metadata and compare the original and oriented pixel grids. |
| [Feature covariance and outliers](<opencv tools/feature_covariance/README.md>) | Score correlated measurements and identify rows outside a distance limit. |
| [Find nearest rows](<opencv tools/nearest_rows/README.md>) | Compare scaled measurements with masked candidates and mutual nearest-neighbor matching. |
| [Find nonzero pixels](<opencv tools/nonzero_pixels/README.md>) | Extract a bounded set of coordinates and full bounds from a texture mask. |
| [FLANN feature registration](<opencv tools/flann_registration/README.md>) | Match SIFT descriptors through a KD-tree and recover a known translation. |
| [Floating-point image codecs](<opencv tools/float_image_codecs/README.md>) | Verify exact float32/64 TIFF storage and bounded Radiance HDR loss while preserving raw sample units and channel order. |
| [Focus stacking](<opencv tools/focus_stack/README.md>) | Fuse complementary focal captures, inspect level/coverage maps and verify sharp truth after optional ECC registration. |
| [Fourier component reconstruction](<opencv tools/fourier_components/README.md>) | Compare full, phase-only and magnitude-only color reconstruction, verify independent impulse truth, and inspect typed spectral diagnostics. |
| [Fourier correlation](<opencv tools/fourier_correlation/README.md>) | Recover a known signed shift and inspect the lag map. |
| [Fourier gain mask](<opencv tools/fourier_gain/README.md>) | Apply a custom notch at a specific frequency pair and reconstruct the image. |
| [Fourier spectrum filtering](<opencv tools/fourier_filter/README.md>) | Reject a periodic stripe pattern with a band-stop filter and inverse DFT. |
| [Fourier spectrum product](<opencv tools/spectrum_product/README.md>) | Combine two DFT spectra and recover a known wrapped shift from the reconstructed lag map. |
| [Gabor orientation bank](<opencv tools/gabor_orientation_bank/README.md>) | Find dominant stripe directions and reject a flat patch. |
| [Gabor texture direction](<opencv tools/gabor_texture/README.md>) | Compare two oriented texture responses on vertical and horizontal stripes. |
| [Generalized Hough matching](<opencv tools/generalized_hough/README.md>) | Locate two copies of a template shape, then restrict the search results to a region. |
| [Gram matrix](<opencv tools/gram_matrix/README.md>) | Compute feature covariance and reuse the learned offset for a new batch. |
| [Guided edge-preserving filter](<opencv tools/guided_filter/README.md>) | Smooth a noisy image while preserving its main intensity edge. |
| [Fast global smoother](<opencv tools/fast_global_smoother/README.md>) | Compare self-guided and registered-guide smoothing on a noisy edge target, including region-limited output. |
| [Joint bilateral filter](<opencv tools/joint_bilateral_filter/README.md>) | Use a registered 8-bit color guide to preserve faint features on a noisy 16-bit target. |
| [Fast bilateral solver](<opencv tools/fast_bilateral_solver/README.md>) | Reconstruct two bands from sparse trusted samples and see which unobserved pixels retain their input. |
| [Adaptive manifold filtering](<opencv tools/adaptive_manifold/README.md>) | Compare manifold and bilateral filtering on a known edge and apply the result within a region. |
| [Weighted median filtering](<opencv tools/weighted_median/README.md>) | Compare impulse-noise removal with guide weighting, sample exclusion and a region-limited output. |
| [Variance-adaptive smoothing](<opencv tools/variance_smoothing/README.md>) | Compare flat-area noise and edge contrast with Gaussian blur on a known noisy color step. |
| [Anisotropic diffusion](<opencv tools/anisotropic_diffusion/README.md>) | Compare pass counts and edge sensitivity on a noisy step target, including a region-limited result. |
| [Recursive gradients](<opencv tools/recursive_gradients/README.md>) | Compare signed Deriche and Paillou responses on known rising and falling edges. |
| [Find contour ellipses](<opencv tools/contour_ellipses/README.md>) | Detect rotated ellipses in contour clutter, filter by axis ratio, and create a fitted region. |
| [Fast Hough lines](<opencv tools/fast_hough_lines/README.md>) | View the accumulator, recover lines with known offsets, and filter by direction. |
| [Radon angular projection profiles](<opencv tools/radon_projection/README.md>) | Recover stripe angles and signed offsets and map a tilted edge back to source pixels. |
| [Structured forest edges](<opencv tools/structured_edges/README.md>) | Compare thinned edge responses with known boundaries after preparing the pinned OpenCV forest. |
| [EdgeBoxes object proposals](<opencv tools/edge_boxes/README.md>) | Rank and filter candidate part rectangles using Canny strengths and Sobel angles. |
| [BING objectness proposals](<opencv tools/bing_objectness/README.md>) | Compare native proposal order with raw score order on an annotated three-part scene. |
| [Edge Drawing paths and primitives](<opencv tools/edge_drawing/README.md>) | Trace ordered paths, filter linked lines and inspect circle and ellipse fits on a known plate. |
| [Local-contrast edges](<opencv tools/local_contrast_edges/README.md>) | Trace faint plate outlines under uneven lighting and score localization against known boundaries. |
| [Binary line descriptors](<opencv tools/line_descriptors/README.md>) | Match part edges across a known image rotation and translation and review both segments. |
| [Registration from matched lines](<opencv tools/line_registration/README.md>) | Register an occluded affine view, review inliers and outliers, and transfer independent marks. |
| [Grid motion match filtering](<opencv tools/grid_motion/README.md>) | Compare raw and filtered ORB matches and affine fits on an occluded image pair. |
| [Binary patch descriptors](<opencv tools/binary_patch_descriptors/README.md>) | Compare LATCH, BEBLID and TEBLID on the same transformed ORB keypoints. |
| [Harris–Laplace interest points](<opencv tools/harris_laplace/README.md>) | Compare detected corner sizes and repeatability on the original and doubled image. |
| [Tree-based Morse region repeatability](<opencv tools/tbmr_repeatability/README.md>) | Compare TBMR and MSER centers and size ratios on a nested region target resized by 1.5×. |
| [Shape-context contour comparison](<opencv tools/shape_context/README.md>) | Rank a reference silhouette, a deformed part and a circle by their outline distance. |
| [Appearance-assisted contour matching](<opencv tools/shape_context_appearance/README.md>) | Distinguish altered surface markings on panels with an identical deformed outline. |
| [Hausdorff contour distance](<opencv tools/hausdorff_distance/README.md>) | Measure a known translation and compare full and partial ranks on a localized tab. |
| [Fourier contour descriptors and alignment](<opencv tools/fourier_contours/README.md>) | Align a rotated and scaled silhouette and detect an altered notch. |
| [Thin-plate spline registration](<opencv tools/thin_plate_spline/README.md>) | Warp an inspection plate from paired landmarks and check the independent target and probe error. |
| [Static saliency maps](<opencv tools/static_saliency/README.md>) | Compare spectral residual and fine-grained response masks with a known part silhouette. |
| [Motion saliency](<opencv tools/motion_saliency/README.md>) | Compare Bin Wang and retina transient masks on timestamped frames with known part motion. |
| [Retina contrast and motion](<opencv tools/retina_preprocessing/README.md>) | Compare native detail and motion responses during an exposure step and a moving-part interval. |
| [Retina tone mapping](<opencv tools/retina_tonemap/README.md>) | Compare local luminance adaptation against linear byte conversion on a mixed-exposure 16-bit plate. |
| [BM3D denoising](<opencv tools/bm3d_denoising/README.md>) | Compare a noisy step edge, the hard-threshold estimate, and the Wiener result. |
| [Durand HDR tone mapping](<opencv tools/durand_tonemap/README.md>) | Compare local and global display mapping on three textured bands with known radiance. |
| [Oil painting texture filter](<opencv tools/oil_painting/README.md>) | Compare modal and Gaussian smoothing at a known part edge and verify selected writes. |
| [Bilateral texture smoothing](<opencv tools/bilateral_texture/README.md>) | Measure texture reduction and boundary location before and after native bilateral texture filtering. |
| [Percentile white balance](<opencv tools/percentile_white_balance/README.md>) | Compare native and exact tail trimming on cast gray steps with bright and dark outliers. |
| [Learned white balance](<opencv tools/learned_white_balance/README.md>) | Replay three illuminants and measure where the embedded OpenCV forest improves or worsens neutral color. |
| [Native text regions](<opencv tools/native_text_regions/README.md>) | Compare extremal components and horizontal groups on three independently labeled words. |
| [Stroke-width text detection](<opencv tools/stroke_width_text/README.md>) | Detect labeled light and dark text in bounded regions and reject isolated non-text strokes. |
| [Native HMM OCR](<opencv tools/native_hmm_ocr/README.md>) | Compare uniform and lexicon-guided word reads, with native scores, source boxes, and an out-of-lexicon control. |
| [Pei–Lin shape normalization](<opencv tools/peilin_normalization/README.md>) | Align two independently rasterized affine-equivalent silhouettes and compare their overlap. |
| [Fuzzy image restoration](<opencv tools/fuzzy_restoration/README.md>) | Compare smoothing and three bounded repair methods on a ramp with known noise and missing pixels. |
| [Fuzzy restoration with support masks](<opencv tools/fuzzy_support/README.md>) | Emit the supported part of a repair and send its remaining holes to a second block. |
| [Hierarchical feature-selection segmentation](<opencv tools/hfs_segmentation/README.md>) | Separate two textured panels and measure the resulting pixel regions. |
| [Multiscale image registration](<opencv tools/mapper_registration/README.md>) | Refine a coarse similarity map and compare the residual on valid shared pixels. |
| [Low-light enhancement](<opencv tools/low_light_enhancement/README.md>) | Compare automatic and explicit BIMEF with gamma on a noisy chart with dark and bright patches. |
| [BoostDesc matching](<opencv tools/boost_descriptors/README.md>) | Compare BGM Bilinear, BinBoost 256, and LBGM on a relit image pair with a known transform. |
| [Local texture descriptors](<opencv tools/texture_descriptors/README.md>) | Compare float VGG, byte VGG, and LUCID color descriptors on a shifted texture with a local lighting change. |
| [Synthetic background sequence](<opencv tools/synthetic_background_sequence/README.md>) | Validate foreground segmentation across 24 ticketed frames with exact native masks and bounds. |
| [Motion history and direction](<opencv tools/motion_history/README.md>) | Verify fading trails, pixel ages, and rightward and downward motion from a timed clip. |
| [Adaptive foreground models](<opencv tools/adaptive_foreground_models/README.md>) | Compare MOG, GMG, and CNT on the same empty-conveyor replay. |
| [Rolling guidance filter](<opencv tools/rolling_guidance_filter/README.md>) | Compare successive passes that suppress fine texture while preserving the plate outline and cutout. |
| [Extended inpainting](<opencv tools/extended_inpainting/README.md>) | Compare frequency and patch repairs of a marked defect on a known periodic surface. |
| [DCT denoising](<opencv tools/dct_denoising/README.md>) | Compare whole-frame and region-limited noise reduction against a clean target. |
| [Fast line detection](<opencv tools/fast_line_detection/README.md>) | Measure straight edges from intensity or a Canny map and sort the line collection by length. |
| [Compact binary descriptors](<opencv tools/compact_binary_descriptors/README.md>) | Compute BRIEF and FREAK on shared keypoints and check Hamming matches against a known translation. |
| [DAISY descriptors](<opencv tools/daisy_descriptors/README.md>) | Sample a gradient descriptor grid and check all L2 matches against a known image shift. |
| [Dual TV-L1 optical flow](<opencv tools/dual_tvl1_flow/README.md>) | Replay a moving patch and compare displacement and consistency with Farneback. |
| [DeepFlow optical flow](<opencv tools/deepflow/README.md>) | Replay a moving patch and compare the agreement mask with a rendered occlusion. |
| [Dense RLOF optical flow](<opencv tools/dense_rlof/README.md>) | Compare fixed and cross support on a translated color texture with round-trip diagnostics. |
| [Sparse RLOF point tracking](<opencv tools/sparse_rlof/README.md>) | Measure a known plate translation from wired corner points and reject an occlusion using the minimum track count. |
| [Sparse-to-dense optical flow](<opencv tools/sparse_to_dense_flow/README.md>) | Compare grid spacing and smoothing at a known boundary between opposing motions. |
| [PCAFlow and SimpleFlow](<opencv tools/pca_simple_flow/README.md>) | Compare pixel displacement and round-trip agreement on a known image translation. |
| [Edge-aware interpolation](<opencv tools/edge_aware_matches/README.md>) | Turn supplied point pairs into a dense motion field across a known seam. |
| [Robust correspondence interpolation](<opencv tools/ric_correspondences/README.md>) | Fit dense motion across a known seam with deliberate outliers and warp only where matches provide support. |
| [WeChat QR comparison](<opencv tools/wechat_qr/README.md>) | Compare tiny and low-contrast labels with standard QR, WeChat QR and optional pinned ONNX models. |
| [Hand–eye calibration](<opencv tools/hand_eye_calibration/README.md>) | Fit a robot-mounted camera from paired poses and compose its pose in the robot base frame. |
| [Robot-world and hand–eye](<opencv tools/robot_world/README.md>) | Jointly recover the mount and station poses for fixed and robot-mounted cameras, then verify on held-out target images. |
| [Bundler reconstruction import](<opencv tools/bundler_reconstruction/README.md>) | Import cameras and colored points, apply a measured baseline and project a held-out image. |
| [Random-pattern calibration](<opencv tools/random_pattern_calibration/README.md>) | Generate a printable target and estimate its calibrated pose from two partly covered views. |
| [Sparse multi-view reconstruction](<opencv tools/sparse_multiview/README.md>) | Rebuild 35 partially observed ChArUco landmarks and refine two poses with a fixed metric baseline. |
| [Metric scene-scale recovery](<opencv tools/scene_scale/README.md>) | Scale a unitless four-view reconstruction with surveyed landmarks and verify eight held-out targets. |
| [Metric matched 3D transforms](<opencv tools/matched_3d_transforms/README.md>) | Fit four source-to-target models with mixed units and five mismatched landmarks in each branch. |
| [Hann window](<opencv tools/hann_window/README.md>) | Compare Fourier leakage before and after tapering an off-bin sinusoid. |
| [High-bit-depth codecs](<opencv tools/high_bit_depth_codecs/README.md>) | Verify exact 16-bit PNG and JPEG 2000 color/alpha or grayscale round trips, with explicit codec controls. |
| [Histogram thresholds](<opencv tools/histogram_thresholds/README.md>) | Visualize percentiles, mean, and median, and wire measured cutoffs into three threshold masks. |
| [Hough circle collections](<opencv tools/hough_circle_collections/README.md>) | Rank circles by native detection strength and draw only those within the desired radius range. |
| [Hough lines from sparse points](<opencv tools/point_set_lines/README.md>) | Find two gapped lines amid outliers, then sort and draw their supported spans. |
| [Hough polar lines](<opencv tools/hough_polar_lines/README.md>) | Compare the strongest lines under binary and intensity-weighted edge voting. |
| [Image arithmetic](<opencv tools/image_arithmetic/README.md>) | Subtract a blurred background and apply scalar gain to the signed residual. |
| [Image summary statistics](<opencv tools/image_statistics/README.md>) | Measure a selected patch and mark the extrema in source pixel coordinates. |
| [In-memory image codecs](<opencv tools/in_memory_image_codecs/README.md>) | Encode and decode 16-bit RGBA through a typed PNG packet and verify zero error. |
| [Intensity lookup table](<opencv tools/intensity_lut/README.md>) | Apply distinct intensity curves to an RGB ramp. |
| [Intensity profile](<opencv tools/intensity_profile/README.md>) | Plot the mean and locate the maximum in each selected column. |
| [Intensity transform](<opencv tools/intensity_transform/README.md>) | Clip a ramp, apply a natural logarithm, and recover the clipped values with exponentiation. |
| [Intensity-weighted center and orientation](<opencv tools/weighted_moments/README.md>) | Compare a 16-bit asymmetric brightness feature with analytic geometric/weighted centers, axes and covariance, then position an inspection region from its pose. |
| [Invert matrix](<opencv tools/matrix_inverse/README.md>) | Recover signals from a square calibration matrix and compare a rank-deficient pseudoinverse. |
| [Iterative phase correlation](<opencv tools/iterative_phase_correlation/README.md>) | Estimate a fractional-pixel shift and apply the inverse warp. |
| [Join images](<opencv tools/join_images/README.md>) | Compare a full inspection image with a filtered crop, separated by a gap. |
| [K-means clustering](<opencv tools/kmeans/README.md>) | Cluster image pixels and numeric samples, then inspect the color map, quantized image, and cluster plot. |
| [Reusable image clusters](<opencv tools/reusable_clusters/README.md>) | Train and reload fixed color palettes/HOG vocabularies; inspect other images, unknown pixels, selections and 16-bit RGB. |
| [K-nearest image classification](<opencv tools/knn_classification/README.md>) | Train/reload native HOG classifiers, inspect held-out orientations and reject unknown images, vote ties or wrong preprocessing. |
| [Image-descriptor PCA](<opencv tools/descriptor_pca/README.md>) | Ten HOG projects train/save reduced feature spaces, reuse matching classifiers, reconstruct descriptors and expose residual or revision failures on held-out windows. |
| [Image surface mixtures](<opencv tools/image_mixtures/README.md>) | Thirteen native EM projects train/reuse color and texture distributions, expose density versus posterior behavior, inspect selected support and compare known edits. |
| [Image-feature outliers](<opencv tools/feature_outliers/README.md>) | Thirteen HOG/covariance projects learn known-good variation, reuse sealed models, check held-out edits and expose a subtle miss, singular models and descriptor/PCA identity errors. |
| [Visual-word image retrieval](<opencv tools/visual_words/README.md>) | Twelve SIFT/ORB projects train reusable vocabularies, build portable galleries and rank held-out views, with empty/rejected queries, identity errors and a rearranged-layout control. |
| [LOGOS visual-word matches](<opencv tools/logos_visual_words/README.md>) | Verify a repeated-part panel with a pinned vocabulary and reject a look-alike before pose fitting. |
| [Instance-mask tracking](<opencv tools/instance_tracking/README.md>) | Eight original native-video projects keep temporal mask IDs through crossings and short occlusion, report ambiguity/expiry and preserve current masks, high depth and portable model assets. |
| [Native ALIKED/LightGlue ONNX](<opencv tools/native_lightglue/README.md>) | Six image-dependent native controls plus opt-in pinned pretrained pair qualification; scores, ROI, poses, depth and failure behavior. |
| [Native embedding index](<opencv tools/native_embedding_index/README.md>) | Ten original image-retrieval projects cover five metrics, stable filenames, normalized/disk galleries, rejection and checked model persistence. |
| [DNN layer profiling](<opencv tools/dnn_profiling/README.md>) | Thirteen original image-CNN projects inspect same-forward CPU layer timings, fusion, batch tails, disabled/unavailable collection and sealed models. |
| [Soft-NMS](<opencv tools/soft_nms/README.md>) | Thirteen original image-dependent proposal projects compare linear/Gaussian decay, hard suppression, classes, rounding, selections and filmstrip graphics. |
| [Quantized inference](<opencv tools/quantized_inference/README.md>) | Thirteen bundled Q/DQ controls and six prepared MobileNet comparisons check float fidelity, class changes, signed/unsigned scales, clipping and native errors. |
| [Multi-scale super-resolution](<opencv tools/multiscale_super_resolution/README.md>) | Thirteen pinned LapSRN projects return 2×/4×/8× heads in one forward, preserving independent grids, selection, depth and measured reference losses. |
| [Input-shift evaluation](<opencv tools/input_shift_evaluation/README.md>) | Eleven original projects compare exposure, blur and pose pairs, source-grid truth/agreement, raw scores and false rejects/accepts, including high depth and incomplete/mixed-reference controls. |
| [Local anomaly inspection](<opencv tools/local_anomaly/README.md>) | Twelve original projects train/load local reference banks, localize defects, preserve high depth and expose a missed weak defect, lighting false rejection and invalid model contracts. |
| [One-class image anomaly inspection](<opencv tools/one_class_svm/README.md>) | Train and reload on known-good grooves, compare native margins and reject a held-out synthetic gouge. |
| [Image-based regression](<opencv tools/image_regression/README.md>) | Fifteen original projects decode continuous model values, retain image/model identity and evaluate held-out residuals, with lighting, shape, checksum and batched-row controls. |
| [Pose-aligned part classification](<opencv tools/rotated_crop_classification/README.md>) | Eleven original projects compose measured blob poses, local crops and a sealed trained classifier inside reusable parallel inspections, with unmarked/alignment/coverage controls. |
| [HAAR/LBP cascade detection](<opencv tools/cascade_detection/README.md>) | Fifteen local projects use a public-domain NASA portrait to compare native score modes, two-size detection, selection, high depth, size fallback and pinned-model failures. |
| [HOG sliding-window detection](<opencv tools/hog_detection/README.md>) | Thirteen projects train a portable linear detector, find known parts over multiple scales, expose threshold extras, selection/high-depth controls and strict model failures. |
| [HOG detector training and hard negatives](<opencv tools/hog_detector_training/README.md>) | Fit from crops, mine separate backgrounds and compare held-out full-image false detections. |
| [Spatial vote grouping](<opencv tools/spatial_vote_grouping/README.md>) | Consolidate repeated boxes, preserve source members and keep nearby parts and classes separate. |
| [Pretrained object landmarks](<opencv tools/object_landmarks/README.md>) | Nine sealed MediaPipe Pose projects use a public-domain NASA portrait to show named skeletons, visibility/presence rules, missing points, blank/object rejection and absent poses; model confidence limits remain explicit. |
| [Random forest image classification](<opencv tools/rtrees_classification/README.md>) | Train/reload native forests with weights, importance and bounded OOB stopping; inspect held-out votes and explicit recognition/inspection failures. |
| [Image classifier evaluation](<opencv tools/classifier_evaluation/README.md>) | Run labeled sets with grouped captures, pinned images, confusion/per-class reports and explicit wrong/rejected/error controls. |
| [Classifier confidence calibration](<opencv tools/confidence_calibration/README.md>) | Fit a confidence mapping, verify it on held-out scores, and abstain on uncertain ONNX predictions. |
| [Image detector evaluation](<opencv tools/detector_evaluation/README.md>) | Edit labeled boxes and inspect IoU matches, misses, false positives, precision/recall/AP and native failure controls. |
| [ONNX engine dispatch](<opencv tools/dnn_engines/README.md>) | Compare Classic/New/Auto on frozen model bytes; inspect import evidence and an intentional classic rejection. |
| [Pretrained SSD detection](<opencv tools/ssd_detection/README.md>) | Decode separate box/class/score heads on a credited real photograph; compare source boxes to a hand-marked cup and exercise failed gates. |
| [YOLO layouts and source boxes](<opencv tools/yolo_detection/README.md>) | Compare pinned raw and derived row/channel outputs, rounded portrait/landscape letterboxing, class-aware NMS, duplicates and validation on a credited photograph. |
| [Overlapping tile detection fusion](<opencv tools/detection_tile_fusion/README.md>) | Parallel crop detectors, exact resized-tile source mapping, duplicate suppression, per-tile failures and hand-marked real-photo validation. |
| [Detection tracking and appearance](<opencv tools/detection_tracking/README.md>) | Native blob/YOLOX sequences, optional color appearance, identity switches, fragmented tracks and honest miss/expiry controls. |
| [Prompted segmentation](<opencv tools/prompted_segmentation/README.md>) | Pinned EfficientSAM point/box requests, inspectable native candidates, source masks, independent shape truth and normal/error controls. |
| [Overlapping tile segmentation](<opencv tools/segmentation_tile_fusion/README.md>) | Probability or label fusion, feathered overlap, source-grid coverage, seam continuity and current failure controls. |
| [Pinned text detection](<opencv tools/pinned_text_detection/README.md>) | PP-OCRv3 source polygons, rotated labels, split/joined tokens, selected ROI and explicit empty/count/truncation failures. |
| [OCR regions in batches](<opencv tools/ocr_batch/README.md>) | Native dynamic CTC batches, ordered source crops, per-read confidence/failures and an unchanged fixed-N CRNN baseline. |
| [Constrained OCR](<opencv tools/constrained_ocr/README.md>) | Eleven alphabet/lexicon projects: prefix search, exact label mass, forced-word rejection, file constraints and unchanged CRNN glyph reads. |
| [Learned image super-resolution](<opencv tools/super_resolution/README.md>) | Eight pinned FSRCNN projects compare reconstruction with interpolation and native-resolution geometry, cracks, noise, color, alpha and explicit high-depth conversion. |
| [Learned image restoration](<opencv tools/learned_restoration/README.md>) | Thirteen arithmetic/pinned DnCNN projects check same-grid denoising, context seams, masks, layouts, depth/alpha and erased faint defects against independent clean images. |
| [Monocular depth](<opencv tools/monocular_depth/README.md>) | Eleven arithmetic/pinned MiDaS projects check relative versus physical quantities, source support, known XYZ and real T-LESS depth comparisons. |
| [Learned stereo disparity](<opencv tools/learned_stereo/README.md>) | Twelve arithmetic/pinned HITNET projects check paired bindings, original pixel units, right-mask support, known XYZ and controlled shifts of licensed industrial texture. |
| [Learned optical flow](<opencv tools/learned_flow/README.md>) | Twelve arithmetic/pinned RAFT projects check first-to-second vectors, independent x/y scaling, endpoint masks, native flow-file/warp reuse and controlled industrial-image motion. |
| [Learned object tracking](<opencv tools/learned_tracking/README.md>) | Nine offline ViT projects include pinned weights and industrial-texture clips for warm-up, native score/loss, detector reseeding, region/motion/resource guards and both CPU engines. |
| [KAZE registration](<opencv tools/kaze_registration/README.md>) | Match extended KAZE descriptors with FLANN and recover a known translation. |
| [Labeled distance transform](<opencv tools/labeled_distance/README.md>) | Partition an image into nearest-seed zones and emit a mask for one zone. |
| [Laplacian pyramids](<opencv tools/laplacian_pyramid/README.md>) | Decompose an odd-sized 16-bit color image into signed bands, verify exact reconstruction, and remove the finest detail. |
| [Lena features and contrast](opencv tools/lena_features/README.md) | Enhance local contrast on Lena and inspect corners, Canny edges, and Hough line segments. |
| [Lena image inspection](opencv tools/lena/README.md) | Use a nested preprocessing ToolBlock, histogram and edge views, and template matching on Lena. |
| [Lena image registration](<opencv tools/lena_registration/README.md>) | Rotate Lena by a known angle, match ORB descriptors, estimate the homography, and inspect the aligned difference. |
| [Lens correction maps](<opencv tools/lens_correction_maps/README.md>) | Load a lens profile, build reusable coordinate maps, and straighten a synthetic distorted grid. |
| [Lens fit report](<opencv tools/lens_fit_report/README.md>) | Fit six circle-grid views, identify the largest reprojection error, and inspect parameter uncertainty. |
| [Calibration capture audit](<opencv tools/calibration_capture_audit/README.md>) | Compare capture coverage, repeat-fit stability and held-out errors on a known synthetic lens. |
| [Calibrated measurement uncertainty](<opencv tools/measurement_uncertainty/README.md>) | Measure a planar distance and propagate correlated pixel, pose and lens uncertainty. |
| [Native XYZ line fitting](<opencv tools/cloud_line_fit/README.md>) | Recover a measured axis with Welsch loss and retain source row IDs through clutter. |
| [Wide-angle object pose](<opencv tools/wide_angle_pose/README.md>) | Fit fisheye and omnidirectional poses and verify held-out source-pixel reprojections. |
| [Independently calibrated relative pose](<opencv tools/independent_relative_pose/README.md>) | Recover camera-to-camera geometry from unequal grids and mixed lenses. Inspect accepted matches and triangulate a cloud with optional metric scale. |
| [Lens map displacement](<opencv tools/lens_map_displacement/README.md>) | Measure correction strength and source coverage, and overlay directions on a heatmap. |
| [Linear channel transform](<opencv tools/channel_transform/README.md>) | Mix BGR channels and derive a grayscale difference image inside a region. |
| [Local structure tensor and orientation](<opencv tools/structure_tensor/README.md>) | Measure eigenvalues, confidence and unsigned normal/tangent directions on a 16-bit fixture; verify known axes and ambiguous corner/flat/weak probes. |
| [Local window statistics](<opencv tools/local_statistics/README.md>) | Distinguish a flat patch from a checker texture using local standard deviation. |
| [Log-polar rotation/scale registration](<opencv tools/logpolar_registration/README.md>) | Recover an independently known similarity, reject a symmetric pose and test an explicit orientation prior. |
| [Masks from signed labels](<opencv tools/label_masks/README.md>) | Select watershed boundaries and interiors directly from the label image. |
| [Matched-feature translation](<opencv tools/translation_registration/README.md>) | Fit a translation from SIFT matches and reproduce a known shifted view. |
| [Matrix structure and regularization](<opencv tools/matrix_structure/README.md>) | Mirror a triangle, add a scaled identity, and inspect the diagonal and trace before inversion. |
| [Measure image norms](<opencv tools/image_norm/README.md>) | Measure absolute and reference-relative norms inside a patch and apply an inclusive limit. |
| [Motion-compensated frame interpolation](<opencv tools/frame_interpolation/README.md>) | Generate a 16-bit intermediate frame, check independent image truth and coverage, and retain explicit source timing and lineage. |
| [MSER region detection](<opencv tools/mser_regions/README.md>) | Compare stable extremal regions detected with both polarities and bright-only detection. |
| [Multipage TIFF output](<opencv tools/multipage_tiff_output/README.md>) | Batch three pages and write a new lossless TIFF. |
| [Multiply matrices](<opencv tools/matrix_multiply/README.md>) | Use fitted calibration coefficients to predict new readings and apply offsets. |
| [Native background subtraction](<opencv tools/native_background/README.md>) | Compare OpenCV MOG2 and KNN foreground masks on a synthetic sequence. |
| [Native box tracking](<opencv tools/native_box_tracking/README.md>) | Compare CSRT and KCF tracking of a box in a synthetic image sequence. |
| [Bounded encoded video](<opencv tools/video_buffer/README.md>) | Decode original lossless color clips through short-read memory callbacks, inspect per-frame groups, and verify explicit end and resource failures. |
| [Seeded MIL box tracking](<opencv tools/mil_box_tracking/README.md>) | Replay annotated motion, region seeding, template reacquisition and deliberate region/work-limit failures with explicit readiness and no confidence claim. |
| [Color-distribution region tracking](<opencv tools/color_region_tracking/README.md>) | Teach MeanShift/CamShift from a box or editable region; follow translation/scale and inspect explicit loss, expiry and reseed behavior. |
| [Packed RAW10/RAW12 sensors](<opencv tools/packed_raw_sensor/README.md>) | Decode original MIPI byte fixtures with headers and padded rows, verify ADC counts, and demosaic an odd-origin crop using phase metadata. |
| [Packed remap coordinates](<opencv tools/packed_remap/README.md>) | Straighten a grid with floating and fixed-point maps, then compare pixel differences. |
| [Paste image patch](<opencv tools/paste_patch/README.md>) | Copy a masked crop onto the inspection image, clipping at the canvas edge. |
| [PCB motion](<opencv tools/pcb_motion/README.md>) | Replay two PCB photographs through DIS to estimate apparent motion. |
| [Dense-flow frame warping](<opencv tools/dense_flow_warp/README.md>) | Verify exact RGB16 motion, forward/pull direction, target/source ownership, invalid and occlusion-proxy masks, and a coverage gate. |
| [Variational optical-flow refinement](<opencv tools/flow_refinement/README.md>) | Improve a biased seed on known image motion; inspect residuals, source/donor support, selections and a deliberate quality failure before downstream warping. |
| [Image metadata round trips](<opencv tools/metadata_roundtrip/README.md>) | Preserve PNG/JPEG chunks, exact RGBA16 pixels and explicit EXIF orientation; verify fresh metadata after rotation and an unsupported-format failure. |
| [Native QR label generation](<opencv tools/qr_encoding/README.md>) | Generate checked text/Unicode labels, explicit quiet zones and grouped structured parts; inspect native readback and a deliberate capacity failure. |
| [Animated image codecs](<opencv tools/animation_codecs/README.md>) | Verify APNG/WebP pixels and frame timing, explicit GIF quantization, unbatch all frames for inspection, and preserve existing output files. |
| [Multipage TIFF buffers](<opencv tools/multipage_memory/README.md>) | Transport mixed-size/depth pages with typed payloads or raw bytes, select strided subsets and verify exact samples and decode guards. |
| [Image codec preflight](<opencv tools/codec_probe/README.md>) | Check readers, page/frame inventory and encoder availability, including Unicode filenames and diagnostic failures without pixel decoding. |
| [Optical-flow file round trips](<opencv tools/flow_file_roundtrip/README.md>) | Native signed motion-field transport, verified image-pair/direction metadata, exact and computed translation, bare interoperability and rejected wrong associations. |
| [Hit-or-miss binary patterns](<opencv tools/hit_or_miss/README.md>) | Edit signed kernels and find exact corners, endpoints, isolated pixels and junctions, with selected centers, border support and count judgments. |
| [Run-linked contours](<opencv tools/run_contours/README.md>) | Compare sparse boundaries, native hole-polygon limits, shifted selections and resource guards, with a reproducible allocation benchmark. |
| [Large-radius stack smoothing](<opencv tools/stack_blur/README.md>) | Compare variance-matched Gaussian filtering, noise, edge width and local native-call timing; inspect selected writes, uint16 preservation and guarded integer arithmetic. |
| [Pixel comparison](<opencv tools/pixel_comparison/README.md>) | Compare a background difference with a scalar to build a texture mask. |
| [Polar field rotation](<opencv tools/polar_fields/README.md>) | Rotate a Sobel gradient field by 90 degrees while preserving its magnitude. |
| [Polar image warp](<opencv tools/polar_image_warp/README.md>) | Unwrap a circular edge with a simulated defect and rewrap it into the source frame. |
| [Principal components](<opencv tools/principal_components/README.md>) | Fit PCA, project numeric rows, and compare reduced and full reconstruction. |
| [Pyramid mean-shift filtering](<opencv tools/mean_shift_filter/README.md>) | Flatten checkerboard color texture and separate the two color classes. |
| [Raw YUV decoding](<opencv tools/raw_yuv/README.md>) | Decode the same NV12 frame from raw bytes and a packed matrix. |
| [Recorded camera stabilization](<opencv tools/recorded_camera_stabilization/README.md>) | Replay real camera motion and measure raw and corrected error over the same coverage mask. |
| [Replace nonfinite samples](<opencv tools/nonfinite_replacement/README.md>) | Fill a known synthetic depth patch with a configured value, track the changed pixels, and verify the result. |
| [Rotated and scaled Hough matching](<opencv tools/generalized_hough_guil/README.md>) | Find a template with a different rotation and scale, and inspect its oriented outline. |
| [Rotated rectangle overlap](<opencv tools/rotated_rectangle_overlap/README.md>) | Fit a part footprint and measure overlap against a reference. |
| [Route image channels](<opencv tools/route_channels/README.md>) | Build a false-color image by routing two source channels and a zero-filled channel. |
| [Scale absolute to 8-bit](<opencv tools/scale_absolute/README.md>) | Convert signed Sobel responses to magnitudes and threshold both edge polarities. |
| [SIFT registration](<opencv tools/sift_registration/README.md>) | Match SIFT descriptors and recover a known image translation. |
| [Single template match](<opencv tools/template_matching/README.md>) | Crop a synthetic reference patch and locate it in the full image. |
| [Singular value decomposition](<opencv tools/matrix_svd/README.md>) | Keep the dominant measurement mode, inspect its retained energy, and apply the reconstructed matrix. |
| [Smooth a recorded camera path](<opencv tools/offline_camera_stabilization/README.md>) | Apply centered look-ahead to a recorded batch and replay corrected frames with their source tickets. |
| [Solve linear program](<opencv tools/linear_program/README.md>) | Allocate shared capacity or meet demand at minimum cost, with constraint slack and solver status. |
| [Solve linear system](<opencv tools/linear_system/README.md>) | Fit two calibration curves with a shared coefficient matrix and compare the residuals. |
| [Solve polynomial roots](<opencv tools/polynomial_roots/README.md>) | Fit a measurement curve, solve for its zero crossings, and compare with a quartic that has complex roots. |
| [Sort numeric table](<opencv tools/numeric_table_sort/README.md>) | Rank complete part records by score and compare that with independent column sorting. |
| [Source-over alpha composition](<opencv tools/alpha_composition/README.md>) | Compare straight, premultiplied and external-map alpha on original 16-bit layers against an exact-rational reference, including transparent backgrounds. |
| [Stereo depth and point cloud](<opencv tools/stereo_cloud/README.md>) | Rectify synthetic stereo images, estimate disparity, and reproject it to a measured 3D cloud. |
| [Stereo WLS confidence](<opencv tools/stereo_confidence/README.md>) | Gate disparity with a confidence image before reconstructing a partly occluded stereo pair. |
| [Stitch an ordered inspection scan](<opencv tools/stitch_scan_sequence/README.md>) | Automatically register a three-tile scan and measure only covered pixels. |
| [Stitch overlapping inspection views](<opencv tools/stitch_image_pair/README.md>) | Reconstruct a scan from two crops and verify covered pixels against the original. |
| [Structured-light Gray code](<opencv tools/structured_light/README.md>) | Generate synthetic Gray-code pattern images and decode projector correspondences. |
| [Phase-shift structured light](<opencv tools/phase_shift/README.md>) | Replay six exposures and recover subpixel projector X or Y through a shadow gap. |
| [Measured fringe phase unwrapping](<opencv tools/phase_unwrap/README.md>) | Compare relative and referenced phase on two regions separated by shadows. |
| [Metric silhouette pose tracking](<opencv tools/silhouette_tracking/README.md>) | Track a known part in video with edge overlays and verify its pose against ground truth. |
| [RGB-D template pose](<opencv tools/linemod_pose/README.md>) | Train two calibrated views and estimate a part pose in a different RGB-D capture. |
| [Prewarp a projector pattern](<opencv tools/projector_inverse_rectification/README.md>) | Map calibrated projector pixels into an ideal pattern and check recovery of six fiducials. |
| [Camera/projector calibration and reconstruction](<opencv tools/camera_projector/README.md>) | Fit a two-device rig and reconstruct a separate depth step from projector correspondences. |
| [Subpixel patch extraction](<opencv tools/subpixel_crop/README.md>) | Crop around a refined template center and map patch coordinates back to the scene. |
| [Subpixel template locations](<opencv tools/subpixel_template/README.md>) | Compare integer and refined template matches against two known fractional placements. |
| [Temporal non-local means](<opencv tools/temporal_nlm/README.md>) | Denoise the middle frame of a short sequence and preserve its ticket. |
| [Temporal pixel statistics](<opencv tools/temporal_pixel_statistics/README.md>) | Verify per-pixel noise, weighted support and channel/source covariance on known image sequences, including region and deliberate ticket/memory failures. |
| [QR backend comparisons](<opencv tools/qr_backends/README.md>) | Compare standard/ArUco reading, independent camera corners and exact modules on cluttered, rotated, small, multiple, selected and blank scenes. |
| [Structured-append QR](<opencv tools/qr_structured_append/README.md>) | Recover shuffled image/scene fragments; reject missing, duplicate, mismatched, parity-colliding and damaged sets without partial payload events. |
| [Feature/matcher evaluation](<opencv tools/feature_evaluation/README.md>) | Measure center repeatability and precision/recall with independent image transforms, shared support, existing matchers and deliberate failure cases. |
| [Calibrated mosaic layout reuse](<opencv tools/mosaic_layout_reuse/README.md>) | Reuse sealed planar geometry with stable source IDs, reordered/missing views, unchanged canvas coordinates and explicit coverage/failure policies. |
| [Registered-view replay](<opencv tools/registered_view_replay/README.md>) | Preserve independent acquisitions with union/common-valid crops, mask holes, native placement and per-ticket serial inspections. |
| [Relative image frequency response](<opencv tools/frequency_response/README.md>) | Measure gain/phase only at excited reference frequencies, with exact blur, shift, brightness and selection examples. |
| [Saved motion trajectories](<opencv tools/motion_trajectory/README.md>) | Capture and reload clip-bound affine corrections, preserve current tickets and pixels, and verify timing, omissions and native fit/replay parity. |
| [Neighbor restoration](<opencv tools/neighbor_restoration/README.md>) | Reuse sharper registered detail with explicit target blur, change rejection, original coverage and per-neighbor contribution masks. |
| [Rolling-shutter correction](<opencv tools/rolling_shutter/README.md>) | Fit validated row motion, correct six-frame video and 16-bit color, preserve current parts and inspect support/nonlinear source maps. |
| [Background reference restoration](<opencv tools/background_reference/README.md>) | Capture sealed clean scenes, restore MOG2/KNN before the first current part, protect learning and verify restart/replay masks. |
| [Image-track prediction](<opencv tools/image_tracking/README.md>) | Follow position, scale and angle through missed blob detections; inspect uncertainty, expiry, reacquisition and filmstrip overlays. |
| [Periodic detector refresh](<opencv tools/detector_refresh/README.md>) | Schedule any detector at a cadence, refine existing parts with local image motion and inspect entry, loss, freshness and call budgets. |
| [Video timing controls](<opencv tools/video_timing/README.md>) | Observe actual variable, repeated, backward, zero and wrongly declared clocks, reference errors and paced loop resets. |
| [Video at requested time](<opencv tools/video_time/README.md>) | Select nearest/earlier/later frames, verify actual native positions and explicitly reject excessive time error. |
| [Live network video](<opencv tools/network_video/README.md>) | Program-owned loopback streams, bounded reconnect and Stop, tickets and explicit image-tracker resets. |
| [Paced video replay](<opencv tools/paced_video/README.md>) | Play at media speed, select stride/speed, stop/resume pending frames and reset image tracking on loop boundaries. |
| [TIFF page sequence](<opencv tools/tiff_page_sequence/README.md>) | Replay a three-page 16-bit TIFF as separately ticketed images. |
| [TIFF page access](<opencv tools/tiff_page_access/README.md>) | Select arbitrary pages from a 257-page mixed-depth stack, inspect bounded cache hits and conversions, and exercise explicit range/workspace errors. |
| [Tile image](<opencv tools/tile_image/README.md>) | Repeat a reference in a 2 × 3 grid and find all six copies with template matching. |
| [Multiband inspection mosaics](<opencv tools/multiband_mosaic/README.md>) | Compare Float64/native composition, exposure gain and aligned tile halos on a real PCB photograph, with an explicit native-depth guard. |
| [Tiled inspection mosaic](<opencv tools/tiled_scan_mosaic/README.md>) | Register twelve views and render bounded windows beyond dense-canvas limits, preserving source coordinates. |
| [Tilted window statistics](<opencv tools/tilted_statistics/README.md>) | Measure two diagonal patches using batched 45-degree windows. |
| [Transpose image](<opencv tools/transpose_image/README.md>) | Reflect a crop across its anti-diagonal and map points back to the original image. |
| [TSDF depth fusion](<opencv tools/tsdf_fusion/README.md>) | Fuse posed synthetic depth frames into a volume and render the extracted point cloud. |
| [Colored TSDF fusion](<opencv tools/colored_tsdf_fusion/README.md>) | Fuse posed RGB-D with confidence filtering and check surface geometry and color. |
| [Independent TSDF target view](<opencv tools/colored_tsdf_fusion/tsdf_target_raycast.json>) | Recover target-camera depth, normals, RGB and validity from a fused surface. |
| [Bounded HashTSDF growth](<opencv tools/hash_tsdf_growth/README.md>) | Compare a six-pose growing volume with a seed-only allocation. |
| [Deforming depth surface](<opencv tools/deforming_depth_surface/README.md>) | Track a fixed-view bending sheet through a depth hole and a dropped exposure, with analytic geometry for verification. |
| [Depth-fusion trajectory](<opencv tools/depth_trajectory/README.md>) | Estimate a metric path from recorded depth, recover after a dropped frame and inspect the fused surface. |
| [TV-L1 denoising](<opencv tools/tvl1_denoising/README.md>) | Fuse three aligned views to suppress impulse noise. |
| [Unicode inspection labels](<opencv tools/unicode_annotations/README.md>) | Compose Latin, Greek and Cyrillic labels over an original 16-bit fixture with selectable drawing layers, preserved tickets and a bundled licensed font. |
| [Validate lens calibration](<opencv tools/validate_lens_calibration/README.md>) | Check a saved profile on a separate circle-grid view and overlay the reprojection residuals. |
| [Video codec round trip](<opencv tools/video_codec_roundtrip/README.md>) | Record/replay original moving color targets and qualify six lossless/lossy codecs for exact pixels or bounded error, count, order and rate. |
| [Voronoi cells](<opencv tools/voronoi_cells/README.md>) | Divide an image around five detected centers and measure intensities inside the selected cell. |
| [Watershed separation](<opencv tools/watershed/README.md>) | Separate touching parts using distance-peak seeds or points placed on the image. |
| [ScanSegment superpixels](<opencv tools/scan_superpixels/README.md>) | Measure panel boundary recall and reconstruct a mask from filterable superpixel labels. |
| [PCT texture signatures](<opencv tools/pct_texture_signatures/README.md>) | Compare seeded color and texture signatures on normal and defective patches, with ticket judgments. |

## scikit-image tools

Measurements, thresholding, restoration, morphology and mesh extraction using scikit-image. See [setup and examples](<skimage tools/README.md>).

| Example | Demonstrates |
| --- | --- |
| [scikit-image advanced thresholding](<skimage tools/skimage_thresholding/README.md>) | Compare Multi-Otsu classes, global estimators and local thresholds without reducing 16-bit intensity units. |
| [Rolling-ball background subtraction](<skimage tools/rolling_ball/README.md>) | Correct uneven 16-bit lighting and separate three bright defects. |
| [Total variation denoising](<skimage tools/tv_denoising/README.md>) | Compare noise suppression and edge retention across three TV solvers. |
| [Wavelet denoising and cycle spinning](<skimage tools/wavelet_denoising/README.md>) | Compare wavelet thresholding and shifted averages on a seeded noise fixture. |
| [Deconvolution](<skimage tools/deconvolution/README.md>) | Compare three restorations of a target with known blur using one shared PSF. |
| [Biharmonic inpainting](<skimage tools/biharmonic_inpainting/README.md>) | Reconstruct masked gaps on a 16-bit surface while preserving known pixels. |
| [Label cleanup](<skimage tools/label_cleanup/README.md>) | Compact sparse segmentation IDs and remove border components before measurement. |
| [Label expansion and join](<skimage tools/label_expansion_join/README.md>) | Grow with per-axis spacing, refine a segmentation, and look up both source labels. |
| [Random walker segmentation](<skimage tools/random_walker/README.md>) | Segment a noisy target from editable marker points and inspect class probabilities. |
| [Active contours](<skimage tools/active_contours/README.md>) | Refine an editable outline around a 16-bit target using edges or region intensities. |
| [Morphological active contours](<skimage tools/morphological_contours/README.md>) | Grow an editable seed using intensity statistics or an edge indicator. |
| [SLIC superpixels](<skimage tools/slic_superpixels/README.md>) | Fit and measure superpixels inside an editable selection on a 16-bit color panel. |
| [Superpixel comparison](<skimage tools/superpixel_comparison/README.md>) | Compare SLICO, Felzenszwalb, and Quickshift and inspect Quickshift hierarchy outputs. |
| [Morphological reconstruction](<skimage tools/morphological_reconstruction/README.md>) | Open and close a 16-bit plate by reconstruction and inspect which pixels changed from the seed. |
| [Small objects and holes](<skimage tools/size_cleanup/README.md>) | Compare connectivity when removing small objects and filling holes on a binary plate. |
| [Height-based extrema](<skimage tools/height_extrema/README.md>) | Compare bright peaks and dark basins with known contrast on a 16-bit fixture. |
| [Local maxima and minima](<skimage tools/local_extrema/README.md>) | Compare plateau masks and coordinates when diagonal neighbors and border settings change. |
| [Convex hull masks](<skimage tools/convex_hull_masks/README.md>) | Compare a global hull with the union and overlap of per-object hulls. |
| [Component tree and area opening](<skimage tools/area_opening/README.md>) | Reuse a component tree across two area filters on a 16-bit panel. |
| [Area closing and diameter filters](<skimage tools/component_attribute_filters/README.md>) | Compare pixel area and bounding-box extent on dark and bright features. |
| [Ridge filter comparison](<skimage tools/ridge_comparison/README.md>) | Compare Frangi, Meijering, Sato and hybrid Hessian on narrow and broad ridges in a 16-bit panel. |
| [Farid edges and frequency filtering](<skimage tools/edges_and_frequency/README.md>) | Detect rotated edges, keep a middle spatial frequency, and taper a scan with a Hamming window. |
| [Co-occurrence by distance and angle](<skimage tools/cooccurrence_angles/README.md>) | Measure how stripes change by direction and distance, and compare full-frame and region pair counts. |
| [Scale-space blob detection](<skimage tools/scale_space_blobs/README.md>) | Compare LoG, DoG, and DoH centers and radii on three reference disks. |
| [Scale-space volume blobs](<skimage tools/volume_blobs/README.md>) | Detect a feature with LoG and DoG and recover its physical center on a rotated volume grid. |
| [Corner response and local peaks](<skimage tools/corner_peaks/README.md>) | Compare Förstner and Kitchen–Rosenfeld peaks on bright and dark rectangles. |
| [Hessian determinant](<skimage tools/hessian_determinant/README.md>) | Compare exact and box-filter determinant signs on a quadratic bowl and saddle. |
| [Haar-like descriptors](<skimage tools/haar_like_descriptors/README.md>) | Reuse rectangle features on two ramps and verify the response to twice the slope. |
| [Dense DAISY descriptor matching](<skimage tools/dense_daisy/README.md>) | Match 63 selected grid positions across a known translation of a 16-bit texture. |
| [Phase cross-correlation](<skimage tools/phase_cross_correlation/README.md>) | Align subpixel and partly obscured 16-bit inputs with moving-to-reference transforms. |
| [Log-polar rotation and scale](<skimage tools/logpolar_similarity/README.md>) | Use the scikit-image log-polar backend to recover the inverse of a known similarity transform. |
| [Dense optical flow](<skimage tools/dense_optical_flow/README.md>) | Compare TV-L1 and iterative Lucas–Kanade, and warp a 16-bit image across a known subpixel shift. |
| [scikit-image region measurements](<skimage tools/skimage_region_properties/README.md>) | Measure shape, topology, moments and channel intensities; select a ring and reconstruct its mask. |
| [Skeletonization and spur pruning](<skimage tools/skeleton_pruning/README.md>) | Extract a binary centerline and visualize the short branches removed from it. |
| [TSDF mesh extraction](<skimage tools/tsdf_mesh/README.md>) | Fuse posed depth into metric triangles while preserving holes in the observed surface. |

## SimpleITK Tools

The separate [SimpleITK Tools](<SimpleITK Tools/README.md>) folder contains three
public Medical Segmentation Decathlon MRI cases with expert labels (CC BY-SA 4.0).
Each workflow has projects for cases 001, 003 and 004, with attribution and expected
measurements. Install the optional `simpleitk` extra in the app environment.

| Example | Demonstrates |
| --- | --- |
| [Inspect an MRI volume](<SimpleITK Tools/mri_processing/README.md>) | Compare native previews of a real scan, its Gaussian-smoothed volume and an Otsu intensity mask. |
| [Resample MRI labels](<SimpleITK Tools/reference_resampling/README.md>) | Apply a known physical transform and its inverse and verify exact label recovery. |
| [Locate points on an MRI](<SimpleITK Tools/physical_coordinates/README.md>) | Convert between XYZ voxels and physical coordinates, including subvoxel and outside cases. |
| [Review four MRI planes](<SimpleITK Tools/plane_review/README.md>) | View a real MRI and expert label in three orthogonal planes and one oblique plane through the same point. |
| [Measure expert MRI labels](<SimpleITK Tools/label_statistics/README.md>) | Report per-label physical size and MRI intensity, then use a centroid to position the linked viewer. |
| [Compare MRI label boundaries](<SimpleITK Tools/label_boundaries/README.md>) | Measure overlap and physical boundary error after a known displacement of the expert labels. |
| [Clean up an MRI label volume](<SimpleITK Tools/volume_morphology/README.md>) | Apply calibrated 3D morphology and measure the retained component on a real MRI grid. |
| [Grow a region from an MRI seed](<SimpleITK Tools/seeded_region_growing/README.md>) | Use the same physical seed to compare three intensity-based region-growing methods. |
| [Trace arrival times from an MRI seed](<SimpleITK Tools/fast_marching/README.md>) | Compute arrival times and overlay the region reached within a time limit. |
| [Evolve an MRI contour toward edges](<SimpleITK Tools/geodesic_contour/README.md>) | Evolve a starting region with a native geodesic level set and compare the result to expert labels. |
| [Split MRI intensities into classes](<SimpleITK Tools/multi_otsu/README.md>) | Compare whole-volume and masked Multi-Otsu fits and color the class labels on one slice. |
| [Select expert MRI labels](<SimpleITK Tools/label_selection/README.md>) | Keep or exclude expert labels to produce separate label images, binary masks, and MRI overlays. |
| [Mask MRI intensities](<SimpleITK Tools/apply_mask/README.md>) | Use complementary rules from one expert label map to keep or erase MRI intensities. |
| [Fuse MRI label maps](<SimpleITK Tools/label_voting/README.md>) | Combine three shifted label maps and review where the inputs disagree. |
| [Compose MRI label maps](<SimpleITK Tools/label_composition/README.md>) | Assign distinct IDs to two masks, reconstruct the expert labels, and inspect overlapping assignments. |
| [Correct MRI intensity bias](<SimpleITK Tools/n4_bias_correction/README.md>) | Estimate a smooth N4 field and compare original and corrected MRI intensities. |
| [Compare MRI smoothing methods](<SimpleITK Tools/anisotropic_diffusion/README.md>) | Review the original, diffusion-smoothed and Gaussian-smoothed MRI with the same display window. |
| [Compare bilateral and median MRI smoothing](<SimpleITK Tools/bilateral_median/README.md>) | Compare a physical-and-intensity Gaussian weighting with a box median on the same MRI slice. |
| [Compare MRI derivative responses](<SimpleITK Tools/image_derivatives/README.md>) | Inspect gradient magnitude, signed Laplacian and LoG on a common physical plane. |
| [Recover a known MRI translation](<SimpleITK Tools/translation_registration/README.md>) | Register a deliberately shifted MRI and check the recovered expert labels. |
| [Recover a known rigid MRI transform](<SimpleITK Tools/rigid_registration/README.md>) | Fit physical rotation and translation on a real MRI and compare label overlap. |
| [Recover a known MRI similarity transform](<SimpleITK Tools/similarity_registration/README.md>) | Fit scale, rotation and translation and apply the result to expert labels. |
| [Refine a known MRI affine transform](<SimpleITK Tools/affine_registration/README.md>) | Chain similarity and affine fits to recover nonuniform scaling and shear on a real MRI. |
| [Start MRI registration from landmarks](<SimpleITK Tools/landmark_registration/README.md>) | Seed affine registration with paired physical points and review the residuals. |
| [Register a larger MRI shift from coarse to fine](<SimpleITK Tools/multiresolution_registration/README.md>) | Use three pyramid levels to recover a known physical shift and inspect each level's fit. |
| [Replay a saved MRI transform](<SimpleITK Tools/saved_transform_replay/README.md>) | Reuse a fitted matrix with its physical grids and saved intensity settings. |
| [Replay a saved composite MRI transform](<SimpleITK Tools/composite_transform/README.md>) | Apply fitted local and global registration in a single resampling pass. |
| [Map MRI landmarks with a saved transform](<SimpleITK Tools/composite_transform/README.md#review-physical-landmarks>) | Compare physical landmarks on the reference and mapped MRI slices. |
| [Benchmark registration on PROTEAS MRI](<SimpleITK Tools/proteas_benchmark/README.md>) | Recover known physical shifts across contrasts and visits, and measure reference-label overlap. |
| [Register and score medical labels](<SimpleITK Tools/registration_toolblock/README.md>) | Import a reusable registration ToolBlock or replay paired volumes with per-case scores. |
| [Read paired DICOM MRI series](<SimpleITK Tools/dicom_series/README.md>) | Choose a Series Instance UID and reconstruct a volume from physically ordered slices. |
| [Replay paired MRI cases](<SimpleITK Tools/volume_replay/README.md>) | Use Run All with paired images and labels, filename tickets and per-case overlap. |
| [Replay and assemble overlapping MRI tiles](<SimpleITK Tools/tiled_mri/README.md>) | Read eight bounded tiles, trim their halos and assemble a thresholded volume on its physical grid. |
| [Replay cryo-EM tiles from MRC and VTK](<SimpleITK Tools/cryo_em_tiles/README.md>) | Stream and reassemble the same public density map crop in two formats. |
| [Replay BOLD fMRI time frames](<SimpleITK Tools/fmri_time_frames/README.md>) | Select 3D frames from a 4D excerpt and inspect the source time and unchanged spatial grid. |
| [Restore medical metadata from a verified sidecar](<SimpleITK Tools/metadata_sidecar/README.md>) | Verify NIfTI bytes before restoring the original geometry and tags. |
| [Recover a local MRI deformation](<SimpleITK Tools/bspline_registration/README.md>) | Fit a local B-spline deformation and apply the resulting physical displacement to expert labels. |
| [Inspect MRI deformation quality](<SimpleITK Tools/jacobian_diagnostics/README.md>) | Measure a displacement field and review regions outside the allowed determinant range. |
| [Invert a known MRI displacement](<SimpleITK Tools/inverse_displacement/README.md>) | Recover the original grid with a reverse field and inspect round-trip coverage. |
| [Metadata roundtrip](<SimpleITK Tools/metadata_roundtrip/README.md>) | Physical slice extraction, OpenCV processing, exposed/remerged tags and metadata review. |
| [Physical crop/resize](<SimpleITK Tools/geometry_roundtrip/README.md>) | Correct origin, spacing and direction after OpenCV pixel-center transforms. |
| [Label roundtrip and overlap](<SimpleITK Tools/label_roundtrip/README.md>) | Reinsertion of a processed expert-label slice and independently checked Dice/Jaccard. |
| [Random walker volume](<SimpleITK Tools/random_walker_volume/README.md>) | Segment a calibrated volume from sparse markers and check overlap with synthetic ground truth. |
| [Morphological active contour volume](<SimpleITK Tools/morphological_contour_volume/README.md>) | Compare two active contour methods against a known ellipsoid and review a mask slice. |
| [SLIC supervoxels](<SimpleITK Tools/slic_volume/README.md>) | Segment a masked scalar volume using physical spacing and review the label and boundary slices. |
| [Morphological reconstruction volume](<SimpleITK Tools/reconstruction_volume/README.md>) | Use 6 or 26 neighbors to reconstruct a seeded volume and compare the reconstructed slices. |
| [Convex hull volume](<SimpleITK Tools/convex_hull_volume/README.md>) | Fill the span between two blocks and inspect the hull and added voxel slices. |

## Optional packages

Find package-specific tools in the toolbox under **Optional packages** and open
their projects from the [package example index](<Optional packages/README.md>).

## Custom tools

Project-defined inspection algorithms, region/metrology tools and integrations with other libraries. See the [category guide](<custom tools/README.md>).

| Example | Demonstrates |
| --- | --- |
| [Adaptive background correction](<custom tools/adaptive_background/README.md>) | Flatten a lighting gradient so a fixed threshold finds a dark defect. |
| [L0 image smoothing](<custom tools/l0_smoothing/README.md>) | Compare two smoothing weights with Gaussian blur on a 16-bit step and narrow stripe. |
| [Classical multi-frame super-resolution](<custom tools/multi_frame_super_resolution/README.md>) | Reconstruct a 2× image from five shifted observations and measure detail recovery against bicubic and known truth. |
| [Run-length binary morphology](<custom tools/run_length_morphology/README.md>) | Open sparse plate masks by processing foreground runs and verify exact agreement with dense OpenCV. |
| [Spatial texture covariance](<custom tools/spatial_texture_covariance/README.md>) | Compare selected patch covariances and distinguish a texture direction defect from a brightness change. |
| [Trimap alpha matting](<custom tools/trimap_matting/README.md>) | Recover soft opacity from a grayscale trimap and compare against analytic ground truth. |
| [Build flat-field references](<custom tools/flat_field_reference/README.md>) | Estimate bright/dark maps from repeated captures, compare mean/median handling and verify a held-out color image. |
| [Camera health monitoring](<custom tools/camera_health/README.md>) | Train a frozen image history; check background/fiducial movement, per-region lighting and focus with warning/alarm limits on a real PCB photograph. |
| [Clip line segments](<custom tools/clip_line_segments/README.md>) | Measure the portion of a long detected edge inside a rectangular inspection window. |
| [Combined inspection regions](<custom tools/combined_regions/README.md>) | Subtract the center of a circle and union the resulting ring with a second part region. |
| [Controlled image distortion fixtures](<custom tools/distortion_fixture/README.md>) | Generate reproducible shear, perspective and lens-like warps, inspect analytic donor probes and reuse typed maps against independent 16-bit RGB references. |
| [Debounce foreground components](<custom tools/foreground_debounce/README.md>) | Confirm a moving part, reject intermittent glints/shadows, and require reconfirmation after a missed acquisition using exact expected masks. |
| [Depth hole filling](<custom tools/depth_hole_filling/README.md>) | Fill small enclosed depth gaps and mark estimated samples before point-cloud reconstruction. |
| [Fitted ellipse inspection band](<custom tools/fitted_shape_region/README.md>) | Fit a rotated ellipse, subtract a smaller fitted region from a larger one, and measure the selected edge band. |
| [Flat-field illumination correction](<custom tools/flat_field/README.md>) | Remove a lighting gradient using bright and dark references while retaining a synthetic defect. |
| [Lens map files](<custom tools/lens_map_files/README.md>) | Reload a saved map pair and straighten a synthetic grid using the restored maps. |
| [SuperPoint v6 extraction and matching](<custom tools/superpoint_v6/README.md>) | Run a pinned trained detector in OpenCV 5, filter a resized image by region, and check planar translation with LightGlue. |
| [Line-pair metrology](<custom tools/line_pair_metrology/README.md>) | Detect cropped edges, align fitted lines to the original image, and judge corner angles or parallel gaps. |
| [Minimum spanning tree](<custom tools/minimum_spanning_tree/README.md>) | Find and overlay the shortest network connecting five detected centers using Delaunay edges. |
| [Motion deblur](<custom tools/motion_deblur/README.md>) | Restore a frame blurred by an eight-pixel horizontal motion path. |
| [Path intensity profile](<custom tools/path_intensity_profile/README.md>) | Sample all color channels along a bent path and preserve excluded samples. |
| [Common-pitch image profiles](<custom tools/profile_resampling/README.md>) | Align measured profiles on exact pixel/physical grids, preserve source coordinates and invalid gaps, and compare antialiased decimation. |
| [Reference-guided cast shadows](<custom tools/reference_shadows/README.md>) | Restore a clear/shadow pair with exact 16-bit RGB pixel and defect-contrast truth; inspect a deliberately rejected nonuniform model. |
| [Regions through image transforms](<custom tools/transformed_regions/README.md>) | Carry a region through crop, resize, and rotation, then measure the transformed selection. |
| [Seeded random images and noise](<custom tools/seeded_noise/README.md>) | Compare two independently scheduled noise branches for exact agreement. |
| [Signal/background contrast](<custom tools/region_contrast/README.md>) | Compare known 16-bit RGB patches, verify channel CNR and expected strong/weak outcomes, and inspect an intentional overlap error. |
| [Slanted-edge sharpness](<custom tools/slanted_edge_sharpness/README.md>) | Compare original sharp/blurred edges using ESF/SFR, MTF50 and an inclusive inspection limit. |
| [Trained patterns and oriented edges](<custom tools/trained_patterns/README.md>) | Train geometric and ORB references, match them in a synthetic scene, and measure oriented edges. |
| [Wiener deblur](<custom tools/wiener_deblur/README.md>) | Recover detail after a known Gaussian blur and measure the change in RMSE. |
| [Motion blur estimation](<custom tools/motion_blur_estimation/README.md>) | Infer a conditional line PSF, validate on separate tiles and restore only accepted cases. |

## Control flow tools

Pipeline splitting, joining, branching, batching, synchronization, queues and decisions. Optical-flow algorithms belong with their vision library.

| Example | Demonstrates |
| --- | --- |
| [Coordinated camera inputs](<control flow tools/input_coordination/README.md>) | Join two synthetic camera images to a simulated PLC part counter by ticket. |
| [Parallel inspection of 25 parts](<control flow tools/parallel_parts/README.md>) | Find 25 synthetic parts and run a reusable inspection around each part pose. |
| [Queued image inspection](<control flow tools/queued_input/README.md>) | Place a FIFO image queue ahead of the 25-part parallel inspection. |
| [Ticket results and final judgment](<control flow tools/ticket_results/README.md>) | Track block results for a synthetic acquisition and publish a final judgment before a pass-only branch. |
| [Ticketed control flow](<control flow tools/control_flow/README.md>) | Group three synthetic acquisitions and exercise split, join, routing, and FIFO reordering with tickets. |
| [Ticketed recipes](<control flow tools/recipes/README.md>) | Select recipe settings and trained models, then coordinate shape and texture results for a final judgment. |

## User tools and plugins

Examples of writing a Python block or packaging a reusable ToolBlock.

| Example | Demonstrates |
| --- | --- |
| [Custom Python invert block](user_tools/custom_invert/README.md) | Edit an inversion band in a plugin popup and preview it with numeric and cross-field validation. |
| [Assistant/API authoring](user_tools/assistant_workflow/README.md) | Build a saved graph, add a reusable validated plugin, review result graphics and replay a controlled pass/fail case through the JSON API. |
| [Inspect shapes ToolBlock](user_tools/inspect_shapes/README.md) | Reuse threshold and contour inspection with a nested preprocessing graph. |
| [Registered defect inspection ToolBlock](user_tools/registered_defect_inspection/README.md) | Align a sample to a reference with ECC, difference the images, and find defect blobs. |
