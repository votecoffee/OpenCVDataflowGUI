# OpenCV Python Samples

Saved projects that recreate selected examples from the official
[OpenCV 5.x Python sample tree](https://github.com/opencv/opencv/tree/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python).
Follow the [source inventory](inventory.md) and [roadmap issue](https://github.com/votecoffee/OpenCVDataflowGUI/issues/22)
for coverage and remaining work.

Open a project from its guide, run the graph, and open a block's **Results** tab
to inspect its image. The projects run offline on bundled assets, including
[VisA PCB photos](../assets/showcase/SOURCES.md#visa-pcb-photographs) under
CC BY 4.0 and [synthetic shapes and segmentation fixtures](assets/README.md). Each guide names
the upstream source and explains its substitute inputs and controls.

| Project | Result |
| --- | --- |
| [Canny edge detection](canny_detector/README.md) | Canny mask and original colors at detected edges. |
| [Read a pneumatic drill spectrogram](wav_spectrogram/README.md) | Find four recorded drill starts and sample a calibrated time-frequency bin. |
| [Grayscale histogram equalization](histogram_equalization/README.md) | Compare grayscale input and equalized output. |
| [HSV range thresholding](hsv_in_range/README.md) | Replay two photographs and threshold blue pixels in HSV. |
| [Weighted blend](weighted_blend/README.md) | Combine two images with a shared ticket and editable weights. |
| [Open, preview, save and crossfade a PCB photo](image_preview_and_crossfade/README.md) | Try a first image project, then use live Alpha changes to review a controlled registration shift. |
| [Read pixels and review edge polarity on a PCB](image_matrix_operations/README.md) | Sample raw channels in a crop, edit one pixel on a separate branch and compare signed Sobel values with their display. |
| [Erosion and dilation](erosion_and_dilation/README.md) | Compare parallel morphology branches with independent kernels. |
| [Compare four smoothing filters](smoothing/README.md) | Box, Gaussian, median and bilateral filtering on the same color image. |
| [Normalized mean kernels with Filter2D](filter2d_mean/README.md) | Compare all five of the tutorial's normalized kernels, from 3 × 3 to 11 × 11. |
| [Compare constant and replicated borders](border_modes/README.md) | Inspect two five-percent border modes and the output coordinate offset. |
| [Laplacian edge response](laplacian_edges/README.md) | Keep the signed 16-bit derivative and reproduce its 8-bit absolute display. |
| [Compare all five global threshold modes](threshold_modes/README.md) | Inspect the five native threshold modes at the same intensity cutoff. |
| [Affine warp and rotation](affine_warp_rotate/README.md) | Solve a three-point affine warp, then rotate and scale its result. |
| [Remap with four coordinate fields](remap_coordinate_fields/README.md) | Compare the center zoom and three reversal maps from the tutorial. |
| [Gaussian pyramid steps](gaussian_pyramid_steps/README.md) | Replay up, down, and down-then-up operations as explicit graph branches. |
| [Find contours and their hierarchy](contour_tree/README.md) | Trace Canny edges into ordered outlines and inspect parent-child links. |
| [Compare contour hulls](convex_hulls/README.md) | Overlay convex hulls on a notched outline and a separate ellipse. |
| [Contour moments and centroids](contour_moments/README.md) | Inspect area, perimeter, and moment-derived centroid for each outline. |
| [Rotated rectangle and ellipse fit](rotated_boxes_ellipses/README.md) | Fit a minimum-area rectangle and a standard ellipse to the same outline. |
| [Shi–Tomasi corner detection](shi_tomasi_corners/README.md) | Find up to 23 strong corners and inspect their image coordinates. |
| [Refine corners to subpixel coordinates](subpixel_corners/README.md) | Compare Shi–Tomasi seeds with the corresponding cornerSubPix positions. |
| [Harris corner response](harris_response/README.md) | Inspect the signed response, normalized preview and a bright-response mask. |
| [Standard and probabilistic Hough lines](hough_line_transforms/README.md) | Compare standard polar peaks with finite probabilistic line segments. |
| [Gradient Hough circles](hough_gradient_circles/README.md) | Detect three circles and view their fitted centers and radii. |
| [Padded DFT magnitude spectrum](fourier_magnitude/README.md) | Inspect the centered log-magnitude preview of a zero-padded spectrum. |
| [DFT snippet and inverse round trip](fourier_roundtrip/README.md) | View the padded spectrum and reconstruct the original crop from its coefficients. |
| [Linear contrast and brightness](basic_linear_gain_bias/README.md) | Apply the same gain and bias to all three color channels with saturation. |
| [Compare gain, bias and gamma correction](linear_and_gamma_correction/README.md) | Compare absolute linear scaling and a nonlinear gamma curve side by side. |
| [Sharpen with a matrix mask](matrix_mask_sharpen/README.md) | Compare the cross-shaped sharpening kernel with reflected and zeroed borders. |
| [Fixed and floating flood fill](flood_fill_ranges/README.md) | Compare seed-relative and neighbor-relative fills on a color ramp. |
| [GrabCut with rectangles and labeled seeds](grabcut_initialization/README.md) | Compare a rectangle-initialized cut with a cut guided by editable class masks. |
| [Distance and nearest edge labels](labeled_edge_distance/README.md) | Inspect both the approximate distance to a Canny edge and its nearest component label. |
| [Watershed with editable seeds](watershed_with_point_seeds/README.md) | Use saved foreground points and a background ring to split two regions. |
| [Opening, closing, gradient and hats](morphological_transforms/README.md) | Compare all five morphology operations in parallel with the same kernel. |
| [Compare template matching methods](template_matching_methods/README.md) | Compare six native methods and a masked squared-difference search. |
| [Correlate a selected image patch](patch_correlation_map/README.md) | Turn a saved crop into a template and inspect its thresholded correlation map. |
| [AKAZE matches and a known homography](akaze_homography_check/README.md) | Run the two-neighbor Hamming ratio test and check reprojection against an independent warp. |
| [Chessboard perspective correction](chessboard_perspective_correction/README.md) | Pair 54 detected corners, fit a homography, and restore an oblique image to the reference grid. |
| [Round-trip a real lens calibration](calibration_storage_roundtrip/README.md) | Convert a fitted OpenCV YAML profile to XML and compare undistortion on a held-out photograph. |
| [BGR channel histograms](bgr_channel_histograms/README.md) | Inspect each color channel's 256 bins and summary statistics on a real PCB photograph. |
| [Semantic pixel evaluation](semantic_pixel_evaluation/README.md) | Compare two laminate thresholds against sparse labels on a real VisA PCB photograph. |
| [Compare FCN-ResNet50 segmentation across OpenCV engines](fcn_resnet50_engines/README.md) | Replay both label maps on a NASA photograph and optionally run the pinned ONNX model on New and Classic CPU engines. |
| [Hue histogram backprojection](hue_histogram_backprojection/README.md) | Map hue frequency back to the image and compare 25-bin and 90-bin projections. |
| [Compare joint hue–saturation histograms](joint_hs_histogram_comparison/README.md) | Compare four views of PCB colors with all six OpenCV histogram metrics. |
| [Masked hue–saturation backprojection](masked_hs_histogram_backprojection/README.md) | Train a joint color histogram on a flood-filled patch and backproject it onto the full photo. |
| [Signed contour distance and inscribed circle](contour_signed_distance/README.md) | Measure distance to a detected hexagon and mark its deepest sampled point. |
| [Bounding rectangles and circles](contour_bounding_shapes/README.md) | Simplify a contour tree and measure each outline's rectangle and enclosing circle. |
| [Hit-or-miss with a ternary kernel](hit_or_miss_kernel/README.md) | Match a four-neighbor cross around a dark center and enlarge the result for review. |
| [Extract horizontal and vertical lines](morphological_line_detection/README.md) | Separate rules on a shaded form and smooth selected vertical edges. |
| [Directional Sobel gradients](sobel_directional_gradient/README.md) | Inspect signed X/Y derivatives and reproduce the tutorial's blended byte preview. |
| [Compare Harris and Shi–Tomasi responses](harris_shi_tomasi_comparison/README.md) | Compare raw responses and change the quality cutoffs on a PCB photograph. |
| [Watershed from distance peaks](watershed_from_distance_peaks/README.md) | Split three touching shapes and inspect the distance map, seed markers, and final labels. |
| [Robust line fitting with outliers](robust_line_fit/README.md) | Compare all six native line fits on one fixed set of 100 observations. |
| [Part orientation with contour PCA](contour_pca_orientation/README.md) | Compare boundary-sample axes, withhold ambiguous orientation, and align a region to a stable pose. |
| [Panorama from calibrated rotation](calibrated_rotation_panorama/README.md) | Compose known camera rotations, solve the pixel homography, and stitch two views. |
| [Automatic panorama and scan stitching](automatic_panorama_and_scan/README.md) | Replay three rotating views or reassemble three planar PCB tiles with automatic registration. |
| [Background subtraction replay](background_subtraction_replay/README.md) | Compare MOG2 and KNN on a ticketed video as a part arrives, stops and leaves. |
| [Known-foreground background subtraction](known_foreground_background_subtraction/README.md) | Compare four independent MOG2 and KNN branches with and without a known-foreground mask. |
| [MeanShift and CamShift color tracking](mean_shift_and_cam_shift/README.md) | Follow a rotating target with two trackers and edit the CamShift teaching region. |
| [Optical-flow tutorials](optical_flow_tutorials/README.md) | Compare sparse tracks, dense motion fields, and coverage when warping a moving target. |
| [High dynamic range imaging](hdr_imaging/README.md) | Estimate a camera response, recover radiance, and compare Drago and Mertens display images. |
| [Correct chromatic aberration](chromatic_aberration_correction/README.md) | Use native OpenCV calibration to remove color fringes from BGR and raw Bayer images. |
| [Locate and read QR codes](qr_code_detection/README.md) | Compare both OpenCV backends and see why a detected QR symbol may be unreadable. |
| [Assemble and play animated WebP](animated_webp/README.md) | Encode ten numbered frames and replay WebP using its stored durations. |
| [Color chart and correction](color_chart_samples/README.md) | Detect a Macbeth chart, fit a correction, and reuse it on an independent image. |
| [Stereo matching and point cloud](stereo_matching_point_cloud/README.md) | Estimate disparity and recover the known depths of two textured surfaces. |
| [View an OBJ as points and triangles](point_cloud_and_mesh/README.md) | Compare colored point samples with a wireframe of the same mechanical part. |
| [Recover pose and sparse structure from two views](essential_matrix_reconstruction/README.md) | Match SIFT features, recover relative camera pose, and inspect a sparse cloud at unknown or known scale. |
| [Match an oblique PCB with affine-sampled SIFT](affine_invariant_matching/README.md) | Compare single-view and affine-sampled matches against a known warp and inspect RANSAC inliers. |
| [Fit and verify a pinhole camera calibration](pinhole_camera_calibration/README.md) | Fit checkerboard or ChArUco views, measure held-out errors, and undistort the holdout. |
| [View fitted camera and board poses](camera_calibration_extrinsics/README.md) | Orbit a calibration scene in board or camera coordinates and identify each view. |
| [Replay ChArUco board detection and pose](charuco_board_pose_replay/README.md) | Inspect marker and corner IDs, pose axes, and ticket results through board loss and recovery. |
| [Filter video with a Laplacian pyramid](laplacian_video_filtering/README.md) | Compare four detail and coarse gain settings on the same ticketed video frame. |
| [Track two planar targets in a video](planar_target_tracking/README.md) | Track two taught outlines through perspective change, occlusion, loss, and reacquisition. |
| [Compare two videos with PSNR and SSIM](paired_video_quality/README.md) | Pair recordings by frame index and measure SSIM by channel below 30 dB. |
| [Select texture by grain direction](directional_texture/README.md) | Segment one grain orientation and reject crosshatching and flat patches. |
| [Replay measured color and depth with Jet](obsensor_recorded_rgbd/README.md) | Compare automatic and fixed depth colors on two real T-LESS captures, with metric pixel readings and a filmstrip. |
| [Compare three RGB-D odometry modes](rgbd_odometry/README.md) | Recover a known camera move, then reproject the reference depth and inspect the colored point cloud. |
| [Outline stable intensity regions in a moving label](mser_video_replay/README.md) | Replay bright and dark markings and compare convex hulls with boxes. |
| [Compare seams and exposure in a PCB mosaic](detailed_scan_stitching/README.md) | Compare raw, graph-cut and multiband stitching across brightness changes and simulated glare. |
| [Compare K-means fits on five point clouds](kmeans_sample_clouds/README.md) | Fit three, five, and seven clusters to the same 440 samples and compare the plots. |
| [Compare smoothing before Laplacian on video](laplacian_video_edges/README.md) | Compare edge and scratch responses after median, Gaussian, and box smoothing. |
| [Find near-right-angle rectangles](rectangle_detection/README.md) | Sweep color channels and reject skewed shapes while retaining a low-luminance-contrast rectangle. |
| [Compare morphology kernel shapes](morphology_kernel_shapes/README.md) | See when rectangle, ellipse, cross, diamond and custom kernels join neighboring features. |
| [Rebuild a mask from its contour tree](contour_tree_depth/README.md) | See outer shapes, holes, and islands appear as the depth limit increases. |
| [Measure a broken grid with Hough lines](hough_broken_grid/README.md) | Compare polar peaks with finite segments across short and long gaps. |
| [Resolve closely spaced circle centers](hough_circle_spacing/README.md) | Compare 10- and 30-pixel spacing limits on the same circle pair. |
| [Visualize the direction of circular grooves](texture_flow_grooves/README.md) | Compare local tangents and normals around a grooved surface. |
| [Compare DIS spatial and temporal propagation](dis_propagation/README.md) | Review two moving lanes as one reverses, with both propagation modes and an unseeded baseline. |
| [Trace Lucas–Kanade points through an occlusion](lk_track_trails/README.md) | Compare fixed-interval and count-based corner replenishment, with short point trails. |
| [Review a saved OpenCV pinhole calibration](mono_calibration_file/README.md) | Load native calibration data and check three fitted poses in board and camera coordinates. |
| [Compare three OpenCV TSDF volumes](volume_reconstruction/README.md) | Fuse the same posed RGB-D batch with TSDF, HashTSDF and ColorTSDF, then inspect metric depth and paint. |
| [See dense flow across a shearing target](dense_flow_vectors/README.md) | Compare supported motion arrows, an HSV view, and the frame aligned to its predecessor. |
| [Locate a PCB panel with SIFT and FLANN](sift_planar_localization/README.md) | Four projects cover keypoints, brute-force matches, FLANN ratio filtering and homography localization. |
| [Track a rotating marker with Kalman prediction](kalman_rotary_tracking/README.md) | Smooth noisy angle measurements, cross 0°, and predict through hidden or rejected observations. |
| [Render and replay a moving planar target](procedural_planar_video/README.md) | Compare segmentation to pixel-exact masks and compare a recorded clip to the procedural source. |
| [Draw fixture geometry and crop-aware callouts](inspection_annotations/README.md) | Author and toggle overlays on a fixture image, then review the same geometry in a crop. |

The saved projects have been checked offline against direct OpenCV 5.0 operations.
