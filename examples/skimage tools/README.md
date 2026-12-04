# scikit-image tools

Install `.[skimage]` in the application environment, then open a project:

| Example | Demonstrates |
| --- | --- |
| [Region properties](skimage_region_properties/README.md) | Comprehensive shape, topology, moments and per-channel measurements; filter a ring and reconstruct its mask. |
| [Advanced thresholding](skimage_thresholding/README.md) | Multi-Otsu classes, global estimators and local thresholds in original 16-bit intensity units. |
| [Rolling-ball background subtraction](rolling_ball/README.md) | Estimate uneven 16-bit illumination and recover three bright defects with a fixed residual threshold. |
| [Total variation denoising](tv_denoising/README.md) | Compare Chambolle, Bregman, and OpenCV TV-L1 against a clean reference. |
| [Wavelet denoising and cycle spinning](wavelet_denoising/README.md) | Compare BayesShrink, VisuShrink, and spatially shifted averaging against a clean reference. |
| [Deconvolution](deconvolution/README.md) | Use one PSF to compare Richardson–Lucy, Wiener–Hunt, and unsupervised Wiener–Hunt. |
| [Biharmonic inpainting](biharmonic_inpainting/README.md) | Repair two disconnected gaps on a 16-bit surface and compare joint and split solves. |
| [Label cleanup](label_cleanup/README.md) | Compact sparse IDs, clear border components, and measure the retained regions. |
| [Label expansion and join](label_expansion_join/README.md) | Grow sparse seeds with unequal axis spacing and recover the source IDs for joined regions. |
| [Random walker segmentation](random_walker/README.md) | Edit marker points, segment a noisy target, and inspect its foreground probability. |
| [Active contours](active_contours/README.md) | Compare an edge-driven snake and Chan–Vese from the same editable outline. |
| [Morphological active contours](morphological_contours/README.md) | Grow an editable seed to a blurred target with intensity statistics or an edge indicator. |
| [SLIC superpixels](slic_superpixels/README.md) | Fit superpixels in an editable region on a 16-bit panel and measure their labels. |
| [Superpixel comparison](superpixel_comparison/README.md) | Compare SLICO, Felzenszwalb, and Quickshift on the same textured 16-bit panel. |
| [Morphological reconstruction](morphological_reconstruction/README.md) | Remove a bright speck and fill a dark pinhole while preserving the rest of a 16-bit plate. |
| [Small objects and holes](size_cleanup/README.md) | Compare 4- and 8-neighbor cleanup under the same inclusive four-pixel cutoff. |
| [Height-based extrema](height_extrema/README.md) | Keep bright peaks and dark basins at an inclusive cutoff and count their plateaus. |
| [Local maxima and minima](local_extrema/README.md) | Compare diagonal neighbors and border handling for bright and dark plateaus. |
| [Convex hull masks](convex_hull_masks/README.md) | Compare a global hull and a per-object union with an explicit overlap mask. |
| [Component tree and area opening](area_opening/README.md) | Reuse a single max-tree to remove small bright features at two area cutoffs. |
| [Area closing and diameter filters](component_attribute_filters/README.md) | Share a dark tree across closing filters and preserve thin streaks by their extent. |
| [Ridge filter comparison](ridge_comparison/README.md) | Compare three normalized ridge responses with Sato strength and winning scale. |
| [Farid edges and frequency filtering](edges_and_frequency/README.md) | Detect rotated edges, keep a middle spatial frequency, and taper a scan with a Hamming window. |
| [Co-occurrence by distance and angle](cooccurrence_angles/README.md) | Measure stripe contrast across directions and distances, with exact full-frame and region pair counts. |
| [Scale-space blob detection](scale_space_blobs/README.md) | Compare LoG, DoG, and DoH centers and radii on three reference disks. |
| [Scale-space volume blobs](volume_blobs/README.md) | Find a feature with LoG and DoG on a calibrated SimpleITK volume. |
| [Corner response and local peaks](corner_peaks/README.md) | Feed corner maps to peak selection and verify the centers on bright and dark rectangles. |
| [Hessian determinant](hessian_determinant/README.md) | Compare exact and box-filter determinant signs on a bowl and saddle. |
| [Haar-like descriptors](haar_like_descriptors/README.md) | Measure the same rectangle features on two patches of a 16-bit panel. |
| [Dense DAISY descriptor matching](dense_daisy/README.md) | Match and verify 63 dense texture descriptors across a known translation. |
| [Phase cross-correlation](phase_cross_correlation/README.md) | Verify the direction of subpixel and masked transforms by warping the moving image. |
| [Log-polar rotation and scale](logpolar_similarity/README.md) | Verify a scikit-image log-polar rotation and scale proposal on a known 16-bit fixture. |
| [Dense optical flow](dense_optical_flow/README.md) | Verify TV-L1 and iterative Lucas–Kanade flow on a subpixel translation. |
| [Masked phase unwrapping](phase_unwrap/README.md) | Recover a continuous phase ramp across several wraps with an editable circular shadow. |
| [Piecewise affine registration](piecewise_affine/README.md) | Correct a displaced landmark on a 16-bit panel and replay the fitted coordinates. |
| [Swirl and remap a selection](swirl_selection/README.md) | Follow a source inspection rectangle through a nonlinear warp on a 16-bit panel. |
| [Hough ellipse detection](hough_ellipse/README.md) | Find a rotated ellipse in a selected edge map and build a region from the strongest hypothesis. |
| [Hough line peaks](hough_line/README.md) | Inspect angle–distance votes, filter out a short span, and sort the remaining lines by position. |
| [Probabilistic Hough line segments](probabilistic_hough_line/README.md) | Compare gap limits on the same broken edge with a fixed random seed. |
| [Gaussian pyramid coordinates](gaussian_pyramid/README.md) | Find a centroid on a smaller level of an odd-sized image and map it back to source pixels. |
| [Laplacian scale-space bands](laplacian_scale_space/README.md) | Compare signed detail on two levels of a 16-bit panel and measure the retained values. |
| [Radon projection comparison](radon_projection/README.md) | Project a 16-bit phantom with both backends and inspect the angle and detector axes. |
| [Filtered back projection](filtered_back_projection/README.md) | Reconstruct a known phantom from its sinogram and measure pixel error on the recovered grid. |
| [SART reconstruction](sart_reconstruction/README.md) | Reconstruct a phantom from 30 views, inspect the forward-projection residual per pass and check the recovered image against the source. |
| [Histology stain separation](stain_separation/README.md) | Separate hematoxylin and DAB in a microscopy image, recombine the HDX planes and measure the RGB error. |
| [Lab color difference map](delta_e_inspection/README.md) | Compare aligned synthetic color swatches, view a Delta E heatmap and measure the area over tolerance. |
| [Label coloring](label_coloring/README.md) | Overlay three sparse segmentation labels, fill them with their mean intensities and pass the original IDs to measurements. |
| [Color histogram matching](histogram_matching/README.md) | Correct independent 16-bit channel drifts and verify the result against a known reference. |
| [Volume histogram matching](histogram_matching_volume/README.md) | Match synthetic signed voxel intensities to a reference volume with a different shape and review a source-grid slice. |
| [Intensity rescaling](intensity_rescaling/README.md) | Compare full-range and percentile scaling of a 16-bit ramp with hot and dark outliers. |
| [Calibrated volume Gaussian](calibrated_volume_gaussian/README.md) | Blur the same impulse in voxel units and physical units on a rotated anisotropic grid. |
| [Volume gradients](volume_gradients/README.md) | Measure signed physical slopes and 3D Sobel magnitude on a stepped ramp using Sobel, Scharr, and Prewitt. |
| [Roberts cross edges](roberts_edges/README.md) | Check 2D and XY-slice parity and inspect a signed diagonal on XZ volume slices. |
| [Volume Laplacian](volume_laplacian/README.md) | Measure the same signed quadratic field in voxel and physical units on an anisotropic grid. |
| [Volume rank filter](volume_rank_filter/README.md) | Remove isolated noise with a masked median and inspect how many voxels contributed to each result. |
| [Volume morphology](volume_morphology/README.md) | Shrink and grow a binary object, remove a bright speck, and fill an interior dark gap. |
| [Volume footprints](volume_footprints/README.md) | Compare two ball supports, an octahedron, and a cuboid on one voxel. |
| [Volume skeletonization](volume_skeletonization/README.md) | Thin a calibrated branched tube and compare matching slice previews. |
| [Volume connected components](volume_connected_components/README.md) | Compare face, edge, and corner connectivity on a calibrated volume. |
| [Volume region measurements](volume_region_measurements/README.md) | Measure calibrated cuboid volumes, physical centroids, and intensities from 3D labels. |
| [Mesh surface area](volume_mesh_surface_area/README.md) | Compare an interior label surface with padded and open versions of an edge label. |
| [TSDF mesh extraction](tsdf_mesh/README.md) | Recover a metric surface mesh from posed depth and preserve its missing-observation gap. |
| [Skeletonization and pruning](skeleton_pruning/README.md) | Thin a binary shape using scikit-image and inspect the branches removed by pruning. |

These examples are grouped by their primary library, including a short chain
that also uses OpenCV or collection blocks. Related block contracts are in
[scikit-image inspection tools](../../docs/scikit-image.md).

[All examples](../README.md)
