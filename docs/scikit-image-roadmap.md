# scikit-image roadmap

This track covers **101 requested tool and dimension contracts** for the optional
scikit-image 0.26 integration. The audit records **100 available** and
**1 to extend**. A tool used both on 2D images and on volumes can have a
separate entry for each contract. A related OpenCV or SimpleITK block provides a
starting point when applicable. scikit-image coverage is tracked independently
of the OpenCV checklist. [Current scikit-image tools](scikit-image.md)

| Status | Meaning |
| --- | --- |
| Available | A shipped block calls the requested scikit-image operation for the stated scope. |
| Extend | An existing block supplies part of the requested backend or dimensional contract. |
| Planned | Add the requested scikit-image operation or bounded workflow. |

Each milestone should provide a runnable example under
[`examples/skimage tools`](<../examples/skimage tools/README.md>) and a headless
check against the pinned native API or independent reference values. Prefer
independently generated ground truth or attributed, openly licensed data. Reuse
typed image, mask, label, region, feature, and payload contracts. Expose meaningful
native options with dropdowns for choices, explicit range/axis controls, and
work limits for iterative, sparse, or memory-intensive operations.

## 1. Restoration and thresholding

Rolling-ball subtraction covers grayscale and high-bit-depth inspection inputs
with a known uneven background fixture. The TV denoising example compares three
solvers on a reference image with seeded noise. A wavelet example compares
two shrinkage methods and cycle spinning. The deconvolution example compares
three solvers using the same point-spread function (PSF) and a clean reference.
The biharmonic example verifies a 16-bit repair with two disconnected gaps.
Continue with label utilities in milestone 2.
Record when an operation normalizes values, clips them, or produces signed output.
[Restoration API](https://scikit-image.org/docs/0.26.x/api/skimage.restoration.html)
· [Filters API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html)

| ID | Tool | Status | Work or existing coverage |
| --- | --- | --- | --- |
| SK-001 | `restoration.rolling_ball` | Available | `skimage.rolling_ball` emits the estimated 2D background, signed foreground residual and validity mask. Configure ball radius or ellipsoid dimensions and height, polarity, NaN policy, and worker limit. |
| SK-002 | `restoration.denoise_tv_chambolle` | Available | `skimage.denoise_tv_chambolle` exposes weight, tolerance, iterations, and channel axis for grayscale and color images. The example compares error and edge retention with TV-L1. |
| SK-003 | `restoration.denoise_tv_bregman` | Available | `skimage.denoise_tv_bregman` exposes weight, stopping tolerance, isotropic/anisotropic mode, iterations, and channel axis for grayscale and color images. |
| SK-004 | `restoration.denoise_wavelet` | Available | `skimage.denoise_wavelet` exposes BayesShrink and VisuShrink, orthogonal wavelets, levels, shrinkage mode, estimated or manual noise sigma, and channel-wise or YCbCr processing. PyWavelets was verified on Windows/Python 3.14. |
| SK-005 | `restoration.cycle_spin` | Available | `skimage.cycle_spin` averages circular spatial shifts with wavelet or TV Chambolle denoising. It exposes per-axis shifts and steps, with bounded serial or threaded execution and verified zero-shift parity. |
| SK-006 | `restoration.richardson_lucy` | Available | `skimage.richardson_lucy` accepts a normalized spatial PSF and exposes iterations, clipping, and filter epsilon. The example checks restoration and reprojection against known blur. |
| SK-007 | `restoration.wiener` | Available | `skimage.wiener` exposes Wiener–Hunt balance, clipping, and Laplacian, identity, or custom regularization. It shares PSF wiring with `cv.wiener_deblur`. |
| SK-008 | `restoration.unsupervised_wiener` | Available | `skimage.unsupervised_wiener` exposes the regularizer, sampler tolerance, iteration bounds, burn-in, and seed. It returns per-channel noise and prior precision chains. |
| SK-009 | `restoration.inpaint_biharmonic` | Available | `skimage.inpaint_biharmonic` accepts a mask or region of unknown pixels, exposes region splitting and channel axis, and preserves known samples and alpha. The 16-bit example compares joint and split solves. |
| SK-010 | `filters.threshold_multiotsu` | Available | `skimage.multi_otsu` emits class labels, cutoffs, counts, a histogram, and a selectable binary mask. |
| SK-011 | `filters.threshold_li` | Available | Li mode in `skimage.global_threshold`, with initial estimate, tolerance, and iteration controls. |
| SK-012 | `filters.threshold_yen` | Available | Yen mode in `skimage.global_threshold`. |
| SK-013 | `filters.threshold_isodata` | Available | Isodata mode in `skimage.global_threshold`, with cutoff selection and all candidates in statistics. |
| SK-014 | `filters.threshold_niblack` | Available | Niblack mode in `skimage.local_threshold`. |
| SK-015 | `filters.threshold_sauvola` | Available | Sauvola mode in `skimage.local_threshold`, with an intensity-unit-aware reference range. |

## 2. Segmentation and label handling

Sequential relabeling, border clearing, expansion, and join feed existing
region measurements. Random walker covers seeded 2D images and scalar
calibrated volumes. Active contour and Chan–Vese compare edge-driven and
region-driven refinement on the same 16-bit target. The morphological tools
provide region-driven and geodesic comparisons on 2D and calibrated 3D grids.
SLIC applies selection during fitting and uses the stored spacing for
supervoxels. The shared comparison adds Felzenszwalb and Quickshift, including
Quickshift's optional hierarchy.
Preserve label IDs or publish a mapping when labels change, with explicit
treatment of background, inactive seeds, and valid class zero.
[Segmentation API](https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html)

| ID | Tool | Status | Work or existing coverage |
| --- | --- | --- | --- |
| SK-016 | `segmentation.relabel_sequential` | Available | `skimage.relabel_sequential` emits compact int32 labels and sparse forward and inverse maps with an adjustable starting ID and input background. |
| SK-017 | `segmentation.clear_border` | Available | `skimage.clear_border` exposes border width, fill value, and a validity mask or region. It reports cleared pixels and remaining area per original ID. |
| SK-018 | `segmentation.expand_labels` | Available | `skimage.expand_labels` grows labels into selected background with a distance and per-axis spacing. The example and native checks exercise an exact tie. |
| SK-019 | `segmentation.join_segmentations` | Available | `skimage.join_segmentations` emits the common refinement and optional mappings to both original label sets. Grid and ticket checks guard default alignment. |
| SK-020 | `segmentation.random_walker` | Available | `skimage.random_walker` consumes editable 2D markers, while `skimage.random_walker_volume` uses matched scalar SimpleITK volumes and physical spacing. Both expose solver and convergence controls, preserve class IDs and inactive regions, and can emit per-class probabilities. |
| SK-021 | `segmentation.active_contour` | Available | `skimage.active_contour` refines ordered points or an editable circle, rectangle, or polygon, emits subpixel points and a closed-curve mask, and exposes force, endpoint, sampling, and stopping controls. |
| SK-022 | `segmentation.chan_vese` | Available | `skimage.chan_vese` initializes from a signed field, an editable region or mask, or a native preset. It exposes region weights, contour penalty, and stopping controls, and can emit the final level set and energy trace. |
| SK-023 | `segmentation.morphological_chan_vese` | Available | The 2D and scalar SimpleITK volume blocks accept initial masks, expose smoothing, region weights, and iteration count, and return binary masks on the source grid. |
| SK-024 | `segmentation.morphological_geodesic_active_contour` | Available | The 2D and volume blocks accept an edge indicator or generate one with inverse Gaussian gradient. Both expose balloon force and automatic or manual thresholds. |
| SK-025 | `segmentation.slic` | Available | `skimage.slic` fits SLIC or SLICO inside an optional 2D mask or editable region. `skimage.slic_volume` produces supervoxels on the scalar SimpleITK grid using stored spacing. Both emit signed labels, a boundary map, and the actual segment count. |
| SK-026 | `segmentation.felzenszwalb` | Available | `skimage.felzenszwalb` exposes graph scale, Gaussian sigma, minimum component size, and RGB or luminance processing. It emits measurable label maps and boundaries. |
| SK-027 | `segmentation.quickshift` | Available | `skimage.quickshift` exposes color weighting, kernel size, cut distance, Gaussian sigma, color space, and seed. Its optional, bounded hierarchy emits parent indices and pre-cut link distances. |

## 3. Morphology and region measurements

Reconstruction preserves the boundaries of seeded structures in images and
calibrated volumes. The size cleanup example compares inclusive cutoffs and
connectivity for objects and holes. The extrema examples measure bright and
dark plateaus by intensity difference or local topology. Convex hulls cover
global and per-object image masks and calibrated volume masks. Area and diameter
filters can share a component tree by polarity. The attribute-filter example
shows how a diameter cutoff preserves thin streaks that an area cutoff removes.
Use fixtures with known holes, edge-touching objects, intensity extrema, and
touching or disconnected labels. Record connectivity and whether a size limit
includes components equal to the cutoff. For a reusable max-tree, bind any cached
parent/traversal arrays to the input image, connectivity, and inversion policy.
[Morphology API](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html)
· [Measurement API](https://scikit-image.org/docs/0.26.x/api/skimage.measure.html)

| ID | Tool | Status | Work or existing coverage |
| --- | --- | --- | --- |
| SK-028 | `measure.regionprops` on 2D labels | Available | `skimage.region_properties` exposes the standard 44-property 2D catalog and per-channel intensities. |
| SK-029 | `morphology.reconstruction` | Available | `skimage.reconstruction` and `skimage.reconstruction_volume` validate seed/mask ordering, reconstruct by dilation or erosion with configurable footprints, and emit an image and a changed-sample mask on the source grid. |
| SK-030 | `morphology.remove_small_objects` | Available | `skimage.remove_small_objects` removes 2D objects up to and including the size limit. Binary mode uses 4 or 8 neighbors. Label mode preserves original IDs, including sparse IDs. |
| SK-031 | `morphology.remove_small_holes` | Available | `skimage.remove_small_holes` fills background components up to and including the size limit with selectable connectivity and border handling. Label inputs are explicitly converted to binary. |
| SK-032 | `morphology.h_maxima` | Available | `skimage.h_maxima` emits a 2D peak-plateau mask and pixel count at an inclusive height in source units. Supports editable footprints and output selection. |
| SK-033 | `morphology.h_minima` | Available | `skimage.h_minima` emits a 2D basin-plateau mask and pixel count at an inclusive depth for seed preparation. |
| SK-034 | `morphology.local_maxima` | Available | `skimage.local_maxima` emits bright 2D plateau masks and optional coordinates with 4/8 connectivity or an editable symmetric footprint and a border toggle. |
| SK-035 | `morphology.local_minima` | Available | `skimage.local_minima` provides the same controls for dark plateaus and preserves the source image grid. |
| SK-036 | `morphology.convex_hull_image` | Available | `skimage.convex_hull_image` rasterizes a 2D global hull with pixel extent and border controls. `skimage.convex_hull_volume` rasterizes a scalar 3D hull and preserves the SimpleITK grid. |
| SK-037 | `morphology.convex_hull_object` | Available | `skimage.convex_hull_object` uses 4- or 8-neighbor input labeling and unions per-object 2D hulls. It exposes the overlap mask and overlap pixel count. |
| SK-038 | `morphology.medial_axis` | Available | `inspect.skeletonize` has a 2D Medial axis mode with seeded tie-breaking and a distance output. |
| SK-039 | `morphology.max_tree` | Available | `skimage.max_tree` builds a bounded 2D parent map and traversal with source digest, connectivity, and bright or dark polarity. |
| SK-040 | `morphology.area_opening` | Available | `skimage.area_opening` lowers bright structures below the area cutoff, retains source units and depth, and accepts a compatible bright max-tree. |
| SK-041 | `morphology.area_closing` | Available | `skimage.area_closing` raises dark components below an area cutoff and accepts a compatible inverted tree. |
| SK-042 | `morphology.diameter_opening` | Available | `skimage.diameter_opening` lowers bright components whose longest bounding-box side is below the cutoff and accepts a bright tree. |
| SK-043 | `morphology.diameter_closing` | Available | `skimage.diameter_closing` raises dark components whose longest bounding-box side is below the cutoff and accepts an inverted tree. |

## 4. Feature maps and descriptors

Reuse feature collection geometry and mask-aware measurement where applicable.
Qualify scale and location units, polarity, sampling support, and stable ordering.
The 2D ridge comparison verifies native responses and the strongest Sato scale
on a panel with narrow, broad, and curved ridges. The frequency example covers
rotated edges, band selection, and tapering. Co-occurrence supports
distance/angle sweeps and verifies pair counts on a stripe target. LoG, DoG
and DoH report native grid centers and scale-derived radii. The separate
volume example verifies a physical center on a rotated, anisotropic grid.
The corner comparison connects Förstner and Kitchen–Rosenfeld responses to
local peak selection. The Hessian determinant example compares the curvature
sign of a bowl and a saddle. Haar-like feature layouts can be reused on
equally sized patches. Dense DAISY includes a known-displacement matching
comparison on a 16-bit texture. Qualify
subpixel refinement with its own accuracy test. [Feature API](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html)
· [Filters API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html)

| ID | Tool | Status | Work or existing coverage |
| --- | --- | --- | --- |
| SK-044 | `filters.frangi` on 2D images | Available | `skimage.frangi` exposes Gaussian scales, polarity, beta, automatic or fixed gamma, and border controls. |
| SK-045 | `filters.meijering` on 2D images | Available | `skimage.meijering` exposes scales, polarity, automatic or fixed eigenvalue weighting, and border controls. |
| SK-046 | `filters.sato` on 2D images | Available | `inspect.multiscale_ridges` calls Sato and emits the strongest response and its scale. |
| SK-047 | `filters.hessian` on 2D images | Available | `skimage.hessian` exposes scales, polarity, beta and gamma, and preserves native zero-to-one response mapping. |
| SK-048 | `filters.farid` on 2D images | Available | `skimage.farid` emits signed X/Y derivatives or native RMS magnitude. It exposes border controls and native mask support. |
| SK-049 | `filters.butterworth` on 2D images | Available | `skimage.butterworth` exposes low, high and two-cutoff band-pass modes with order, padding, and squared or traditional gain. |
| SK-050 | `filters.window` on 2D images | Available | `skimage.window` emits native radial or axis-aligned coefficients, coherent gain, and the windowed image when wired. |
| SK-051 | `feature.graycomatrix` | Available | `inspect.gray_level_cooccurrence` uses the native distance/angle grid for full-frame counting and matching raster offsets for masked pairs. It emits probabilities or raw counts for the selected row. |
| SK-052 | `feature.graycoprops` | Available | The block calls native `graycoprops` for contrast, dissimilarity, homogeneity, energy, correlation, ASM, mean, variance, standard deviation, and entropy. |
| SK-053 | `feature.blob_log` | Available | `skimage.blob_log` returns circles or ellipses with native centers and sigma. `skimage.volume_blobs` also reports physical centers and per-axis radius estimates on a SimpleITK grid. |
| SK-054 | `feature.blob_dog` | Available | `skimage.blob_dog` exposes scale ratio, threshold, polarity, and overlap suppression. Volume mode verifies native centers on a calibrated grid. |
| SK-055 | `feature.blob_doh` | Available | `skimage.blob_doh` runs 2D determinant-of-Hessian detection at scales of 3 pixels and above. The example measures center offset and radius on known disks. |
| SK-056 | `feature.peak_local_max` on 2D images | Available | `skimage.peak_local_max` exposes footprint, spacing norm, thresholds, border policy, labels, and peak limits. It emits scored points and a binary mask. |
| SK-057 | `feature.corner_foerstner` | Available | `skimage.corner_foerstner` exposes Gaussian sigma and emits weight, roundness, and a configurable candidate mask for peak selection. |
| SK-058 | `feature.corner_kitchen_rosenfeld` | Available | `skimage.corner_kitchen_rosenfeld` emits a signed response map with native border controls and composes with the local peak block. |
| SK-059 | `feature.hessian_matrix_det` | Available | `skimage.hessian_matrix_det` emits signed maps in exact or 2D box-filter mode. `skimage.hessian_matrix_det_volume` computes exact maps with voxel or physical curvature units. |
| SK-060 | `feature.haar_like_feature` | Available | `skimage.haar_like_feature` measures the five native families in a rectangular ROI, samples large banks in native order, and emits a descriptor plus a reusable ROI-relative layout. |
| SK-061 | `feature.daisy` | Available | `skimage.daisy` emits bounded dense descriptors with grid indices, masks and optional histogram drawings. The radius matcher checks backend and descriptor settings. |

## 5. Geometry, registration, and tomography

Phase cross-correlation verifies subpixel translation and masked registration,
and the log-polar workflow checks rotation and scale with spatial verification.
TV-L1 and iterative Lucas–Kanade publish displacement on image and calibrated
volume grids. Phase unwrapping covers masked image and volume grids. Piecewise
affine registration fits and replays a triangulated control-point warp.
Swirl publishes donor coordinates for carrying inspection selections.
Hough ellipse detection ranks hypotheses from a sparse edge map and feeds
their geometry into inspection regions. Hough line peaks emit an accumulator
and finite support spans. Probabilistic Hough tracing resolves broken segments
with a configurable gap and seed. Gaussian pyramids and Laplacian detail
bands preserve pixel-center transforms at fractional scales. Radon projections
publish sampled angles and detector coordinates. Filtered back projection
reconstructs on the source coordinate frame and verifies against a known
phantom. SART adds iterative refinement with optional detector shifts and
forward-projection residuals.
Validate synthetic translations, control-point warps, displacement fields, and
analytic or labeled reconstruction phantoms. Preserve transform direction, flow
component order, pixel-center convention, and validity masks through downstream
warps and measurements. Keep sinogram detector and angle axes explicit.
[Registration API](https://scikit-image.org/docs/0.26.x/api/skimage.registration.html)
· [Transform API](https://scikit-image.org/docs/0.26.x/api/skimage.transform.html)
· [Restoration API](https://scikit-image.org/docs/0.26.x/api/skimage.restoration.html)

| ID | Tool | Status | Work or existing coverage |
| --- | --- | --- | --- |
| SK-062 | `registration.phase_cross_correlation` | Available | `skimage.phase_cross_correlation` returns a moving-to-reference affine transform and native diagnostics when unmasked. Masks expose native overlap control. A separate similarity example uses scikit-image `warp_polar` in the existing verified rotation/scale workflow. |
| SK-063 | `registration.optical_flow_tvl1` | Available | `skimage.optical_flow_tvl1` exposes native solver controls and emits paired-grid flow and warp support. `skimage.optical_flow_volume` emits calibrated 3D vectors. |
| SK-064 | `registration.optical_flow_ilk` | Available | `skimage.optical_flow_ilk` exposes radius, warp count, Gaussian weighting and median prefiltering. The image example verifies endpoint error and the volume tests verify physical components. |
| SK-065 | `restoration.unwrap_phase` | Extend | Image and volume blocks ship with the repeatable `rng=None` path on 0.26.0. Repeated calls with the same explicit integer seed produced differing 2D and 3D results. Qualify configurable seeds on a released backend with the updated RNG handling. |
| SK-066 | `transform.PiecewiseAffineTransform` | Available | `skimage.piecewise_affine` fits paired landmarks on the target grid and emits framed pull maps, the warped image, validity, and fit and coverage diagnostics. The example replays the maps through OpenCV Remap. |
| SK-067 | `transform.swirl` | Available | `skimage.swirl` exposes center, radius, strength, rotation, output size, spline order, padding, and clipping. It emits framed donor coordinates and a validity mask for remapping inspection selections. |
| SK-068 | `transform.hough_ellipse` | Available | `skimage.hough_ellipse` uses masked or regional edge votes, bounds the native search, and emits ranked ellipse geometry, a sortable collection and a best fit for downstream regions. |
| SK-069 | `transform.hough_line`, `hough_line_peaks` | Available | `skimage.hough_line` emits exact angle–distance votes, framed axes, ranked peaks, and finite support spans that can be sorted and filtered as a line collection. |
| SK-070 | `transform.probabilistic_hough_line` | Available | `skimage.probabilistic_hough_line` exposes threshold, projected length, gap, angle sweep, and seed. It emits source-grid endpoints and a line collection, with bounded voting and tracing. |
| SK-071 | `transform.pyramid_gaussian` | Available | `skimage.pyramid_gaussian` exposes scale, Gaussian sigma, spline order, padding and sample units. Typed levels carry pixel-center transforms based on their actual sizes. |
| SK-072 | `transform.pyramid_laplacian` | Available | `skimage.pyramid_laplacian` emits signed detail at each scale, with padding and sample-unit controls, per-level geometry, and a zero-centered preview. |
| SK-073 | `transform.radon` | Available | `skimage.radon` emits a framed sinogram, sampled angles, detector coordinates and source-grid peak lines. The shared phantom validates both scikit-image and OpenCV at cardinal angles. |
| SK-074 | `transform.iradon` | Available | `skimage.iradon` reconstructs raw sinograms with configurable filters, interpolation, support and size. It reads attached angles, places the reconstruction on the source frame, and emits a geometric support mask. |
| SK-075 | `transform.iradon_sart` | Available | `skimage.iradon_sart` runs bounded SART passes with relaxation, clipping, an optional initial image and detector shifts. It emits an iteration history and optional forward projection and residual. |

## 6. Color and intensity

Use known Lab and stain references with explicit color order and sample units.
Qualify reversible or deliberately clipped conversions and paired image/grid
requirements. [Color API](https://scikit-image.org/docs/0.26.x/api/skimage.color.html)
· [Exposure API](https://scikit-image.org/docs/0.26.x/api/skimage.exposure.html)

| ID | Tool | Status | Work or existing coverage |
| --- | --- | --- | --- |
| SK-076 | `color.separate_stains` | Available | `skimage.separate_stains` emits three unscaled float64 concentration planes with named bases, optional region/mask selection, and explicit RGB intensity and stain metadata. |
| SK-077 | `color.combine_stains` | Available | `skimage.combine_stains` checks channel order, basis, frame and ticket. The saved HDX workflow measures the round-trip error with Compare image quality. |
| SK-078 | `color.deltaE_cie76` | Available | `skimage.delta_e` computes Lab Euclidean distance against an aligned reference image or swatch, with selection and raw map outputs. |
| SK-079 | `color.deltaE_ciede94` | Available | The same block uses reference-first CIE94 with Graphic Arts, Textiles and custom kL/kC/kH/k1/k2 factors. |
| SK-080 | `color.deltaE_ciede2000` | Available | The same block computes weighted CIEDE2000 maps and reports the fraction of selected pixels over the tolerance. The saved swatch example checks the affected area. |
| SK-081 | `color.label2rgb` | Available | `skimage.label2rgb` renders palette overlays or per-label mean colors. It exposes opacity, saturation, background and output encoding controls and passes the original label plane through. |
| SK-082 | `exposure.match_histograms` | Available | `skimage.match_histograms` and `skimage.match_histograms_volume` transfer cumulative distributions with optional independent masks. Image matching supports per-channel or luminance adjustment. The blocks expose intensity units, output depth and clipping counts. |
| SK-083 | `exposure.rescale_intensity` | Available | Image and scalar volume rescaling expose explicit, data-type, extrema and percentile input ranges, configurable output ranges and flat-range behavior. The Info output records each applied map. |

## 7. Native volumes and n-dimensional processing

Reuse [the medical volume contract](simpleitk.md) for physical grids where it
fits. Validate the axis order, channel interpretation, voxel spacing, origin,
direction, and label connectivity on anisotropic fixtures. Volume buffers,
footprints and meshes need explicit memory limits. Publish voxel-space indices
and physical measurements with their corresponding units. Surface area uses
`marching_cubes` followed by `mesh_surface_area` on physical vertices. Volume,
bounding boxes, and inertia tensors use the label measurements for the
appropriate spacing and frame. [Measurement API](https://scikit-image.org/docs/0.26.x/api/skimage.measure.html)

Roberts accepts 2D inputs in 0.26. Provide a labeled slice-wise mode for volumes.
Rank filtering supports 3D operation by operation. The installed 0.26.0 probe
accepted 3D mean, median, minimum, maximum, entropy and gradient, and rejected
3D bilateral mean. Qualify the supported operations independently. Lee thinning
provides a 3D skeleton. The 2D medial-axis distance output has its own contract.
For volumetric ridge filtering, qualify Gaussian scale on anisotropic grids and
the Frangi and Hessian alpha parameter using both tubes and sheet-like structures.
[Filters API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html)
· [Rank API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.rank.html)
· [Morphology API](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html)

| ID | Tool | Status | Work or existing coverage |
| --- | --- | --- | --- |
| SK-084 | `filters.gaussian` | Available | `skimage.gaussian_volume` filters calibrated scalar volumes with XYZ voxel or physical sigma, native border/truncation controls and optional masked output. It reports the effective sigma and kernel radius on each axis. |
| SK-085 | `filters.sobel` | Available | `skimage.gradient_volume` emits Sobel magnitude or a signed source-axis derivative, with optional XYZ connectors and physical spacing correction. |
| SK-086 | `filters.scharr` | Available | The same block offers 3D Scharr with native boundary controls and native or physical responses. Signed gradients are verified on a calibrated synthetic ramp. |
| SK-087 | `filters.prewitt` | Available | The same block offers 3D Prewitt with RMS or Euclidean magnitude and a mask policy for the full filter footprint. |
| SK-088 | `filters.roberts` | Available | `skimage.roberts` and `skimage.roberts_volume` expose native magnitude and signed diagonals on images and independent XY, XZ or YZ volume planes. |
| SK-089 | `filters.laplace` | Available | `skimage.laplace` and `skimage.laplace_volume` use the native center-and-axis-neighbor stencil with explicit border and sign controls. Volume mode supports inverse-square spacing weights, verified against signed quadratic fields. |
| SK-090 | `filters.rank` | Available | `skimage.rank_volume` wraps 18 native scalar 3D operations for uint8/uint16 volumes, with preset and custom footprints, XYZ anchors, and separate neighborhood and output masks. |
| SK-091 | `morphology.erosion` | Available | `skimage.morphology_volume` applies erosion in grayscale or binary mode with explicit boundary handling and calibrated output masks. |
| SK-092 | `morphology.dilation` | Available | The same block applies dilation using the shared volume footprint and XYZ anchor contract. |
| SK-093 | `morphology.opening` | Available | The native opening removes an isolated bright voxel in the saved 3D example. |
| SK-094 | `morphology.closing` | Available | The native closing fills a dark voxel gap in the saved 3D example. |
| SK-095 | `morphology.skeletonize` on volumes | Available | `skimage.skeletonize_volume` thins scalar volumes using Lee with optional same-grid input selection. It emits a calibrated binary volume and voxel counts. The saved example checks a branch spanning multiple slices. |
| SK-096 | `morphology.ball` | Available | Volume rank and morphology share native strict and relaxed ball footprints. Morphology also exposes the approximate native sequence. |
| SK-097 | `morphology.octahedron` | Available | Both volume blocks support a native equal-radius octahedron and retain anisotropic radii. Morphology supports the native equal-radius sequence. |
| SK-098 | Cube footprint | Available | Both blocks use `morphology.footprint_rectangle` for boxes and explicit XYZ cuboids, including even edge lengths. Morphology supports native rectangle decompositions. |
| SK-099 | `measure.label` on volumes | Available | `skimage.label_volume` labels binary foreground or connected equal-value integer classes with 6, 18, or 26 neighbors. It emits calibrated int32 labels and a component count. |
| SK-100 | `measure.regionprops` on volumes | Available | `skimage.region_properties_volume` reports voxel counts, physical volumes, grid-axis boxes, index and physical centroids, and physical XYZ inertia tensors. Optional same-grid inputs provide a selection and intensity statistics. |
| SK-101 | `measure.mesh_surface_area` | Available | `skimage.mesh_from_volume_label` emits calibrated meshes with explicit border handling. `skimage.mesh_surface_area` measures the resulting mesh or another compatible triangle mesh in squared mesh units. |
