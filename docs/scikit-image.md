# scikit-image inspection tools

Install the optional tools with the application's Python environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[skimage]"
```

These blocks use scikit-image **0.26.x**, alongside OpenCV 5. They are under
**scikit-image → Measurements**, **Thresholding**, **Segmentation**, **Morphology**,
**Filtering**, **Edges**, **Spectral**, **Texture**, **Features**, **Registration**,
and **Restoration** in the toolbox. Dependencies load when a block runs. A
missing package produces a contained block error.

See the [scikit-image roadmap](scikit-image-roadmap.md) for requested additions,
existing overlap, priorities, and the separate volume processing milestone.

## Rolling-ball background subtraction

**Rolling-ball background subtraction** (`skimage.rolling_ball`) estimates
uneven 2D illumination with a ball or ellipsoid kernel. The ball uses a single
radius. The ellipsoid lets you choose odd spatial dimensions and a separate
height in intensity units, useful with normalized floats or high-bit-depth
images. Set spatial dimensions larger than the foreground features of interest.
Use **bright** for light features on a darker background and **dark** for the
reverse.

Grayscale input stays in source intensity units. RGB/BGR(A) is converted to
weighted luminance, excluding alpha. The `image` output is source luminance
minus the estimated `background`. Both are float64, so dark features retain
negative residuals. The separate `preview` scales residual magnitude to 8-bit
for that frame. Use `image` for thresholds that must be comparable across frames.

Mask and region inputs intersect to scope the outputs. The estimate still uses
full source neighborhoods. The default rejects NaNs. **Propagate NaN** uses the
native NaN-aware estimate and reflects nonfinite samples and affected estimates
in `valid_mask`. Infinite source intensities are invalid in either mode.
The mask is 255 for valid selected pixels. The residual and background are zero
elsewhere. An empty selection or one without a valid estimate fails the block.

The block supports up to 2.1 million pixels and 16,384 pixels per axis. Image
pixels multiplied by kernel sites must fit within 400 million. Choose 1–8 native
workers. `statistics` reports kernel dimensions, selection and validity counts,
and the signed residual range.

[Native rolling-ball API](https://scikit-image.org/docs/0.26.x/api/skimage.restoration.html#skimage.restoration.rolling_ball)
· [Runnable 16-bit fixture](<../examples/skimage tools/rolling_ball/README.md>)

## Total variation denoising

**TV denoise (Chambolle)** and **TV denoise (Bregman)** preserve the image grid
and channel order. Choose a weight, stopping tolerance, iteration limit, and
channel-axis mode. With **Auto**, the solver treats 2D inputs as grayscale and
denoises the final RGB or BGR channels independently on color input. Alpha
passes through. Bregman adds a choice of isotropic or anisotropic variation
and runs a fresh solve per color plane to avoid channel-order dependence.
Larger Chambolle weights and smaller Bregman weights increase smoothing.

Both blocks accept finite uint8, uint16, int16, float32, or float64 images.
The solver divides integers by their dtype maximum and works directly in
original float intensity units. Both emit the source dtype by default.
Integer outputs are scaled back, rounded, and clipped to their dtype range.
Choose **float64** to retain fractional results in original source units.
Mask and region select which pixels to replace using the full-frame solution.

Both image axes must be at least two pixels. The limits are 2.1 million pixels,
16,384 pixels per axis, and 400 million input intensity samples multiplied by
maximum iterations. Float samples must be within ±1e6.

[Chambolle API](https://scikit-image.org/docs/0.26.x/api/skimage.restoration.html#skimage.restoration.denoise_tv_chambolle)
· [Bregman API](https://scikit-image.org/docs/0.26.x/api/skimage.restoration.html#skimage.restoration.denoise_tv_bregman)
· [Runnable comparison with OpenCV TV-L1](<../examples/skimage tools/tv_denoising/README.md>)

## Wavelet denoising and cycle spinning

**Wavelet denoise** applies BayesShrink or VisuShrink with soft or hard
coefficient thresholding. Choose an orthogonal wavelet in the dropdown.
Use zero levels for the backend's automatic selection or choose an explicit
level that fits both image axes. Estimate noise from the finest diagonal
detail or enter a manual sigma in the original intensity units. If grayscale
estimation has no nonzero diagonal detail, it preserves the image.

As with TV denoising, the blocks preserve the image grid, channel order and
alpha, with a choice of source dtype or float64 in source units. For RGB/BGR(A),
use independent color channels or convert to YCbCr for denoising. Mask and
region scope pixel replacement after the full-image solution. Wavelet mode
uses PyWavelets, included in `.[skimage]`.

**Cycle-spin denoise** applies wavelet or TV Chambolle to circular row and
column shifts, reverses each shift, and averages in float64 before converting
to the output dtype. Configure maximum shifts and pixel steps independently
on the two axes. Set both shifts to zero for a single solve. One worker uses
scikit-image's serial implementation. Multiple workers use a bounded thread
pool and the same shift order. The operation accepts up to 25 shift
combinations, 25 million samples across all combinations, and 8 million
samples across simultaneous shifts. TV mode also limits the total to 400
million sample-iterations.

[Wavelet denoising API](https://scikit-image.org/docs/0.26.x/api/skimage.restoration.html#skimage.restoration.denoise_wavelet)
· [Cycle spinning API](https://scikit-image.org/docs/0.26.x/api/skimage.restoration.html#skimage.restoration.cycle_spin)
· [Runnable wavelet comparison](<../examples/skimage tools/wavelet_denoising/README.md>)

## Deconvolution

**Richardson–Lucy deconvolution**, **Wiener–Hunt deconvolution**, and
**Unsupervised Wiener–Hunt** accept a centered spatial PSF. Configure a
Gaussian, motion, defocus, or custom kernel in the block, or wire in a matrix
from **Point-spread function**, **Wiener deblur**, or **Estimate linear motion
blur**. The kernel must be odd-sized, nonnegative, and fit the image. The
blocks normalize it to unit sum.

- **Richardson–Lucy** accepts nonnegative samples and uses zero-extended
  convolution. Choose the iteration limit and optional filter epsilon in
  original intensity units.
- **Wiener–Hunt** models circular convolution. Set the balance between
  restoration and regularization and choose a Laplacian, identity, or centered
  signed regularizer. A wired regularizer overrides the selected mode.
- **Unsupervised Wiener–Hunt** uses the same regularizers, with Gibbs sampling
  controlled by the seed, burn-in, tolerance and iteration bounds. The
  `chains` output reports noise and prior precision samples, the seed, and
  the iteration count for each processed channel. It includes the initial
  precision values and reports precisions in solver units.

All three keep the input grid, channel order, and alpha. They process grayscale
or color planes independently. Output is in original intensity units and
preserves the input dtype by default. Choose **float64** for signed or
fractional estimates from integer inputs. Optional **Clip** limits the
internal output to [-1, 1]. Integers use their dtype maximum as the scale,
and floats use their original scale. Mask and region restrict pixel
replacement after full-image restoration.

Both image axes must be at least three pixels and at most 16,384. The overall
input limit is 2.1 million pixels. Richardson–Lucy limits padded
sample-iterations to 120 million. Unsupervised Wiener limits sample-iterations
to 80 million.

[Richardson–Lucy API](https://scikit-image.org/docs/0.26.x/api/skimage.restoration.html#skimage.restoration.richardson_lucy)
· [Wiener–Hunt API](https://scikit-image.org/docs/0.26.x/api/skimage.restoration.html#skimage.restoration.wiener)
· [Unsupervised Wiener API](https://scikit-image.org/docs/0.26.x/api/skimage.restoration.html#skimage.restoration.unsupervised_wiener)
· [Runnable deconvolution comparison](<../examples/skimage tools/deconvolution/README.md>)

## Biharmonic inpainting

**Biharmonic inpaint** (`skimage.inpaint_biharmonic`) fills unknown intensity
samples from the surrounding known values. Connect an 8-bit monochrome mask
with nonzero pixels marking unknowns, or supply a region. The tool intersects
them when both are connected. The default checks known spatial provenance.
Use **Pixel grid** when a separately loaded mask is aligned by pixel index.
The `filled_mask` output records the actual filled pixels on the source grid.

Choose one combined sparse solve or **Split into regions**. The latter groups
holes whose stencil neighborhoods meet, and solves independent groups
separately. The block accepts grayscale or RGB/BGR(A) in uint8, uint16,
int16, float32, or float64. Known samples and alpha are preserved.
Masked intensity samples may contain NaN or infinity. Known intensity
samples must be finite and within ±1e12, and alpha must be finite.
Choose **float64** to retain fractional fill values in source units.

An empty mask passes the source through. An all-unknown mask fails because
the solve needs known samples. The block supports up to 2.1 million pixels and
25,000 unknowns. Split mode also limits the solve to 512 groups and 8.4 million
pixels across their padded bounding boxes.

[Biharmonic inpainting API](https://scikit-image.org/docs/0.26.x/api/skimage.restoration.html#skimage.restoration.inpaint_biharmonic)
· [Runnable 16-bit example](<../examples/skimage tools/biharmonic_inpainting/README.md>)

## Sequential relabeling and border clearing

**Relabel sequential** (`skimage.relabel_sequential`) assigns consecutive
positive IDs in ascending input-label order, starting at **Offset**. Input
background maps to zero. Both **Forward map** and **Inverse map** emit
`[source, destination]` pairs for observed IDs. The arrays stay proportional
to the number of IDs, including when the input has large gaps between IDs.

**Clear border labels** (`skimage.clear_border`) writes **Fill value** over
foreground components that touch the border band. A buffer size of zero
checks the outermost pixels. A wired mask or region defines the permitted area
instead. A component touching any invalid pixel is cleared in full.
The solver uses 8-connected components within each ID, so disconnected
components that share one ID are evaluated separately.
**Removed labels** reports the original ID and its removed and remaining
pixel counts. **Removed mask** marks the cleared pixels.

Both blocks accept uint8, uint16, int16, and int32 label planes and emit int32
labels on the source grid. Use **Background label = -1** when class zero is
foreground. Otherwise -1 is preserved as an excluded region. Border clearing
preserves the original background and writes the fill value only on cleared
foreground pixels. Both blocks support up to 10,000 foreground IDs and
2.1 million pixels.

[Relabel sequential API](https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html#skimage.segmentation.relabel_sequential)
· [Clear border API](https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html#skimage.segmentation.clear_border)
· [Runnable label cleanup](<../examples/skimage tools/label_cleanup/README.md>)

## Label expansion and segmentation join

**Expand labels** (`skimage.expand_labels`) fills background from the
nearest foreground seed up to **Distance**. **Spacing Y** and **Spacing X**
define the units of distance along rows and columns. Existing labels and
excluded pixels are preserved. A mask or region limits where the block
writes new labels. Seeds anywhere on the image grid can influence selected
pixels. Equal-distance ties follow the installed SciPy distance transform.
**Added mask** marks the newly labeled pixels.

**Join segmentations** (`skimage.join_segmentations`) assigns one joined
label to each observed pair of source labels. Where both inputs are
background the output is zero. Where one input is excluded, the output is
-1 and the pair is omitted from the mappings. Enable **Return mapping** for
`[joined ID, original ID]` pairs for each input. Both planes must have equal
dimensions. The default also checks known coordinate frames and tickets.
**Pixel grid** permits inputs that were aligned independently, with the
output carrying A's spatial frame and ticket.

Both tools accept 2D uint8, uint16, int16, or int32 labels and emit int32.
Set an input's background to -1 when zero is a foreground class. Otherwise
-1 remains excluded. Both tools support up to 2.1 million pixels. The join
allows 10,000 foreground IDs per input and 10,000 foreground pairs.

[Expand labels API](https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html#skimage.segmentation.expand_labels)
· [Join segmentations API](https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html#skimage.segmentation.join_segmentations)
· [Runnable expansion and join](<../examples/skimage tools/label_expansion_join/README.md>)

## Random walker segmentation

**Random walker segmentation** (`skimage.random_walker`) accepts a grayscale
or RGB/BGR(A) image and an integer marker plane. Positive markers are fixed
class IDs. Zero is unknown. Negative markers and samples outside a wired
mask or region are inactive. Connect **Watershed seeds from points** to edit
markers on an image. The default checks the marker frame and known ticket.
Choose **Pixel grid** for independently saved, already aligned markers.

**Random walker volume** (`skimage.random_walker_volume`) takes scalar 3D
SimpleITK intensity and integer marker volumes with matching physical grids.
It uses the input's physical spacing and keeps its size, spacing, origin,
and direction. **Physical grid** mode allows independently loaded inputs
while requiring the same geometry.

Both blocks retain original positive IDs and mark unreachable or inactive
samples with -1. Enable **Probabilities** to emit one float32 map per class,
ordered by ascending marker ID. Use **Select group entry** to review a
specific class. Active probabilities sum to one and inactive probabilities
are zero.

Choose direct LU (`bf`), plain conjugate gradient (`cg`), Jacobi-preconditioned
CG (`cg_j`), or multigrid CG (`cg_mg`). Multigrid requires an additional
`pyamg` installation in the application's environment. **Beta** controls
the effect of gradients. **Tolerance** controls iterative convergence, and
**Probability tolerance** bounds permitted excursions from [0, 1].
2D spacing is configurable per axis. Volume spacing comes from the input.

Solves are limited to 250,000 grid samples, 16 classes, and two million
class-by-sample values. Direct solves allow up to 30,000 unknown pixels or
10,000 unknown voxels. Iterative solves allow 120,000 unknown pixels or
60,000 unknown voxels.

[Native random walker API](https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html#skimage.segmentation.random_walker)
· [PyAMG](https://pypi.org/project/pyamg/)
· [Runnable 2D example](<../examples/skimage tools/random_walker/README.md>)
· [Runnable 3D example](<../examples/SimpleITK Tools/random_walker_volume/README.md>)

## Active contours and Chan–Vese

**Active contour (snake)** (`skimage.active_contour`) refines an ordered
`[x,y]` path using image intensity, edges, and curve smoothness. Connect
points or a Shape Region. **Periodic** uses a closed outline and emits a
binary, subpixel-rasterized mask. The free and fixed endpoint choices use open
paths with at least four points. All choices emit refined subpixel coordinates
in the source frame, along with drawable starting and refined paths. An
initial path needs to be near the feature, especially when edges are weak.

**Chan–Vese segmentation** (`skimage.chan_vese`) moves the boundary based on
the intensities inside and outside it. It accepts a signed float level set,
a uint8 mask or editable region converted to a signed distance field, or a
checkerboard or disk preset. Positive field values are inside. The initial mask
can grow or shrink across the image. Tune the two region weights, curve
penalty, time step, and stopping tolerance. **Diagnostics** emits the final
signed field and the native energy history. **Info** reports the number of
iterations and whether the solver used the full iteration budget.

Both tools keep the original image unchanged and place masks and coordinates
on its pixel grid. They accept 2D grayscale and RGB/BGR(A). The snake uses the
three color planes and Chan–Vese uses luminance. Use **Pixel grid** on
Chan–Vese only for intentionally prealigned masks or signed fields loaded
separately. The tools cap image size at 2.1 million pixels, the snake caps
vertices at 512, and work limits combine input size with the iteration budget.

[Native snake API](https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html#skimage.segmentation.active_contour)
· [Native Chan–Vese API](https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html#skimage.segmentation.chan_vese)
· [Runnable comparison](<../examples/skimage tools/active_contours/README.md>)

## Morphological active contours

**Morphological Chan–Vese** (`skimage.morphological_chan_vese`) moves the
boundary based on intensities inside and outside. It accepts an editable
region, a binary mask, or a disk or checkerboard initializer. Set the two
region weights, iteration count, and smoothing operations per iteration.

**Morphological geodesic active contour**
(`skimage.morphological_geodesic_active_contour`) uses the gradient of an
edge indicator. Supply an aligned grayscale indicator with low values at
edges and high values in flat areas, or let the block prepare one with an
inverse Gaussian gradient. It returns the indicator for inspection or reuse.
Set the balloon force to expand, shrink, or disable that term, and choose an
automatic 40th-percentile or manual threshold for it. The balloon uses the
threshold divided by the magnitude of the force.

Both 2D blocks retain the source image, emit a uint8 mask with values 0 and
255, and draw the final boundary on the source. Color inputs use luminance
without alpha. Integer intensity images are scaled by their dtype range.
Floating-point intensities keep their input values. A supplied edge indicator
must be in `[0, 1]` after integer scaling.

The corresponding `_volume` blocks use scalar 3D SimpleITK volumes with an
optional aligned initial mask. They emit labels 0 and 1 and copy the source
spacing, origin, and direction. Evolution and Gaussian sigma use voxel
indices, so smoothing can span different physical distances on each axis of
an anisotropic grid. **Physical grid** permits independently loaded masks and
indicators that share the same geometry. Both dimensions have size and work
limits that account for the iteration and smoothing settings.

[Native morphological Chan–Vese](https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html#skimage.segmentation.morphological_chan_vese)
· [Native geodesic active contour](https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html#skimage.segmentation.morphological_geodesic_active_contour)
· [2D comparison](<../examples/skimage tools/morphological_contours/README.md>)
· [Volume comparison](<../examples/SimpleITK Tools/morphological_contour_volume/README.md>)

## SLIC superpixels and supervoxels

**SLIC superpixels (scikit-image)** (`skimage.slic`) clusters neighboring
pixels by location and intensity or color. Connect a mask, an editable region,
or both to limit initial seeds and label assignments. Use SLIC for fixed
compactness or SLICO for adaptive compactness. Set the approximate segment
count, iteration limit, Gaussian smoothing, and connectivity size factors.
Auto color space uses Lab for RGB/BGR(A) and intensity for grayscale.

**SLIC supervoxels** (`skimage.slic_volume`) uses the stored voxel spacing
for distances on a scalar 3D SimpleITK grid. A wired mask must have matching
size, spacing, origin, and direction. Enable **Physical grid** when loading
an already aligned mask from a different source ticket. The label and
boundary volumes preserve the original spatial geometry.

Both blocks emit int32 labels, a uint8 boundary map, and the actual segment
count. With the default **Start label** of 1, excluded samples are 0.
Selecting 0 makes it a valid segment ID and reserves -1 for excluded samples.
Remove 0 from **Ignored labels** in a downstream Measure Label Regions block
when working with zero-based IDs. The 2D block also provides a colored label
preview and drawable boundary graphics on the source image.

A shared Gaussian sigma uses the same units as spacing. Per-axis sigma
values are in pixels or voxels. Gaussian smoothing reads the full grid and
requires finite input on that grid. With zero sigma, nonfinite samples are
allowed outside the selection. Grid size, iterations, and masked seed counts are
bounded. With one requested segment in a masked grid, connected components
receive separate IDs when connectivity is enabled.

[Native SLIC API](https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html#skimage.segmentation.slic)
· [Image example](<../examples/skimage tools/slic_superpixels/README.md>)
· [Volume example](<../examples/SimpleITK Tools/slic_volume/README.md>)

## Felzenszwalb and Quickshift

**Felzenszwalb superpixels** (`skimage.felzenszwalb`) merges neighboring
pixels using their intensity or color differences. Set the merge scale,
Gaussian sigma, and minimum component size. Auto uses all RGB channels on a
color image. Luminance uses one grayscale plane. A larger scale generally
produces fewer regions.

**Quickshift superpixels** (`skimage.quickshift`) groups pixels by density
in joint color and position space. Set the color weight, density kernel,
maximum link distance, Gaussian sigma, and seed. Auto uses Lab for color
images and a single plane for grayscale. Lab conversion uses nonnegative
integer colors or floating-point RGB in `[0, 1]`. An explicit RGB mode uses
the original color coordinates.

Both algorithms fit the full frame. An optional mask or region clips the
label and boundary outputs. Count reports the distinct labels that remain
inside the selection. Foreground IDs start at one, with zero outside the
selection. The source image, colored label preview, and drawable boundaries
are available for review.

Enable **Return tree** on Quickshift to expose its full-frame hierarchy before
applying **Maximum distance**. Each parent is a zero-based row-major index
`row × width + column`. A root points to itself and has zero link distance.
Labels use the selected cut distance. The two hierarchy maps keep their
full-frame indices when a mask clips the labels. The block caps hierarchy
output at one million pixels and also bounds work based on the frame and
the density kernel width.

[Native Felzenszwalb API](https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html#skimage.segmentation.felzenszwalb)
· [Native Quickshift API](https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html#skimage.segmentation.quickshift)
· [Runnable comparison](<../examples/skimage tools/superpixel_comparison/README.md>)

## Morphological reconstruction

**Morphological reconstruction (scikit-image)** (`skimage.reconstruction`)
propagates the intensities in a grayscale **Seed** image through a per-pixel
**Mask** image. Dilation requires the seed to be no greater than the mask at
each pixel. Erosion requires the seed to be no lower than the mask. Both can
use the existing kernel editor for a standard or custom footprint. Use
**Offset** to place its origin explicitly in X, Y order. An empty offset
centers an odd-sized footprint.

**Morphological reconstruction volume** (`skimage.reconstruction_volume`)
uses scalar 3D SimpleITK inputs with matching size, spacing, origin, and
direction. Choose 6, 18, or 26 neighbors, or supply a custom binary grid in
slice, row, column order. Offsets are specified in X, Y, Z order. Connectivity
is evaluated in voxel indices, and outputs retain the mask volume's spacing,
origin, and direction.

Both blocks emit the reconstructed image, a mask of samples that changed
from the seed, and the number of changed samples. Intensities remain in
source units. Matching input types are preserved and mixed types are
promoted. For exact reconstruction, 64-bit integer inputs must be within
±2⁵³. The constraint mask owns the result frame and ticket. Choose **Pixel
grid** or **Physical grid** for an intentionally aligned, independently
loaded seed. Grid and footprint sizes are bounded.

[Native reconstruction API](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.reconstruction)
· [2D opening and closing by reconstruction](<../examples/skimage tools/morphological_reconstruction/README.md>)
· [3D connectivity comparison](<../examples/SimpleITK Tools/reconstruction_volume/README.md>)

## Small-object removal and hole filling

**Remove small objects** (`skimage.remove_small_objects`) removes 2D
components with area less than or equal to **Max size**. In Binary mode,
zero is background and the block groups nonzero pixels by 4- or 8-neighbor
connectivity. In Labels mode, all pixels with an ID count as one object.
It emits a binary mask, a removed-pixel mask, and, in Labels mode, the
retained int32 IDs with removed pixels set to the configured background ID.

**Fill small holes** (`skimage.remove_small_holes`) uses the same inclusive
cutoff for connected background pixels. **Enclosed** protects components
that reach the image edge or an exclusion. **Include border** allows small
edge-connected components to fill. The block emits a binary mask and a
filled-pixel mask. Label mode uses the selected background ID to form the
binary foreground.

With a selected background other than -1, both label modes treat -1 as
excluded. Set the background to -1 for zero-based labels. A cutoff of zero
leaves the foreground unchanged. An optional mask or region restricts where
the blocks write changes, while component size and connectivity are measured
on the full image.

[Native small-object API](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.remove_small_objects)
· [Native small-hole API](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.remove_small_holes)
· [Runnable comparison](<../examples/skimage tools/size_cleanup/README.md>)

## Height-based extrema

**H-maxima** (`skimage.h_maxima`) keeps bright plateaus with at least the
specified height. **H-minima** (`skimage.h_minima`) keeps dark plateaus with
at least the specified depth. The **Height** and **Depth** settings measure
positive intensity differences in source units. For a peak linked to a
higher peak, the relevant drop is measured to the connecting saddle.

The blocks accept 2D grayscale integer or floating-point samples. Heights
and depths exactly at the cutoff qualify. Fractional cutoffs on integer
images round up to the next whole intensity step. The editable footprint
defines neighbors, defaults to a 3×3 rectangle, and supports odd-sized
standard or custom kernels. Choose a cross for 4-neighbor connectivity.

The blocks return a binary mask of the qualifying plateaus, a pixel count,
and the original image. An optional mask or region clips the result on the
original grid. The search uses the full image. Connect **Mask** to
**Connected Components** to measure individual plateaus.

[Native H-maxima](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.h_maxima)
· [Native H-minima](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.h_minima)
· [Runnable comparison](<../examples/skimage tools/height_extrema/README.md>)

## Local maxima and minima

**Local maxima** (`skimage.local_maxima`) finds connected, equal-intensity
plateaus brighter than every neighbor of the plateau. **Local minima**
(`skimage.local_minima`) finds the corresponding dark plateaus. Both work
on finite 2D grayscale data and keep the input image and coordinate frame.

**Connectivity** can use four edge neighbors, eight neighbors including
diagonals, or an editable symmetric 3×3 footprint. Turn off **Allow borders**
to exclude any plateau that touches the image edge. An optional mask or
region clips the resulting plateau mask after evaluating the full image.

The blocks emit a binary mask and selected pixel count. Turn on **Emit
points** to also receive up to 100,000 `[x,y]` coordinates in row-major order.
Connect the mask to Connected Components for one measurement per region.

[Native local maxima](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.local_maxima)
· [Native local minima](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.local_minima)
· [Runnable comparison](<../examples/skimage tools/local_extrema/README.md>)

## Convex hull masks

**Convex hull of mask** (`skimage.convex_hull_image`) fits one 2D hull
around the foreground of an integer mask, including gaps between objects.
Use half-pixel offsets to include pixel extent or fit centers only. The
**Include borders** switch controls samples exactly on the hull boundary.
Center-only fitting returns an empty raster for collinear foreground.

**Convex hulls of connected objects** (`skimage.convex_hull_object`) uses
4- or 8-neighbor connectivity to find the input objects. It fits each hull
within its object's bounding box and unions the results. The **Overlap**
output shows positions covered by two or more hulls. Both 2D blocks can use
an optional mask or region to select input samples. **Clip to selection**
also applies that selection to the output raster.

**Convex hull of volume mask** (`skimage.convex_hull_volume`) fits one 3D
hull to a scalar integer SimpleITK image with noncoplanar foreground
centers. It exposes half-voxel offsets and a facet tolerance in voxel
coordinates. It returns an empty mask with a degenerate result flag if
the foreground lies in a plane or line. The hull and added voxels keep
the source spacing, origin, and direction.

All three blocks report area or volume in sample counts. **Added** marks
the output samples outside the contributing foreground. Grid size, object
count, and hull work are bounded.

[Native global hull](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.convex_hull_image)
· [Native per-object hull](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.convex_hull_object)
· [2D comparison](<../examples/skimage tools/convex_hull_masks/README.md>)
· [Volume example](<../examples/SimpleITK Tools/convex_hull_volume/README.md>)

## Component trees and attribute filters

**Build component tree** (`skimage.max_tree`) records how connected regions
merge as the grayscale threshold changes. It emits a parent-index image and
a reusable **Tree** packet containing the parent map and traversal. Both hold
zero-based, row-major pixel indices. Every parent precedes its children in
the traversal. The packet holds the source raster digest, 4- or 8-neighbor
connectivity, and polarity. Bright builds on source intensities. Dark builds
on scikit-image's inversion of the source.

**Grayscale area opening** (`skimage.area_opening`) lowers bright components
smaller than **Area threshold** to their surrounding intensity level.
**Grayscale area closing** (`skimage.area_closing`) raises dark components
below the same kind of cutoff. **Grayscale diameter opening**
(`skimage.diameter_opening`) and **Grayscale diameter closing**
(`skimage.diameter_closing`) use the longest side of the axis-aligned bounding
box. A long streak one pixel wide can survive a diameter cutoff. All four
filters retain components equal to the cutoff.

Connect a bright tree for opening or a dark tree for closing. Tree reuse
requires matching connectivity, exact source pixels and dtype, and compatible
coordinate frames. Each filter builds its own tree when its tree input is
unwired. See **tree_reused** in the **Info** output.

A mask or region limits where filters write changes. Component size is
measured on the full image. Filters preserve dtype and pixel grid. The
**Changed** mask identifies samples whose output differs from the source.
For floating-point closing, this can include rounding from the native
inversion. The blocks accept finite grayscale images with axes of 3 to
8192 pixels and up to 2.1 million pixels overall.

[Native max-tree API](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.max_tree)
· [Native area opening API](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.area_opening)
· [Native area closing API](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.area_closing)
· [Native diameter opening API](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.diameter_opening)
· [Native diameter closing API](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.diameter_closing)
· [Area opening example](<../examples/skimage tools/area_opening/README.md>)
· [Area closing and diameter filters example](<../examples/skimage tools/component_attribute_filters/README.md>)

## Ridge response filters

**Frangi ridge response** (`skimage.frangi`) compares Hessian eigenvalues across
Gaussian scales. Beta controls sensitivity to blob-like structures. Automatic
gamma uses half the maximum Hessian norm at the first listed scale, so its
position in the list matters. Fixed gamma uses the configured intensity scale.
**Hybrid Hessian response** (`skimage.hessian`) uses the same controls and
defaults to fixed gamma at 15. The native hybrid maps zero Frangi responses
to one. A flat background can therefore return one.

**Meijering ridge response** (`skimage.meijering`) normalizes curvilinear
response at each scale and combines scales by maximum. Alpha sets the weight
of the other Hessian eigenvalue. Automatic mode uses one third on 2D images.
**Multiscale ridge response** (`inspect.multiscale_ridges`) uses native Sato
with dark, bright, or both polarities. It emits response in grayscale intensity
units and the strongest Gaussian scale in pixels.

All four blocks use 2D image grids and support masking the output with a
region or mask. Full-source neighborhoods still contribute to the result,
including the automatic normalization. Sigma values are Gaussian settings in
pixels. Frangi, Meijering and hybrid Hessian emit float32 scores in [0, 1].

[Frangi API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html#skimage.filters.frangi)
· [Meijering API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html#skimage.filters.meijering)
· [Sato API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html#skimage.filters.sato)
· [Hybrid Hessian API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html#skimage.filters.hessian)
· [Runnable comparison](<../examples/skimage tools/ridge_comparison/README.md>)

## Edge gradients and frequency filtering

**Farid gradient** (`skimage.farid`) emits signed X or Y derivatives or the
native RMS magnitude over both axes. It operates on grayscale or luminance
in the original intensity units. An optional mask or region uses the native
one-pixel erosion at the output boundary. Filtering uses full-image
neighborhoods. Constant padding uses the configured intensity.

**Butterworth frequency filter** (`skimage.butterworth`) provides low-pass,
high-pass, and band-pass in cycles per pixel, with adjustable order and
squared or traditional gain. Band-pass applies a high-pass at the lower
cutoff and a low-pass at the upper cutoff on the same padded grid. Filtered
values remain signed floating-point samples in source intensity units.
Color channels are filtered independently and alpha is preserved. Masks
and regions limit output writes.

**FFT window** (`skimage.window`) generates tapered coefficients such as Hann,
Hamming, Kaiser, Tukey, and Gaussian. Use the native radial window, one
spatial axis, or the product of the two independent axis tapers. Interpolation
controls the radial window. Supply dimensions to generate coefficients on
their own, or wire an image to use its grid and emit the weighted image with
its alpha preserved. Coherent gain is the mean coefficient.

[Farid API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html#skimage.filters.farid)
· [Butterworth API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html#skimage.filters.butterworth)
· [Window API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html#skimage.filters.window)
· [Runnable comparison](<../examples/skimage tools/edges_and_frequency/README.md>)

## Directional texture co-occurrence

**Gray-level co-occurrence** (`inspect.gray_level_cooccurrence`) quantizes
8-bit or 16-bit intensities over the source depth or a manual range. Color
inputs are converted to grayscale. Choose direct pixel offsets or up to 16
distance and angle combinations. Angles start at 0° to the right and
increase clockwise on the image. The block measures each distance in
configuration order and visits the angles for that distance in their
configuration order.

Full-frame distance/angle counting uses the native matrix. A mask or region
counts pairs whose two endpoints are selected, using the same pixel offsets.
**Measurements** reports the requested distance and angle when applicable,
the actual integer offset, the undoubled pair count, and ten native texture
properties for each row. Symmetric counting adds each pair in reverse order.
Choose **Offset index** to send a specific row to the scalar output and its
matrix to the **Matrix** output. The matrix supports normalized probabilities
or raw integer counts. Existing projects continue to use their pixel offsets
and probability outputs by default.

[Co-occurrence API](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.graycomatrix)
· [Properties API](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.graycoprops)
· [Runnable stripe example](<../examples/skimage tools/cooccurrence_angles/README.md>)

## Scale-space blob detection

**Laplacian of Gaussian blobs** (`skimage.blob_log`) and **Difference of
Gaussians blobs** (`skimage.blob_dog`) use isotropic or per-axis sigma bounds.
LoG samples linear or logarithmic scales. DoG uses a ratio between
successive scales. Both support bright or dark features, absolute and
relative thresholding, overlap suppression, and border margins.
**Determinant of Hessian blobs** (`skimage.blob_doh`) uses a box-filter
approximation for both polarities and starts at a scale of 3 pixels.

The 2D blocks emit source-grid centers and a circle or ellipse collection
with the native sigma. LoG and DoG estimate radius as √2 times sigma on
each axis. DoH uses its native sigma as the radius estimate. Centers are
native pixel indices. Radii and areas represent the detected scale.
Masks and regions select centers after full-image detection and overlap
suppression. A minimum count can drive the block judgment.

**Scale-space volume blobs** (`skimage.volume_blobs`) runs LoG or DoG on a
scalar SimpleITK volume. Sigma is in voxels. It reports XYZ index centers,
physical centers using the input grid, and radius estimates of √3 times
sigma along the image axes in voxel and physical units. A volume mask
must share the input grid. Integer inputs are converted with scikit-image's
floating-point intensity scaling before detection.

[LoG API](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.blob_log)
· [DoG API](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.blob_dog)
· [DoH API](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.blob_doh)
· [2D disk example](<../examples/skimage tools/scale_space_blobs/README.md>)
· [Calibrated volume example](<../examples/skimage tools/volume_blobs/README.md>)

## Corner responses and local peaks

**Förstner corner response** (`skimage.corner_foerstner`) computes the
structure tensor at the configured Gaussian sigma and emits weight and
roundness. Its **Candidates** mask selects positive weights that meet the
roundness cutoff. Wire **Weight** and **Candidates** to the peak block's
image and mask inputs to select strong, round responses.

**Kitchen–Rosenfeld corner response** (`skimage.corner_kitchen_rosenfeld`)
emits a signed corner response with the configured derivative border mode
and constant exterior value. Both corner blocks use source intensity units
and return response maps on the input image grid. A mask or region zeros
output samples outside the selection while preserving full-image
neighborhoods for the calculation.

**Find local peaks** (`skimage.peak_local_max`) accepts a monochrome
response image. Configure the native distance, spacing norm, footprint,
absolute and relative cutoffs, and border margins. A mask or region bounds
the search. Optional aligned labels let the block select peaks within each
positive label, with per-label and overall limits. Outputs include XY
pixel centers in score order, source response scores, original label IDs
when wired, and a binary peak mask.

[Peak selection API](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.peak_local_max)
· [Förstner API](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.corner_foerstner)
· [Kitchen–Rosenfeld API](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.corner_kitchen_rosenfeld)
· [Runnable corner comparison](<../examples/skimage tools/corner_peaks/README.md>)

## Hessian determinant

**Hessian determinant** (`skimage.hessian_matrix_det`) returns a signed
float64 map. Exact mode uses the determinant of finite differences after
Gaussian smoothing and supports separate X and Y sigma values. Approximate
mode uses a box-filter approximation on a 2D integral image and requires a
scalar sigma of at least three pixels. Both modes use scikit-image's
floating-point intensity scaling for integer inputs. A mask or region
zeros the output outside the selection. The signed preview uses red for
positive values, blue for negative values, and gray for zero.

**Volume Hessian determinant** (`skimage.hessian_matrix_det_volume`) uses
the exact calculation on a scalar SimpleITK volume. Set sigma in voxel or
physical units, with optional separate values along the image axes. The
block preserves the input grid and reports the actual voxel sigma. When
derivatives are requested in physical units, it divides the voxel
determinant by the squared determinant of the voxel-to-physical Jacobian.
An optional scalar mask must share the volume grid.

[Hessian determinant API](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.hessian_matrix_det)
· [Bowl and saddle example](<../examples/skimage tools/hessian_determinant/README.md>)

## Haar-like descriptors

**Haar-like descriptors** (`skimage.haar_like_feature`) measures signed
rectangle sums on an integral image. Select horizontal or vertical
two-rectangle or three-rectangle features, four-rectangle checkerboard
features, or all families. Choose an input rectangle, wire a rectangle
region, or use the full image. Color inputs use luminance. Values retain
the source intensity scale. Native three-rectangle responses can shift
when the entire patch brightens because their added and subtracted areas
differ.

The block reports all native coordinates in order when a family fits the
configured limit. For larger families it samples evenly through that
ordering. **Layout** records the window size, family and inclusive rectangle
coordinates for each descriptor column. Coordinates are relative to the
selected rectangle. Wire the layout to measure exactly those columns on
another patch with the same dimensions. **Feature index** selects a
column for the **Value** output and draws its added and subtracted
rectangles on the input image.

[Haar feature API](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.haar_like_feature)
· [Native coordinates API](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.haar_like_feature_coord)
· [Reusable layout example](<../examples/skimage tools/haar_like_descriptors/README.md>)

## Dense DAISY descriptors

**Dense DAISY descriptors** (`skimage.daisy`) describes local gradients
on a regular image grid. Configure the spacing, outer radius, ring count,
histograms per ring, orientation bins, and normalization. Custom ring
radii set the outer radius and count. Custom sigma values set the Gaussian
smoothing of each ring. The center histogram shares the first ring's sigma.

The grid starts one outer radius inside the image. A mask or region keeps
selected centers while descriptors use full-image neighborhoods. The
**Features** record contains the grid origin, shape, spacing, and original
row index of each retained point. The radius matcher checks the backend
and descriptor settings. Use **Show histograms** with **Preview index** to
draw the ring histograms for one selected descriptor.

The block bounds its descriptor width, output grid, and native histogram
workspace. Reduce the cropped image size or the histogram settings if the
workspace limit is reached. Increase **Step** if the output grid is too large.

[scikit-image DAISY API](https://scikit-image.org/docs/0.26.x/api/skimage.feature.html#skimage.feature.daisy)
· [Known-translation example](<../examples/skimage tools/dense_daisy/README.md>)

## Phase cross-correlation and log-polar registration

**Phase cross-correlation** (`skimage.phase_cross_correlation`) measures
the translation to apply to the moving image. Outputs include an X/Y shift
in pixels and an affine transform for **Warp affine**. The transform records
both image coordinate frames. In unmasked mode, configure subpixel
upsampling, normalization, and spatial disambiguation of wrapped shifts.
The native normalized RMS error and phase difference are emitted in this mode.

Wire a mask or region on either image grid to use masked correlation and
its overlap ratio. The other side uses all pixels if unwired. Masked inputs
can have different dimensions. The output translation maps pixel origins,
including when the native masked result is centered on differently sized
grids. Error and phase difference are unavailable in masked mode.

**Register rotation and scale (log-polar)** (`inspect.logpolar_registration`)
also offers a scikit-image **Polar backend** for its log-polar spectrum.
It continues to evaluate the proposed rotations and scales through spatial
verification and the existing ambiguity gates.

[Phase cross-correlation API](https://scikit-image.org/docs/0.26.x/api/skimage.registration.html#skimage.registration.phase_cross_correlation)
· [Polar warp API](https://scikit-image.org/docs/0.26.x/api/skimage.transform.html#skimage.transform.warp_polar)
· [Translation example](<../examples/skimage tools/phase_cross_correlation/README.md>)
· [Rotation and scale example](<../examples/skimage tools/logpolar_similarity/README.md>)

## Dense optical flow

**TV-L1 optical flow (scikit-image)** (`skimage.optical_flow_tvl1`) and
**Iterative Lucas–Kanade flow** (`skimage.optical_flow_ilk`) estimate how
each reference pixel moves in a same-size image. TV-L1 exposes attachment,
tightness, solver iterations, and tolerance. iLK exposes the integration
radius and uniform or Gaussian neighborhood weights. Both expose warp
count, median prefiltering, and working precision.

The field is indexed on the reference grid and stores **dx, dy** in
pixels. The flow record binds both input images. In pull mode, wire
**Moving** as the warp's image and **Reference** as its target. To warp
the reference forward, select **Source to target** on both blocks and
reverse those image roles. Masks and regions restrict output on the
reference grid. The solver uses the full images. **Support** marks the
selected pixels whose donors lie inside the moving image.

**Optical flow on volumes** (`skimage.optical_flow_volume`) runs either
solver on scalar SimpleITK inputs sharing a physical grid. It emits an
XYZ vector image in voxel units or physical units and a scalar support
image. The physical vectors apply the grid's spacing and direction
matrix. Use the support image to distinguish the valid donor region.

[TV-L1 API](https://scikit-image.org/docs/0.26.x/api/skimage.registration.html#skimage.registration.optical_flow_tvl1)
· [Iterative Lucas–Kanade API](https://scikit-image.org/docs/0.26.x/api/skimage.registration.html#skimage.registration.optical_flow_ilk)
· [Known-displacement example](<../examples/skimage tools/dense_optical_flow/README.md>)

## Spatial phase unwrapping

**Unwrap phase (scikit-image)** (`skimage.unwrap_phase`) accepts a 2D float
monochrome image of wrapped radians in [−π, π]. A region and a binary mask
can be combined. Choose **pixel grid** alignment for a separately loaded mask
that shares pixel positions with the phase image. When both inputs carry
tickets, configure the sources to share a ticket. **Unwrap phase on volumes**
(`skimage.unwrap_phase_volume`) accepts a scalar float SimpleITK volume and
an optional mask on its physical grid. Both exclude nonfinite input samples.

Enable wrap-around along any periodic axis to connect its opposite faces.
The result contains float64 phase in radians and a binary validity mask on
the input grid. Excluded samples are NaN. Each connected area has an
undetermined whole-turn offset. Use `3d.unwrap_phase` when a fringe workflow
needs to anchor an absolute cycle using known phase references.

The image block accepts up to 1,048,576 pixels and the volume block up to
250,000 voxels. The app serializes the native solve across the two blocks
because the C implementations share random state. In scikit-image 0.26, both
wrappers initialize that state through the default `rng=None` path.
On 0.26.0, repeated calls with an identical integer seed produced different
results on ambiguous 2D and 3D inputs. The blocks use the verified repeatable
default, with explicit seed control pending release qualification.

[Native API](https://scikit-image.org/docs/0.26.x/api/skimage.restoration.html#skimage.restoration.unwrap_phase)
· [Pinned native seed handling](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/restoration/_unwrap_2d.pyx)
· [Development RNG handling](https://github.com/scikit-image/scikit-image/blob/main/src/_skimage2/restoration/_unwrap_2d.pyx)
· [Runnable phase example](<../examples/skimage tools/phase_unwrap/README.md>)

## Piecewise affine registration

**Register image (piecewise affine)** (`skimage.piecewise_affine`) fits
3–128 ordered pairs of `[x,y]` landmarks. Set them in the block or wire data
connectors with the point lists. A wired target image or target point frame
defines the output grid. You can also specify the output dimensions. The fit
uses scikit-image to triangulate target points and locate source donors.
Pairs that yield ill-conditioned triangles or mixed orientations raise an
input error.

The warp preserves the source dtype, color encoding and ticket. Its validity
mask marks target pixels with mapped source centers within the fitted hull.
Choose nearest, linear, cubic, or Lanczos4 sampling and a constant fill.
Use nearest for label-like values and linear for float64 images. Set a
minimum valid fraction to issue an inspection failure when coverage is low.

Map X and Map Y are float32 output-to-input coordinates tagged with their
source and target frames. To replay on the same source grid, connect both to
`cv.remap` and use the fit's interpolation and constant border value.
Use the validity mask to exclude locations outside the hull from measurements.
The block bounds each grid to 2,097,152 pixels, with a separate limit on the
product of target pixels and triangle count.

[Native transform](https://scikit-image.org/docs/0.26.x/api/skimage.transform.html#skimage.transform.PiecewiseAffineTransform)
· [Runnable registration example](<../examples/skimage tools/piecewise_affine/README.md>)

## Swirl warp

**Swirl image** (`skimage.swirl`) warps a monochrome or color image around
a source-pixel center. The automatic center uses half the source width and
height, as in scikit-image. Strength controls the twist in radians at the
center and radius controls its decay. Additional rotation uses degrees.
Set the output dimensions, spline order from nearest through quintic, padding
mode, constant fill, and intensity clipping. The output retains the source
dtype and stored color encoding and uses raw intensity units. Integer interpolation
results are rounded and saturated to the source dtype.

Map X and Map Y describe where each output pixel samples the source before
padding. They carry the source and output frames and work with
`cv.remap_selection` to carry source inspection regions onto the warped
grid. The validity mask describes donor-center coverage. OpenCV and
scikit-image apply their own interpolation and border rules.

Source and output grids each support 2–8192 pixels per axis, up to 2,097,152
pixels and 4,194,304 channel samples.

[Native swirl API](https://scikit-image.org/docs/0.26.x/api/skimage.transform.html#skimage.transform.swirl)
· [Runnable selection example](<../examples/skimage tools/swirl_selection/README.md>)

## Hough ellipse detection

**Hough ellipse detection** (`skimage.hough_ellipse`) accepts an 8-bit
monochrome edge map. Nonzero pixels vote. Connect a mask or region to limit
which edges can vote. The block exposes the vote threshold, the squared
minor-radius histogram step through **Accuracy**, minimum endpoint
separation and the maximum minor radius. The native minimum size also
excludes votes close to the candidate center.

Each result has center `[x,y]`, full major and minor axis lengths, a
clockwise major-axis angle from +X modulo 180°, and a vote count. The
collection's **Strength** metric holds the vote count. Several hypotheses
can describe the same physical ellipse. Connect **Best Fit** to **Region
from fitted shape** to inspect the highest-vote ellipse.

Use a thin edge map and a tight selection. The block accepts up to 512
voting pixels on a grid of up to 2,097,152 pixels and 8192 per axis. It also
bounds the number of histogram bins per endpoint pair and their combined
work. Reduce the maximum minor radius or increase **Accuracy** if the
requested histogram exceeds those limits.

[Native Hough ellipse API](https://scikit-image.org/docs/0.26.x/api/skimage.transform.html#skimage.transform.hough_ellipse)
· [Runnable ellipse example](<../examples/skimage tools/hough_ellipse/README.md>)

## Hough line peaks

**Hough line peaks (scikit-image)** (`skimage.hough_line`) accepts an 8-bit
edge map and optional mask or region. Choose the first normal angle and the
number of equally spaced angle bins across a half-turn. Set the vote minimum
and the native suppression radii in angle and distance bins. A vote minimum
of zero uses peaks above half the strongest response.

The accumulator stores exact vote counts as float32 in its own frame.
Rows represent signed normal distance in one-pixel steps. Columns represent
normal angles in degrees. The **Axes** output describes the bin origins
and spacing. A vertical line has a 0° normal. At −90°, a horizontal line
at row 28 has rho −28 pixels.

The line collection spans the first to last supporting edge projected onto
each peak, so it can cover gaps between those edges. **Strength** is the vote
count and **Length** is the span in pixels. When a native peak centroid lands
beside its reported vote count, the block uses the nearest bin with that count.
The example filters short spans and sorts the remaining lines left to right.
Separate limits bound the accumulator size, voting work, and peak suppression.

[Native Hough transform and peak API](https://scikit-image.org/docs/0.26.x/api/skimage.transform.html#skimage.transform.hough_line)
· [Runnable line example](<../examples/skimage tools/hough_line/README.md>)

## Probabilistic Hough line segments

**Probabilistic Hough line segments** (`skimage.probabilistic_hough_line`)
traces 8-bit edge maps, with a mask or region to restrict participating
edges. Set the vote threshold, endpoint separation, maximum consecutive
missing pixels, and random seed. The native length test uses the larger X
or Y endpoint displacement. The collection's **Length** metric is Euclidean.

Set the first normal angle, sweep, and bin count to target a direction. One
bin searches only the first angle. For example, −90° searches horizontal
lines. Gaps created by a mask or region count toward **Line Gap**. Set the
same seed to repeat the search on the same edge map.

Outputs include `[x0,y0,x1,y1]` endpoint rows in the source frame and a line
collection. The result cap retains the longest segments. Separate limits
bound the native accumulator, voting work, and line tracing.

[Native probabilistic transform](https://scikit-image.org/docs/0.26.x/api/skimage.transform.html#skimage.transform.probabilistic_hough_line)
· [Runnable broken-edge example](<../examples/skimage tools/probabilistic_hough_line/README.md>)

## Gaussian image pyramids

**Gaussian pyramid (scikit-image)** (`skimage.pyramid_gaussian`) builds a
largest-first image set from gray or RGB-family images. Set the total level
count, or use zero to build up to nine distinct levels. Choose the scale
factor, Gaussian sigma, spline order, and boundary padding. Automatic
sigma is one third of the scale factor.

By default the set preserves the input dtype. Gaussian steps run in
floating point, and integer levels are rounded only when emitted. Choose
raw float to retain fractional intensities or scaled float to use the
native integer-to-float intensity convention. Edge and symmetric padding
use scikit-image Gaussian filtering and resize with the corresponding
smoothing aliases for scikit-image 0.26.

The **Images** port works with the standard pyramid selector and with
image inputs that choose a pyramid level. Smaller levels carry a transform
to level zero using each axis's actual size ratio and half-pixel offset.
The source frame is composed through the same transform. This accounts for
rounding at fractional scales and on odd image dimensions.

[Native Gaussian pyramid API](https://scikit-image.org/docs/0.26.x/api/skimage.transform.html#skimage.transform.pyramid_gaussian)
· [Runnable centroid example](<../examples/skimage tools/gaussian_pyramid/README.md>)

## Laplacian scale-space bands

**Laplacian scale-space (scikit-image)** (`skimage.pyramid_laplacian`) uses
the same scale, sigma, spline order, and boundary settings as the Gaussian
pyramid. Each level subtracts its Gaussian-smoothed image from the current
image. The smoothed image is then resized for the next level. The output
contains signed floating-point detail at every level, including the last.
The OpenCV pyramid reconstructor requires a coarse approximation band.

Choose raw or normalized integer sample units. Edge and symmetric padding
use scikit-image's filter and resize functions with the corresponding
smoothing modes for version 0.26. The standard pyramid selector provides
a signed preview with zero displayed as gray. Selecting a level preserves
its actual values and its pixel-center transform to the largest grid.

[Native Laplacian pyramid API](https://scikit-image.org/docs/0.26.x/api/skimage.transform.html#skimage.transform.pyramid_laplacian)
· [Runnable signed-band example](<../examples/skimage tools/laplacian_scale_space/README.md>)

## Radon forward projection

**Radon projection (scikit-image)** (`skimage.radon`) sums grayscale
intensity along rotated lines. Set an ordered list of angles in degrees
or a regular sweep. An optional mask and region zero excluded pixels
before projection. **Preserve Range** keeps the source intensity units.
Clear it to use scikit-image's integer-to-float intensity scaling.

The projection stores a sinogram with one angle per column and one
detector bin per row. **Axes** records the actual angles, one-pixel
detector spacing, and rotation center in source pixels. The raw
sinogram has a separate pixel frame from the source. **Circle Crop**
uses the native square crop and zeros pixels beyond its inscribed
circle around the effective rotation center.

Projection peaks use the same source-grid line collection as the
OpenCV Radon block. The comparison example verifies the axis-aligned
sums with a known phantom. At oblique angles the interpolation in the
two backends can give different sums.

[Native Radon API](https://scikit-image.org/docs/0.26.x/api/skimage.transform.html#skimage.transform.radon)
· [Runnable forward-projection comparison](<../examples/skimage tools/radon_projection/README.md>)

## Filtered back projection

**Filtered back projection** (`skimage.iradon`) consumes raw sinograms
from the scikit-image or OpenCV Radon blocks. It reads attached angles
in column order. For an imported sinogram, wire an **Axes** record or
set the angle list. With no angle information the block samples a
regular half-turn. The native algorithm weights the views equally.

Choose the frequency filter, interpolation, support, square output
size, and whether to preserve the input sample range. Automatic support
follows the source Radon setting. A zero output size uses the detector
count for circular support and the longer source dimension for tagged full
support. Untagged full support uses the native detector-based estimate.

The reconstructed center maps to the rotation origin recorded in the
axes, including when the requested output is a different size. The support
mask marks the geometric reconstruction domain. The preview stretches the
display range while retaining the raw signed samples at the image output.
The block checks the attached axes and rejects a tagged sinogram preview.

[Native inverse Radon API](https://scikit-image.org/docs/0.26.x/api/skimage.transform.html#skimage.transform.iradon)
· [Runnable reconstruction example](<../examples/skimage tools/filtered_back_projection/README.md>)

## SART reconstruction

**SART reconstruction** (`skimage.iradon_sart`) takes raw sinograms from a
projection block or imported detector samples with one angle per column. It
runs 1–16 passes, with controls for relaxation, clip bounds, working precision
and signed shifts in detector pixels. A wired shift list takes precedence over
the saved list. The optional initial estimate must be monochrome and match the
detector-sized square grid. Choose **pixel_grid** to align an independent
image by pixel index. The block works on a private copy of the estimate.

The floating-point reconstruction keeps the source frame and ticket when
available. The block can measure the agreement with the sinogram after each
pass or only after the last pass. It projects the image inside the circular
support with scikit-image Radon, samples the prediction at the shifted
detector positions, and reports the RMSE of measured minus predicted samples.
The final prediction and signed residual use the input detector grid. Select
**off** to skip forward projections while retaining the per-pass update RMSE.

[Native SART API](https://scikit-image.org/docs/0.26.x/api/skimage.transform.html#skimage.transform.iradon_sart)
· [Runnable SART example](<../examples/skimage tools/sart_reconstruction/README.md>)

## Histology stain separation and recombination

**Separate histology stains** (`skimage.separate_stains`) accepts RGB/BGR
brightfield images, ignores alpha, and uses all 11 paired native presets.
Choose HED for hematoxylin, eosin and DAB or HDX for hematoxylin and DAB
with a third basis residual. The Info output names the planes in their wired
order. Unsigned integer inputs use their full-scale intensity. Float inputs
use transmission intensity in [0, 1]. Native separation floors transmission
at 1e-6, applies a scaled logarithm and clips negative concentrations to zero.
Each plane carries raw float64 concentrations and its basis and channel index.
The native conversion derives normalized optical density from log-transmission,
floors RGB transmission at 1e-6, and clamps negative concentrations to zero.
A mask or region leaves the source grid intact and sets excluded samples to
zero. Select **pixel_grid** to align a separately loaded mask by index. The
result previews stretch each plane for display.

**Combine histology stains** (`skimage.combine_stains`) uses the paired RGB
matrix. It checks the order and basis of tagged planes and rejects differing
known frames or tickets. Use the matching preset explicitly when all planes
are imported without metadata. Source output settings restore the original
RGB/BGR order and sample depth from the tags. Untagged planes default to RGB
float32. Three zero concentrations produce white. Native clipping and output
quantization can introduce round-trip error. Use Compare image quality to
measure it on the aligned grids.

[Native stain separation](https://scikit-image.org/docs/0.26.x/api/skimage.color.html#skimage.color.separate_stains)
· [Native stain recombination](https://scikit-image.org/docs/0.26.x/api/skimage.color.html#skimage.color.combine_stains)
· [Runnable HDX example](<../examples/skimage tools/stain_separation/README.md>)

## Lab color difference maps

**Lab color difference map** (`skimage.delta_e`) compares each sample pixel
with an aligned reference image or a fixed Lab swatch. Wire a swatch from
**Measure Lab color** or enter its `[L, a, b]` values. Image inputs use the
application's Lab conversion. Tagged floating-point Lab uses L in [0, 100]
and signed a and b. Color input floats use normalized intensity.

The method dropdown offers **CIE76**, **CIE94**, and **CIEDE2000**. CIE94 uses
the reference color first. Graphic Arts and Textiles supply kL, k1 and k2
with adjustable kC and kH. Custom makes all five factors adjustable.
CIEDE2000 exposes kL, kC and kH.

Images must have the same width and height. The default checks known frames.
Select **pixel_grid** to align registered reference images and masks by index.
A region and mask intersect when both are wired. The raw Delta E map and
over-limit mask retain the sample coordinates and ticket with zeros outside
the selection. The result preview displays a heatmap. Enable the optional
inspection judgment to limit the fraction of selected pixels above the
configured Delta E tolerance.

[Native color difference APIs](https://scikit-image.org/docs/0.26.x/api/skimage.color.html#skimage.color.deltaE_cie76)
· [Runnable color swatch example](<../examples/skimage tools/delta_e_inspection/README.md>)

## Label coloring

**Colorize segmentation labels** (`skimage.label2rgb`) accepts a 2D integer
label plane and an optional gray or color underlay. **overlay** cycles the
native, high-contrast, or custom palette across foreground IDs in numeric
order. It exposes label opacity, underlay opacity, saturation, and the
background ID and color. A custom palette lists RGB triplets in [0, 1].
With an underlay, overlay mode blends a painted background at the label
opacity. Without an underlay, it renders opaque colors. **avg** requires an
underlay and fills each label with its mean color. Its background can retain
the underlay or use a solid color.

Choose RGB or BGR and the output sample depth. Floating output uses [0, 1].
The rendering and original label plane retain the label grid and ticket.
An underlay must match the label dimensions. Select **pixel_grid** to align
separately loaded images by pixel index. Signed and sparse IDs remain intact
at the label output.

[Native label coloring API](https://scikit-image.org/docs/0.26.x/api/skimage.color.html#skimage.color.label2rgb)
· [Runnable label coloring example](<../examples/skimage tools/label_coloring/README.md>)

## Histogram matching

**Match image histogram** (`skimage.match_histograms`) remaps source values
using the cumulative distribution of a reference image. Per-channel mode
matches gray to gray or corresponding RGB/BGR channels. Luminance mode
accepts gray and color references. It applies the same brightness change to
each color component, which preserves component differences before clipping.
The source channel order and any alpha samples are retained.

Raw mode uses the reference sample values directly. **dtype_scaled** maps
unsigned integer and unit-float ranges to the source scale. Use raw mode
for signed samples or intensities with physical units. Source output rounds
integers and clips values to its data type, or to [0, 1] for scaled float
output. Select float64 to retain fractional mapped values without clipping
to the source range. The Info output reports the fitted sample counts,
matched range and how many components clipped.

The inputs can have different sizes. Optional masks and regions select the
samples used to fit each distribution. The fitted mapping updates only the
selected source pixels. **Match volume histogram**
(`skimage.match_histograms_volume`) applies the same operation to scalar 3D
SimpleITK volumes. Each optional volume mask shares the physical grid of its
own input. The output retains the source geometry, metadata, and ticket.
Each input is limited to 2,097,152 pixels or voxels.
With a flat source selection, the native CDF maps the sole source level to
the maximum selected reference value.

[Native histogram matching API](https://scikit-image.org/docs/0.26.x/api/skimage.exposure.html#skimage.exposure.match_histograms)
· [Image example](<../examples/skimage tools/histogram_matching/README.md>)
· [Volume example](<../examples/skimage tools/histogram_matching_volume/README.md>)

## Intensity rescaling

**Rescale image intensity** (`skimage.rescale_intensity`) fits its input
range from selected extrema, the input data type, explicit endpoints, or two
percentiles. It clips values to the fitted input range before mapping to
explicit output bounds, selected extrema, or the output data type's range.
The data-type output follows scikit-image's nonnegative convention when the
input lower bound is nonnegative. Source depth is the default. Integer
storage is rounded and saturated. For color, fit one joint map or separate
maps by channel. The block keeps source channel order and handles alpha
independently of the intensity range.

When both input endpoints coincide, choose native clipping, preservation of
the selected raw values, midpoint fill, or an error. A mask or region restricts
the fit and the write to the selected pixels. Outside the selection you can
keep the raw intensities in the output depth or set them to zero. Info includes
the applied input and output bounds, the stored range, and counts of samples
clipped by the input bounds or by output storage.

**Rescale volume intensity** (`skimage.rescale_intensity_volume`) uses the
same policies for scalar 3D SimpleITK images and an optional mask on the
source physical grid. It preserves source geometry, metadata, and ticket.
Each block supports up to 2,097,152 pixels or voxels.

[Native intensity rescaling API](https://scikit-image.org/docs/0.26.x/api/skimage.exposure.html#skimage.exposure.rescale_intensity)
· [Runnable percentile example](<../examples/skimage tools/intensity_rescaling/README.md>)

## Calibrated volume Gaussian

**Calibrated volume Gaussian** (`skimage.gaussian_volume`) smooths a scalar
3D SimpleITK image. Enter a common sigma or three values in X, Y, Z order
along the source image axes. Physical sigma uses the same units as the
image spacing. Each physical deviation is divided by that axis's spacing
before filtering the Z, Y, X sample array. A zero sigma skips that axis.
The output keeps the source spacing, origin, direction, tags, and ticket.

The block exposes the native border modes, the constant border sample, and
kernel truncation. Raw intensities are preserved by default. With Preserve
range off, integer inputs use scikit-image float normalization, and the
constant border sample is in those normalized units. Choose native float
precision, float32, float64, or the source storage depth. Normalized integer
inputs use floating output. Raw integer output in source depth is rounded and
clipped to its storage range.

Filter neighborhoods span the full image. An optional mask on the source
physical grid controls where the block writes filtered values. Outside the
mask it keeps the working intensities or writes zero. Info reports both
sigma conventions, kernel radii, and output depth. The input is bounded to
2,097,152 voxels, and large kernels have a separate work limit.

[Native Gaussian filtering API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html#skimage.filters.gaussian)
· [Runnable anisotropic grid example](<../examples/skimage tools/calibrated_volume_gaussian/README.md>)

## Volume gradients

**Volume gradient** (`skimage.gradient_volume`) runs the scikit-image Sobel,
Scharr, or Prewitt operator on a scalar 3D SimpleITK image. Choose a signed
X, Y, or Z response or a magnitude. Expose `dx`, `dy`, and `dz` to wire
additional signed components. Component names follow the source image axes
while the native array is ordered Z, Y, X. The output keeps the source
physical geometry and ticket.

**Native** responses use each operator's centered difference. **Physical**
divides each signed response by twice that axis's voxel spacing to express
the derivative per physical unit along the source axis. RMS magnitude uses
scikit-image's convention, and Euclidean magnitude gives the length of the
three components. Select native float precision, float32, or float64 output.
Turning Preserve range off applies native scikit-image integer normalization.

An optional mask on the source physical grid zeros responses outside the
selected area. **valid_neighborhood** also requires the full 3 × 3 × 3
footprint to fit inside the mask and image, matching the native mask erosion.
The block exposes native border modes and the constant border sample. The
source volume is limited to 2,097,152 voxels.

[Sobel, Scharr, and Prewitt filter APIs](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html#skimage.filters.sobel)
· [Runnable stepped ramp example](<../examples/skimage tools/volume_gradients/README.md>)

## Roberts cross edges

**Roberts cross edges** (`skimage.roberts`) returns native Roberts magnitude
or one of its two signed diagonal responses. It takes a grayscale image or
computes luminance from a color image. Raw intensity units are preserved by
default. Turn Preserve range off to use scikit-image integer normalization.
The response uses native float precision, float32, or float64.

**Roberts cross on volume slices** (`skimage.roberts_volume`) applies the
same 2D operator to every plane of a scalar 3D SimpleITK image. Select **XY**,
**XZ**, or **YZ** in the source image's local coordinates. Responses use
in-plane sample differences. The output maintains the complete source grid,
including its spacing, direction, origin, metadata, and ticket.

An optional mask restricts the output in either block. The 2D block also
accepts a region. Choose **valid_neighborhood** to apply scikit-image's
mask erosion within each plane. Info reports the selected input count
and, for a volume, the plane and the number of slices processed. Each
input is limited to 2,097,152 pixels or voxels.

[Native Roberts filter API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html#skimage.filters.roberts)
· [Runnable image and slice comparison](<../examples/skimage tools/roberts_edges/README.md>)

## Laplacian responses

**Laplacian edges** (`skimage.laplace`) filters an image using the
scikit-image spatial stencil. It converts color to luminance. **Volume
Laplacian** (`skimage.laplace_volume`) applies the 3D stencil to a scalar
SimpleITK image and retains the source geometry, metadata and ticket.

The stencil uses the center and its two immediate neighbors on each axis.
That gives five nonzero coefficients in 2D and seven in 3D. The native
scikit-image sign is the negative Laplacian and gives a positive center
coefficient. The **laplacian** sign reverses it. The native FFT support
size leaves the spatial stencil fixed. In physical volume mode each axis
has a weight of 1 divided by its squared voxel spacing.

The blocks expose boundary modes, the constant border sample, float output
precision, and raw or normalized intensity units. An optional mask restricts
the responses. **valid_neighborhood** uses scikit-image's full neighborhood
mask erosion. Info reports the coefficients and spacing weights used.
Each input is limited to 2,097,152 pixels or voxels.

[Native Laplace filter API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html#skimage.filters.laplace)
· [Runnable quadratic field example](<../examples/skimage tools/volume_laplacian/README.md>)

## Volume rank filtering

**Volume rank filter** (`skimage.rank_volume`) accepts scalar 3D uint8 and
uint16 SimpleITK images. The dropdown exposes 18 native 3D operations,
including median, min/max, mean, local gradient, Otsu, entropy, sum and
population. Sum and population use float64 storage to hold the full count
or sum. Entropy is float64 in bits. Other operations retain source depth
and native rank conventions.

Choose a ball, ellipsoid, box, cuboid, octahedron, cross, or custom 0/1
footprint. Preset radii, cuboid lengths, and anchor shifts use X, Y, Z
order. Custom footprints are nested
arrays in Z, Y, X order. The default anchor is at the floor center of each
axis. The block centers each shifted footprint before native execution
to keep those XYZ semantics consistent.

The neighborhood mask selects contributing voxels. The independent output
mask zeros the result outside its selection. Each mask shares the source
physical grid. At the boundary, the native neighborhood uses in-grid
voxels, and an empty neighborhood yields zero. The block keeps the
source geometry, tags and ticket. Inputs are bounded to 2,097,152 voxels,
with an additional work limit based on footprint size and histogram bins.
Info reports the actual histogram bin count and footprint anchor.

[Native rank filter API](https://scikit-image.org/docs/0.26.x/api/skimage.filters.rank.html)
· [Runnable masked rank example](<../examples/skimage tools/volume_rank_filter/README.md>)

## Volume morphology

**Volume morphology** (`skimage.morphology_volume`) provides native
erosion, dilation, opening, and closing on scalar 3D SimpleITK images.
Grayscale mode preserves sample depth. Binary mode treats nonzero samples
as foreground and emits a uint8 mask with values of 0 or 255.

The block shares the volume rank filter's footprints. Choose **Ball** with
one voxel radius. Turn off **Strict radius** to add half a voxel to the
ball's distance cutoff. Choose **Octahedron** with one radius or individual
XYZ radii. **Box** takes voxel radii and **Cuboid** takes XYZ edge lengths.
Equal lengths give a cube. Custom arrays use ZYX order.

**Decomposition** applies to morphology. **Sequence** uses native smaller
footprints for balls, equal-radius octahedra, and boxes or cuboids.
**Separable** uses one footprint per axis for boxes or cuboids.
For even lengths, cuboids use separable components. A ball sequence uses
an approximation with its own voxel support. **Strict radius** applies
when decomposition is **None**. Decomposition uses the default anchor.
Use a single footprint for a shifted anchor or a rank neighborhood. The
Info output reports the effective decomposition and active voxel count.

The operation uses the native boundary mode
on each pass, including **ignore** for neutral boundaries, or **constant**
with a value in the source storage range. Integer grayscale constant values
are whole samples. A nonzero binary constant means foreground.

An optional mask on the source physical grid controls where results are
written. Neighborhoods use the full input. Choose to preserve or zero
unselected voxels. Results retain source geometry, metadata and ticket.
Info reports the anchor, active footprint size, boundary and voxel counts.
The input limit is 2,097,152 voxels with a separate footprint work limit.

[Native morphology API](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.erosion)
· [Runnable 3D morphology example](<../examples/skimage tools/volume_morphology/README.md>)
· [Compare 3D footprints](<../examples/skimage tools/volume_footprints/README.md>)

## Volume skeletonization

**Skeletonize volume** (`skimage.skeletonize_volume`) runs Lee thinning
throughout a scalar 3D SimpleITK volume of up to 2,097,152 voxels. Nonzero
samples are foreground. To restrict the input, connect a mask on the same
physical grid. Excluded voxels become background before thinning, so a
mask that cuts across a branch can change its skeleton.

The output is a uint8 mask with values of 0 or 255. It retains the input
geometry, metadata and ticket. Lee thinning works in voxel coordinates.
The voxel count reports the size of the skeleton in samples. Extract
matching source and output slices to inspect the result.

[Native skeletonization API](https://scikit-image.org/docs/0.26.x/api/skimage.morphology.html#skimage.morphology.skeletonize)
· [Runnable 3D skeleton example](<../examples/skimage tools/volume_skeletonization/README.md>)

## Volume connected-component labeling

**Label connected volume components** (`skimage.label_volume`) labels
objects across a scalar 3D SimpleITK volume of up to 2,097,152 voxels.
Choose **6** to join face neighbors, **18** to include edge neighbors, or
**26** to include corner neighbors. The default is **26**.

**Binary** mode joins any connected samples that differ from the configured
background. **Equal values** mode groups connected samples with the same
integer value. Set **Background value** to the exact input value to exclude.
An optional same-grid mask excludes voxels before labeling, so it can split
a component. Labeling uses voxel adjacency and preserves the original
spacing, origin, direction, metadata, and ticket.

The output is signed int32 with background zero and consecutive component
IDs starting at one. The same inputs and settings produce the same IDs.
IDs can change when the input, selection, or connectivity changes. The
**Count** output can feed downstream logic. Extract a plane and connect
**Colorize segmentation labels** for a color preview with the selected
plane's original IDs available for measurements.

[Native labeling API](https://scikit-image.org/docs/0.26.x/api/skimage.measure.html#skimage.measure.label)
· [Compare 3D connectivity](<../examples/skimage tools/volume_connected_components/README.md>)

## Volume region measurements

**Measure volume regions** (`skimage.region_properties_volume`) measures
each 3D integer label ID. Use **Label connected volume components** upstream
to measure components of a binary volume. By default, IDs -1 and 0 are
excluded. An optional same-grid mask limits which voxels contribute. Disjoint
voxels with the same ID are measured together. The original label volume is
also passed through.

The measurement report contains the source grid and one row per label.
**Units** names the existing calibration and leaves physical values in that
calibration. XYZ box minima are inclusive and stops are exclusive voxel
indices. Physical box lengths follow the grid axes. **Centroid index** is a
continuous voxel coordinate. **Centroid physical** includes the source
spacing, origin, and direction. Volume uses cubic length units, and inertia
uses squared length units. The normalized inertia tensor is expressed in
physical XYZ axes. The report includes its principal values, equivalent
ellipsoid axis lengths, and the portion of the box occupied by the label.

Connect an optional scalar intensity volume to measure the minimum, maximum,
mean, median, and standard deviation in raw intensity units. Its grid must
match the label volume. **Same ticket** also compares known tickets.
**Physical grid** accepts aligned volumes from separate tickets.

[Native regionprops API](https://scikit-image.org/docs/0.26.x/api/skimage.measure.html#skimage.measure.regionprops)
· [Calibrated boxes example](<../examples/skimage tools/volume_region_measurements/README.md>)

## Mesh surface area from volume labels

**Extract mesh from volume label** (`skimage.mesh_from_volume_label`)
extracts one integer label with marching cubes at the midpoint between
foreground and background samples. An optional same-grid mask excludes
voxels before extraction. The output mesh is positioned using the source
spacing, origin, and direction. **Units** names the existing calibration
and **Frame** names its physical coordinates.

At a volume face, **Pad background** adds a background layer to include
a closing surface. **Open** uses only in-grid crossings. **Require
interior** withholds the mesh when the label touches a volume face.
The report records which policy was applied and whether the label touched
the boundary. The extracted area depends on the voxel grid, boundary
policy, and marching cubes triangulation.

**Measure mesh surface area** (`skimage.mesh_surface_area`) accepts that
mesh or another typed triangle mesh. It sums triangle areas in squared
mesh units, including for open surfaces. Use **Inspect triangle mesh
topology** where you also need to assess edges or qualify enclosed volume.

[Native mesh surface area API](https://scikit-image.org/docs/0.26.x/api/skimage.measure.html#skimage.measure.mesh_surface_area)
· [Calibrated label surfaces example](<../examples/skimage tools/volume_mesh_surface_area/README.md>)

## Region properties

**Region properties (scikit-image)** (`skimage.region_properties`) wraps the
standard **44-property 2D regionprops catalog**, including grayscale and
per-channel color intensity measurements. Supply an integer label plane, or
choose Binary mode to label nonzero pixels with 4- or 8-neighbor connectivity.
An existing label ID is one region, even when its pixels are disconnected.
Sparse, negative and large int32 IDs are retained without allocating arrays
indexed by the largest ID. By default -1 and 0 are ignored.

The standard selection includes 19 commonly used properties. Comprehensive
adds all numeric, moment and tensor properties plus slices. Coordinates and
image patches are separate opt-ins because they can be large. Custom selects
an explicit list from this catalog:

| Family | Properties |
| --- | --- |
| Identity and geometry | `label`, `num_pixels`, `area`, `area_bbox`, `area_convex`, `area_filled`, `bbox`, `slice`, `centroid`, `centroid_local`, `coords`, `coords_scaled` |
| Shape and topology | `axis_major_length`, `axis_minor_length`, `eccentricity`, `equivalent_diameter_area`, `euler_number`, `extent`, `feret_diameter_max`, `orientation`, `perimeter`, `perimeter_crofton`, `solidity` |
| Moments and tensors | `inertia_tensor`, `inertia_tensor_eigvals`, `moments`, `moments_central`, `moments_hu`, `moments_normalized` |
| Intensity and weighted measurements | `intensity_min`, `intensity_max`, `intensity_mean`, `intensity_median`, `intensity_std`, `centroid_weighted`, `centroid_weighted_local`, `moments_weighted`, `moments_weighted_central`, `moments_weighted_hu`, `moments_weighted_normalized` |
| Cropped arrays | `image`, `image_convex`, `image_filled`, `image_intensity` |

An optional intensity image must match the label dimensions and, by default,
their known coordinate frame and ticket. Pixel-grid alignment explicitly
permits separately exported aligned images. Intensity units and channel order
are retained; alpha is excluded unless enabled. No implicit 8-bit conversion
occurs. No intensity image means intensity-dependent properties are unavailable.

`spacing_yx` and `offset_yx` are forwarded to native regionprops. Raw properties
retain native row/column conventions and property-specific scaling: area scales
by both spacings, centroids use spacing and offset, while bbox/slice stay local
pixel indices. The units label describes these measurements; it does not fit a
calibration. Some native properties, including perimeters and Hu moments, do
not support unequal row/column spacing. Undefined weighted centroids and the
low-order undefined entries of normalized-moment arrays can be nonfinite.

By default such values become JSON `null`, with a reason per property. Finite
components of an otherwise partially undefined array remain available. Error
mode instead fails the block when any requested property is unavailable.
Inspect `measurements.rows` or each collection item's `properties` and
`unavailable` fields for the full results.

Ordinary collection geometry, centroids, sizes, perimeter, angle and Hu metrics
remain in image pixels for compatibility with existing collection tools and
overlays. Native numeric properties also appear as flat metrics prefixed with
`regionprops.`. Choose **Metric → custom** in Filter/Sort object collection and
enter, for example:

- `regionprops.euler_number` to select rings;
- `regionprops.eccentricity` to rank elongation;
- `regionprops.intensity_mean.1` for the second intensity channel;
- `regionprops.moments_hu.0` for the first native Hu moment.

This custom-metric path also works with numeric metrics supplied by user blocks.
Retained collections can feed **Mask from filtered labels** using the block's
labels output and the same mask/region scope. Bounds and centroid graphics are
drawable objects and obey graphics/profile settings; `preview_count=0` disables
them. Requested numeric results remain available in Lean mode.

Region measurement is bounded to 2.1M label pixels, 10,000 regions, 16.8M
accumulated bounding-box pixels, and at most 2M requested property values.
The configurable defaults are lower. Budget violations fail before publishing
a partial collection. This block measures 2D images, not volumetric labels.

[Native regionprops reference](https://scikit-image.org/docs/0.26.x/api/skimage.measure.html#skimage.measure.regionprops)
· [Runnable region example](<../examples/skimage tools/skimage_region_properties/README.md>)

## Multi-Otsu

**Multi-Otsu threshold** (`skimage.multi_otsu`) estimates ordered class cutoffs
from the selected pixels. Outputs include int32 labels, thresholds, per-class
counts, the histogram, a color preview, and a binary mask combining the
`selected_classes` list. Class zero is a real class; -1 denotes pixels outside
the mask/region. Remove 0 from Region properties' ignored-label list to measure
the darkest class. For native-example compatibility, equality to a cutoff goes
into the upper class (`numpy.digitize`, `right=False`).

Choose 2–8 classes and 8–1024 bins. Integer levels are exact when their range
fits the bin count; otherwise the bounded histogram uses bin centers in raw
intensity units, including for uint16 images. This avoids native integer
histograms silently ignoring the bin limit. A 2M candidate-partition guard
rejects expensive combinations before native execution; reduce bins when using
more classes. Too few occupied bins is an explicit error.

## Advanced global thresholds

**Advanced global threshold** (`skimage.global_threshold`) provides **Otsu, Yen,
Li, Isodata, Minimum, Triangle and Mean**. A mask/region restricts both the
learning samples and output pixels. Bright polarity selects `image > threshold`;
Dark selects `image <= threshold`. Outputs are a uint8 mask, a scalar cutoff and
statistics, including the histogram, all Isodata candidates and Li's iterations.

Li exposes tolerance, a mean/median/quantile/explicit starting estimate and an
iteration limit. Minimum exposes its histogram-smoothing iteration limit.
Isodata lets you choose the lowest, middle or highest valid candidate. Histogram
methods expose bin count; Mean and Li operate on raw samples. Triangle uses
floating-point samples so its bin count applies to integer input too.
Convergence failures, unsuitable histograms and nonfinite results produce block
errors without silently switching algorithms.

## Advanced local thresholds

**Advanced local threshold** (`skimage.local_threshold`) provides **Gaussian,
Mean, Median, Niblack and Sauvola** with an odd `[height, width]` neighborhood.
Outputs are a uint8 mask, a float64 threshold map in raw units, and statistics.
Neighborhoods use the entire source image; masks/regions restrict only output.
Outside scope, both mask and threshold map are zero.

Gaussian/Mean/Median expose border handling and constant border intensity.
Gaussian exposes per-axis sigma or automatic window-derived sigma. Niblack
and Sauvola use native reflect boundaries and expose `k`; Sauvola additionally
exposes its standard-deviation reference range. Use a range appropriate to
the image units, for example 128 for uint8 or 0.5 for normalized [0,1] data.
scikit-image Niblack subtracts `k * std`; OpenCV's Niblack sign convention differs.
Offset subtracts from the computed threshold for every method.

All threshold blocks retain uint16 and floating-point intensity units.
RGB/BGR(A) inputs use weighted luminance, excluding alpha, without rescaling.
Extract a channel or convert explicitly before thresholding HSV/Lab. All support
up to 2.1M pixels, a 16384-pixel axis and finite intensities within ±1e12.
Median additionally bounds pixel-window work to 100M. Arbitrary generic local
functions and regionprops extra-property Python callables belong in user blocks.

[Native threshold reference](https://scikit-image.org/docs/0.26.x/api/skimage.filters.html)
· [Runnable threshold example](<../examples/skimage tools/skimage_thresholding/README.md>)
