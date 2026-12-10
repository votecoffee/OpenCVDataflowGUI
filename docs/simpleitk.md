# SimpleITK medical images

Install the optional extra in the environment running the application:

```powershell
python -m pip install -e ".[simpleitk]"
```

The verified development environment uses **SimpleITK 2.5.7**, Python 3.14.3 and
OpenCV 5.0.0. Tools appear under the separate **SimpleITK** toolbox root, organized
as I/O, Converters, Metadata, Processing, Geometry, Segmentation and Measurements. Existing
**scikit-image** and **Simple Plugins** roots remain separate. Without SimpleITK,
the catalog and ordinary OpenCV tools remain usable; a medical execution explains
which extra to install.

## Initial tools

| Block ID | Purpose |
| --- | --- |
| `input.simpleitk` | Read a single 2D image or 3D volume using native medical I/O |
| `input.simpleitk_cases` | [Replay an ordered medical case set](#replay-paired-medical-volumes) with one ticket per row |
| `input.simpleitk_dicom_series` | Select and read a checked DICOM stack on its native physical grid |
| `input.simpleitk_frames` | [Select and replay spatial frames from a 4D medical time series](#read-medical-time-frames) |
| `input.simpleitk_tiles` | [Stream bounded volume tiles](#replay-medical-volume-tiles) from MetaImage, MRC or binary VTK |
| `output.simpleitk` | Exclusively create a new `.nii`, `.nii.gz`, `.mha` or `.nrrd` file |
| `sitk.to_opencv` | Extract a 2D scalar/color image or a selected physical volume slice; expose bridge metadata |
| `sitk.from_opencv` | Reconstruct a medical image using attached or explicitly wired bridge metadata |
| `sitk.read_metadata` | Expose geometry, pixel description and string tags as editable JSON data |
| `sitk.apply_metadata` | Merge/update/remove tags, optionally assign explicitly supplied geometry |
| `sitk.insert_slice` | Reinsert a processed full slice into its original 3D reference volume |
| `sitk.window` | Explicit raw-intensity window and chosen output sample type |
| `sitk.gaussian` | Recursive Gaussian smoothing with sigma in physical units |
| `sitk.resample` | Resample an image or label map onto a reference physical grid |
| `sitk.index_to_physical` | Map XY/XYZ voxel indices to points in the image's physical frame |
| `sitk.physical_to_index` | Locate physical points at continuous indices or nearest voxel centers |
| `sitk.map_points` | Transfer physical landmarks between grids using a saved registration |
| `sitk.review_plane` | Review an orthogonal or oblique plane through a 3D volume with a label overlay |
| `sitk.trim_tile` | [Remove the halo](#assemble-processed-medical-tiles) from a replayed medical tile |
| `sitk.assemble_tiles` | [Assemble complete tile cores](#assemble-processed-medical-tiles) on the original physical grid |
| `sitk.threshold` | Inclusive scalar binary threshold over 2D/3D data |
| `sitk.otsu` | Native Otsu with bins, output labels, midpoint option and optional physical mask |
| `sitk.multi_otsu` | Split intensity into multiple classes and report thresholds and class counts |
| `sitk.morphology` | Binary and grayscale erosion, dilation, opening and closing in voxel or physical units |
| `sitk.connected_components` | Label connected foreground and optionally sort or remove small objects |
| `sitk.region_grow` | Grow regions from voxel or physical seeds using threshold, neighborhood, or confidence criteria |
| `sitk.fast_marching` | Propagate a front through a speed image and return arrival times and a reached mask |
| `sitk.geodesic_contour` | Evolve a mask or signed level set toward edges in a 2D or 3D image |
| `sitk.label_select` | Keep or exclude exact label IDs and emit a binary mask |
| `sitk.apply_mask` | Apply a physical mask to scalar or vector images while preserving the source pixel type |
| `sitk.label_vote` | Fuse aligned label maps and expose agreement, disagreement and unresolved voxels |
| `sitk.label_compose` | Combine label maps and masks with explicit overlap and conflict policies |
| `sitk.n4_bias_correction` | Estimate a multiplicative intensity bias and correct it at the original resolution |
| `sitk.anisotropic_diffusion` | Smooth scalar images with gradient or curvature diffusion and spacing-aware steps |
| `sitk.bilateral` | Smooth by physical distance and intensity similarity |
| `sitk.median` | Replace intensities by a voxel or physical box median while preserving pixel type |
| `sitk.gradient` | Compute gradient magnitude and signed components, with optional Gaussian smoothing |
| `sitk.laplacian` | Compute the signed direct Laplacian or Laplacian of Gaussian |
| `sitk.register_translation` | Estimate a physical translation from fixed and moving intensity images |
| `sitk.register_rigid` | Estimate physical rotation and translation in 2D or 3D |
| `sitk.register_similarity` | Estimate uniform scale, rotation and translation in 2D or 3D |
| `sitk.register_affine` | Estimate nonuniform scale, shear, rotation and translation in 2D or 3D |
| `sitk.register_landmarks` | Fit an initial physical transform from corresponding points |
| `sitk.save_transform`, `sitk.load_transform` | Save and replay a fitted transform with its physical grids |
| `sitk.compose_transforms` | Combine ordered affine and B-spline records for one resampling pass |
| `sitk.register_bspline` | Fit local deformation and emit a displacement field and a replayable lattice |
| `sitk.displacement_quality` | Measure physical Jacobians and flag folds or excessive volume change |
| `sitk.invert_displacement` | Estimate reverse displacement and verify coverage and physical round-trip residuals |
| `sitk.label_overlap` | Selected-label Dice/Jaccard and counts on matching physical grids |
| `sitk.label_statistics` | Per-label physical size, centroid, principal axes, box, surface and intensity measurements |
| `sitk.label_boundaries` | Per-label overlap, physical size error and symmetric boundary distances |

See the generated [parameter reference](block-parameters.md) or
`opencv-dataflow-api describe sitk.to_opencv` for current controls, limits and enum
values. New tools use the normal block executor: tickets, outcomes, validation,
exceptions, timing, logging, nested graphs, previews for processing blocks and
saved JSON/XML all follow the shared contracts.

## Read a DICOM series

Set **Directory** on **Read DICOM series**. A folder with one series
can use a blank **Series UID**. When several series are found, the
source lists their UIDs in **Info** and waits for an explicit choice
before producing an image. Paste the desired Series Instance UID and
run again. You can also wire **Series uid** from the [pydicom inventory
block](pydicom-headers.md#inventory-a-dicom-directory) in the same folder.
A wired UID takes precedence over the parameter. Relative paths use the
project folder by default.

GDCM orders the single-frame files by their physical slice positions.
The reader checks the study, series and frame identities, sample
format, image orientation, in-plane spacing, and all slice origins.
The Z spacing comes from center-to-center positions. Duplicate planes,
mixed geometry, irregular spacing, and tilted or drifting origins
produce a validation error. **Position tolerance mm** controls physical
grid checks. The reader accepts 2–2,048 scalar slices on one regular
LPS grid, subject to the medical image allocation limits.
[SimpleITK series reader](https://simpleitk.org/doxygen/v2_5/html/classitk_1_1simple_1_1ImageSeriesReader.html)
· [DICOM Image Plane Module](https://dicom.nema.org/medical/dicom/2026c/output/chtml/part03/sect_C.7.6.2.html).

**Image** retains GDCM-decoded samples and carries the series identity
and source ticket. For formats with a modality rescale, the decoded
values reflect that rescale. **Slices** lists the physical origin and
selected header tags for each Z index. **Extra tags** adds public
fields by lowercase `group|element` key. Use **Review a medical volume
plane** for display windowing.
[Runnable paired DICOM series](<../examples/SimpleITK Tools/dicom_series/README.md>).
Use the [pydicom header inspector](pydicom-headers.md) to check an
individual instance's transfer syntax and selected frame geometry.

## Replay paired medical volumes

Add **SimpleITK → I/O → Replay medical cases** and choose a JSON manifest.
Each row needs `image` and can include `labels`, `reference` and
`reference_labels`. Use `.nii`, `.nii.gz`, `.mha` or `.nrrd` files.

```json
{
  "version": 1,
  "cases": [
    {"image": "data/scan_01.nii.gz", "labels": "data/labels_01.nii.gz"},
    {"image": "data/scan_02.nii.gz", "reference": "data/baseline.nii.gz", "ticket": "visit-02"}
  ]
}
```

The manifest path is project-relative by default, and relative image paths
are resolved from the manifest folder. **Save As** preserves the manifest
reference. The source checks that each label image contains scalar integers
on its paired image's physical grid. The reference image can have its own
grid. Use **Metadata sidecar → Require** to verify and restore bound metadata
on every supplied file.

**Run Once** advances one row, **Run All** replays the set from the beginning,
and **Continuous** loops. **Reset Flow State** reloads changes to the manifest.
By default, the image filename, including its extension, is the ticket.
An optional `ticket` in a row overrides that filename. The common timestamp,
fixed and external ticket modes remain available. The manifest can hold up to
4,096 rows and occupy up to 1 MiB.

All images in a row share one ticket. The **Info** output records the case
number, files and loaded image metadata. A missing or invalid member records a
failed case and its reason on **Info** and **Ticket** and withholds all medical
images for that row. Later rows can still run. A malformed manifest stops
acquisition before any row runs.

The [paired PROTEAS MRI example](<../examples/SimpleITK Tools/volume_replay/README.md>)
shows the case and reference label overlays and reports overlap for each ticket.
Use `opencv-dataflow-api run <project> --all-images --report <new-file.json>`
to capture per-case results. For sets over 1,000 rows, set `--max-runs` at
least as high as the number of rows.

## Read medical time frames

Add **SimpleITK → I/O → Read medical time frames** and select a native
4D XYZT image. **First frame** and the filename ticket use zero-based
indices in the selected file. **Frame count** defaults to one. Use zero
to continue through the last frame and **Frame stride** to skip frames.
**Run All** reads the selected range from the beginning.

The source supports uncompressed inline `.mha` and single-file NIfTI
`.nii/.nii.gz`. **Require streaming** accepts only files the native reader
can stream. **Stream or bounded** can also use a full-source decode to
extract a NIfTI frame. **Maximum decode MiB** limits decoded sample bytes
for each read, and **Maximum replay MiB** limits the sum per traversal.
With full-source decoding, that sum counts a full source for every
selected frame. Runtime copies, previews and native overhead have
separate memory costs. [SimpleITK ImageFileReader](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1ImageFileReader.html).

Each output is a 3D native volume with the original spatial geometry and
pixel component count. **Info** and the image's `medical_time` payload
carry the source XYZT geometry, actual source-frame index and time
coordinate. For MetaImage, choose **Metaimage time unit** to label the
source time coordinates. For NIfTI, SimpleITK normalizes declared seconds,
milliseconds and microseconds to seconds. Undeclared time units remain
unspecified. Frequency axes and 4D transforms that couple time with
XYZ are rejected.

The [OpenNeuro BOLD example](<../examples/SimpleITK Tools/fmri_time_frames/README.md>)
uses real fMRI to replay two frames from a four-frame excerpt.

## Replay medical volume tiles

Add **SimpleITK → I/O → Replay medical volume tiles**. The block checks
the file header and the complete tile plan before reading any tile pixels.

| Format | Supported layout |
| --- | --- |
| MetaImage `.mha` | Uncompressed binary 3D with an inline pixel payload. Uses native SimpleITK streaming. |
| MRC `.mrc/.rec/.map` | Orthogonal 3D volume in XYZ axis order, with zero grid start and finite header origin and spacing. Supports signed 16-bit, unsigned 16-bit and 32-bit floating-point samples in either byte order. |
| Legacy VTK `.vtk` | Binary `STRUCTURED_POINTS` with explicit origin and spacing and a `POINT_DATA` scalar array of one to four components. |

MRC and VTK use checked binary row reads and create a SimpleITK image
from the requested tile. MRC retains coordinates in ångströms. VTK uses
the numeric coordinates in the header with unspecified units.
[MRC format](https://www.ccpem.ac.uk/mrc-format/mrc2014/) ·
[VTK legacy format](https://docs.vtk.org/en/latest/vtk_file_formats/vtk_legacy_file_format.html) ·
[SimpleITK ImageFileReader](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1ImageFileReader.html).

Set **Tile size XYZ** to the core size in voxels. Set **Halo XYZ** to the
number of extra voxels to read on each side. Core and halo bounds clip to
the source volume. Each activation produces one tile, with X advancing
fastest, then Y, then Z. **Run All** replays the grid from the beginning.
**Continuous** loops and **Reset Flow State** reopens the source. The
default ticket is the filename followed by `#tile=` and a one-based index.
If the source file changes during replay, reset before running it again.

The native **Image** output contains the tile plus halo. Its spacing,
direction, scalar or vector type and physical origin come from the source
grid. **Info** reports the source grid, zero-based XYZ core and read bounds,
the core offset inside the output, and decoded byte counts. The same
document travels in the image's `medical_tile` payload. Use the core bounds
when counting or assembling results so overlapping halo voxels contribute
only once.

**Maximum tiles** caps the work count. **Maximum tile MiB** caps each
expanded tile's decoded samples. **Maximum replay MiB** caps the sum of
decoded samples for one traversal, including overlapping reads. These
budgets measure sample bytes. Application previews, runtime copies and
native overhead contribute separately to process memory.
The [tiled PROTEAS MRI example](<../examples/SimpleITK Tools/tiled_mri/README.md>)
replays eight tiles from MetaImage. The [cryo-EM example](<../examples/SimpleITK Tools/cryo_em_tiles/README.md>)
replays and assembles the same public density crop from MRC and VTK.

## Assemble processed medical tiles

Connect **Replay medical volume tiles** through any same-grid medical
processing to **Trim medical tile halo**, then **Assemble medical tile cores**
under **SimpleITK → Geometry**. The processing block needs to preserve the
tile's size, spacing, origin and direction and pass along its `medical_tile`
payload. A filter may change pixel type if every core uses the same output
type and component count. Choose a halo that covers the operation's
neighborhood for the results you intend to compare.

The trim tool crops each core in physical coordinates. The assembler checks
the incoming geometry, tile number and bounds against the replay grid.
It tracks one traversal at a time and accepts its cores in any order.
**Info** shows coverage as tiles arrive and records when a new traversal
replaces an incomplete one. Duplicate and retired-traversal cores are rejected.
No volume is emitted until every core arrives. The final volume has its own
ticket. A failed status on any accepted core carries forward to that volume.

**Maximum workspace MiB** caps the estimated sample bytes of the retained
cores, assembly array and native output. Ordinary native image size limits
also apply to the finished volume. Previews and runtime copies have separate
memory costs.
The [tiled MRI threshold example](<../examples/SimpleITK Tools/tiled_mri/README.md#assemble-a-threshold-volume>)
shows the volume only after all eight cores have arrived.

## Preview native outputs

Blocks with a medical image output show a preview in Debug and Balanced. A 2D
image shows its plane. A volume shows its middle Z index in the native axis
order. Vector images show their first component. The display scales finite
samples to 8-bit grayscale and bounds large planes for review. The medical
connector still carries the original samples, spacing, origin and direction.
Use **SimpleITK to OpenCV** to choose a different slice, select a component or
wire an ordinary OpenCV image. Use **Write medical image** to save native data.
[Try the real MRI example](<../examples/SimpleITK Tools/mri_processing/README.md>).

## Save and restore bound medical metadata

Enable **Metadata sidecar** on **Write medical image** to save a
`<image filename>.sitk.json` receipt alongside a new single-file
NIfTI, MetaImage or NRRD image. The sidecar contains the complete
native image geometry and string tags, the encoded file's byte count
and SHA-256, and a revision covering the receipt contents. Paired
writes store string tags in the sidecar. The image file carries the
pixel samples and the geometry supported by the selected codec.

Set **Metadata sidecar** to **Require** on **Read medical image**.
The reader verifies a private snapshot of the encoded bytes, checks
the decoded sample layout and restores the geometry and tags from the
receipt. Keep the two files together. A missing image or sidecar, or a
mismatched fingerprint, produces a validation error before the reader
emits an image. The default **Ignore** mode uses the native file header.

The writer publishes the sidecar first and the image last and
preserves existing files. If publication stops between the two
steps, repeat the identical write to complete the pair. A retry
requires the same encoded image bytes and metadata. A conflicting
receipt must be reviewed or saved under a new filename.
[Example with native and verified reads](<../examples/SimpleITK Tools/metadata_sidecar/README.md>).

## Split a medical image into intensity classes

**Medical Multi-Otsu threshold** (`sitk.multi_otsu`) fits multiple cuts to a
scalar 2D or 3D image. Two thresholds yield three classes. The output is
a UInt8 label image on the input grid. Labels increase from **Label offset**
as intensity rises. A sample exactly at a cut belongs to the lower class.

Connect a same-grid integer **Mask** to fit the thresholds on its nonzero
samples. With **Mask output** enabled, excluded samples are assigned label
zero and class IDs start at one or higher. Turn it off to apply the fitted
thresholds across the whole image. **Same ticket** compares known tickets
on both inputs. Use **Physical grid** for a fixed mask reused across tickets.

Set **Bins** for histogram resolution and **Threshold count** for the number
of cuts. **Return bin midpoint** changes both the reported cut and the
label assignment to use bin centers. **Valley emphasis** favors cuts through
lower-frequency histogram bins. The block rejects combinations with more than
20 million candidate partitions. **Thresholds** reports the cuts in source
units. **Info** gives fitted and classified sample counts and a count for
each class, including empty classes.
[SimpleITK Multi-Otsu](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1OtsuMultipleThresholdsImageFilter.html)
· [MRI intensity classes example](<../examples/SimpleITK Tools/multi_otsu/README.md>).

## Select labels and create a mask

Connect a scalar integer 2D or 3D segmentation to **Labels** on **Select
medical labels** (`sitk.label_select`). Enter the IDs to keep in
**Label IDs**, or choose **Exclude** to keep the other foreground IDs.
An empty list keeps all foreground. **Background label** must fit the
input pixel type and is always omitted from the selection.

The **Image** output preserves the input pixel type and retained IDs.
Removed samples take the configured background value. The UInt8 **Mask**
output uses one for each retained sample and zero elsewhere. Both keep the
label image's grid, tags, and ticket. To restrict the selection, wire a
same-grid integer **Mask** with nonzero values in the eligible region.
**Same ticket** also checks known tickets. **Physical grid** allows a fixed
mask to be reused across tickets.

**Count** reports the retained sample count. **Info** lists the number of
eligible samples for each requested ID and identifies absent IDs. Enable
**Require all labels** to mark a result failed when a requested ID is absent.
The tool still produces the partial selection and mask for review.
[MRI label selection example](<../examples/SimpleITK Tools/label_selection/README.md>).

## Apply a mask to medical image samples

Connect scalar or vector 2D or 3D medical data to **Image** and a same-grid
scalar integer segmentation to **Mask** on **Apply medical mask**
(`sitk.apply_mask`). **Mask rule** keeps samples at nonzero mask voxels by
default. Choose **Zero** to invert that selection, or **Equals** or
**Not equals** to use an exact **Mask value**. Both inputs must share the
physical voxel grid. **Same ticket** also checks known tickets. **Physical
grid** allows a fixed mask to be reused across tickets.

The **Image** output keeps the source pixel type, components, spatial grid,
tags and ticket. Retained values pass through unchanged. Use **Outside values**
to fill the rest with one value for every component or a value for each
component. For integer images, fill values must be whole and fit the pixel
type. **Mask** returns the actual selection as a 0/1 UInt8 image. **Count**
and **Info** report how many samples were retained and replaced.
[MRI masking example](<../examples/SimpleITK Tools/apply_mask/README.md>).

## Fuse medical labels by voting

Connect two to five scalar integer label maps to **Vote on medical labels**
(`sitk.label_vote`). The maps must share the exact physical grid and use
the same meaning for each label ID. Every voxel casts one vote, including
background. The first map defines the output pixel type and source ticket.
Mixed integer types are accepted when their values fit the first map's type.
**Same ticket** compares known tickets, and **Physical grid** allows fixed
references or separately ticketed maps on that grid.

**Plurality** accepts the leading label. On ties, use **Undecided** or
choose **Input order** to take the first of the tied labels in connector
order. **Majority** requires more than half of the votes. The block writes
**Undecided label** wherever the selected rule gives no winner.

**Agreement** is the fraction of maps supporting the leading label,
even if that label falls short of a majority. **Disagreement** marks voxels
where any maps differ. **Unresolved** marks voxels where the rule could not
choose a winner, including when the undecided value is also a normal label.
The maps are useful for local review and **Info** reports whole-image counts.
[SimpleITK label voting reference](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1LabelVotingImageFilter.html)
· [MRI label fusion example](<../examples/SimpleITK Tools/label_voting/README.md>).

## Compose medical label maps and masks

Connect two to five scalar integer maps to **Compose medical labels**
(`sitk.label_compose`). They must share the exact physical grid and
**Background label**. Background contributes no label. The first map
defines the output pixel type and ticket. **Same ticket** also compares
known tickets. **Physical grid** allows separately ticketed inputs on the
same grid.

The default preserves foreground IDs. When combining masks, use
**Foreground labels** to assign an ID to every foreground voxel on a
specific port. For example, `{"labels": 1, "labels_b": 2}` turns two binary
masks into distinct regions. Assigned IDs and retained IDs must fit
the first map's pixel type.

**Overlap** marks voxels where at least two inputs contribute foreground.
**Conflict** marks the subset where the contributed IDs differ. **Fail**
clears contested voxels to background and marks the result failed. The
partial image and conflict map remain available for review. **Background**
clears contested voxels and reports success. **First input** and **Last
input** resolve conflicts by connector order. **Conflict count** and
**Info** report the conflicts even when the policy chooses a label.
[MRI label composition example](<../examples/SimpleITK Tools/label_composition/README.md>).

## Correct slowly varying intensity bias

Connect a scalar 2D or 3D image to **Medical N4 bias correction**
(`sitk.n4_bias_correction`). The fit uses positive samples. It can use all
positive samples, select Otsu foreground, or use a wired same-grid integer
mask. On a wired mask, select nonzero voxels or one exact **Mask value**.
**Same ticket** compares known tickets and **Physical grid** permits reusing
a registered mask across tickets.

**Shrink XYZ** sets the fitting grid and accepts one shared factor or one
per axis. **Iterations per level** sets the native fitting schedule.
**Convergence threshold** can advance a level before its iteration limit.
Set the initial control points and spline order to control the spatial
variation of the field. The histogram bins, field FWHM and Wiener noise
controls pass to the native N4 filter. The fit requires varying positive
samples after shrink. It is bounded by the fit-grid size, iteration budget
and refined control lattice.

The **Bias** output is the estimated multiplicative field on the original
grid. The **Image** output divides the original Float32 intensities by
the bias field, including voxels outside the fitting mask. **Fit mask**
shows the eligible region at original resolution. **Info** reports the
number of fitted voxels, gain range, iterations and whether each level met
the convergence threshold.
[SimpleITK N4 reference workflow](https://simpleitk.readthedocs.io/en/v2.5.7/link_N4BiasFieldCorrection_docs.html)
· [MRI bias-correction example](<../examples/SimpleITK Tools/n4_bias_correction/README.md>).

## Smooth medical images with anisotropic diffusion

**Medical anisotropic diffusion** (`sitk.anisotropic_diffusion`) smooths
a scalar 2D image or 3D volume. **Gradient** uses gradient-dependent
diffusion and **Curvature** uses curvature-driven diffusion. Set the number
of **Iterations**, the **Conductance**, and the interval between conductance
scale updates.

**Physical** spacing uses the native grid for filtering. **Voxel** spacing
uses unit spacing during filtering. Both modes return to the source geometry.
The automatic time step uses the smallest working spacing divided by
`2^(dimension + 1)`. For curvature, the unit-grid limit also applies.
The explicit step must be positive and at most the resulting limit.
**Info** gives the working spacing, step and limit for each result.

The output uses Float32 for small integer and Float32 inputs, and Float64
for Float64 and integer inputs of at least 32 bits. A wired same-grid
**Output mask** copies filtered values only to its nonzero voxels. The
filter still uses the whole image, so neighbors outside the mask can
influence values inside it.
[Gradient diffusion](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1GradientAnisotropicDiffusionImageFilter.html)
· [Curvature diffusion](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1CurvatureAnisotropicDiffusionImageFilter.html)
· [MRI smoothing example](<../examples/SimpleITK Tools/anisotropic_diffusion/README.md>).

## Apply bilateral or median smoothing

**Medical bilateral smoothing** (`sitk.bilateral`) weights each neighbor
by physical distance and by intensity difference. **Domain sigma** uses
the image spacing units. **Range sigma** uses the source intensity units.
**Range Gaussian samples** controls resolution of the native lookup table.
Use the source pixel type to keep the native output type, or choose Float32
or Float64 to keep fractional results.

**Medical median smoothing** (`sitk.median`) uses a rectangular
neighborhood and preserves the source pixel type, including exact integer
samples. Set one radius or one per native axis. In **Physical** mode,
each radius is divided by the corresponding spacing and rounded down.
In **Voxel** mode, specify whole radii. A zero radius uses just the
center coordinate along that axis.

Both tools operate on scalar 2D or 3D data and preserve the input grid.
**Info** gives the effective voxel radius on each axis. A same-grid
integer **Output mask** limits where filtered values are written.
Neighbors outside the mask still contribute to the filter result.
[SimpleITK bilateral](https://simpleitk.org/doxygen/v2_5/html/classitk_1_1simple_1_1BilateralImageFilter.html)
· [SimpleITK median](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1MedianImageFilter.html)
· [MRI comparison](<../examples/SimpleITK Tools/bilateral_median/README.md>).

## Measure medical image derivatives

**Medical gradient** (`sitk.gradient`) returns the Float32 gradient
magnitude on **Image** and signed XYZ components on **Gradient**. In 2D
the vector has two components. Choose **Physical** for the component frame
to rotate components by the image direction, or **Image axes** to keep
the components along each image axis.

**Medical Laplacian** (`sitk.laplacian`) returns a signed response. Use
**Finite difference** for direct derivatives or **Gaussian** for native
recursive Gaussian derivatives. Gaussian mode on the Laplacian block is
Laplacian of Gaussian (LoG). **Sigma** uses the selected spacing units and
**Normalize across scale** enables native scale normalization. Gaussian
derivatives need at least four samples along each axis.

In both blocks, **Physical** spacing scales derivatives by the image
spacing. **Voxel** treats every axis as unit spacing. Outputs preserve the
source grid in either mode. A same-grid integer **Output mask** zeros
the responses outside its nonzero region after the full image is filtered.
[SimpleITK gradient](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1GradientImageFilter.html)
· [SimpleITK Gaussian gradient](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1GradientRecursiveGaussianImageFilter.html)
· [SimpleITK LoG](https://simpleitk.org/doxygen/v2_5/html/classitk_1_1simple_1_1LaplacianRecursiveGaussianImageFilter.html)
· [MRI derivative example](<../examples/SimpleITK Tools/image_derivatives/README.md>).

## Register medical images with a translation

Connect a reference to **Fixed** and the image to align to **Moving** on
**Register medical translation** (`sitk.register_translation`). The inputs
can use different origins and spacings in the same physical coordinate
system. **Geometry centers** gives a starting translation between their
grid centers. Choose **Explicit offset** to start from a known physical
XY or XYZ displacement.

Choose mean squares, correlation or Mattes mutual information for the
metric. **Fixed mask** and **Moving mask** restrict the metric on their
respective exact grids. The fixed and moving images can have separate
tickets. In **Same ticket** mode each mask is checked against its own
image's known ticket. **All** samples the fixed voxel centers. **Regular**
and **Random** use the configured fraction and seed.

Use the iteration, step, relaxation and gradient controls to configure
the native regular-step optimizer. **Info** reports the native stop
reason, metric and number of valid metric points. The aligned **Image**
uses the fixed grid and the moving ticket. The matrix on **Transform**
maps fixed physical points to moving physical points. Wire it directly to
**Transform** on **Resample medical image to reference** and select nearest
interpolation when resampling labels.
[SimpleITK registration overview](https://simpleitk.readthedocs.io/en/latest/registrationOverview.html)
· [Known-shift MRI example](<../examples/SimpleITK Tools/translation_registration/README.md>).

## Register medical images with a rigid transform

**Register medical rigid transform** (`sitk.register_rigid`) uses the same
ports, masks, metrics and optimizer controls as translation registration.
It estimates a 2D rotation or three 3D Euler angles together with a
translation. **Center xyz** sets the physical pivot and defaults to the
fixed grid center. **Initial rotation degrees** takes one angle in 2D
or three angles about X, Y and Z in 3D. **Rotation order** controls the
sequence in 3D, with the choices X then Y then Z or Y then X then Z.

**Geometry centers** translates the rotated fixed grid center to the
moving grid center. In **Explicit offset** mode, **Initial offset xyz**
sets the starting translation at the pivot. **Info** reports fitted
angles, pivot and translation at the pivot. **Offset xyz** is the last
column of the homogeneous matrix and gives the mapped position of the
physical origin. **Transform** maps fixed physical points to moving
physical points and can drive a second resampler for labels. Check
alignment visually and measure label overlap when a reference is available.
[Known-motion MRI example](<../examples/SimpleITK Tools/rigid_registration/README.md>).

## Register medical images with a similarity transform

**Register medical similarity transform** (`sitk.register_similarity`)
adds positive uniform scaling to the rigid fit. The **Initial scale**
is the starting ratio of lengths in moving space to lengths in fixed
space. It defaults to 1.0. Use it with **Initial rotation degrees** when
you have an approximate alignment. **Geometry centers** aligns the
centers after applying the starting rotation and scale about the pivot.

**Info** reports the fitted scale and angles. **Transform** contains
both rotation and scale in its linear part and maps fixed physical
points to moving physical points. Use the matrix directly with **Resample
medical image to reference** for other images or labels on the moving
grid.
[SimpleITK 2D similarity transform](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1Similarity2DTransform.html)
· [SimpleITK 3D similarity transform](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1Similarity3DTransform.html)
· [Known-scale MRI example](<../examples/SimpleITK Tools/similarity_registration/README.md>).

## Register medical images with an affine transform

**Register medical affine transform** (`sitk.register_affine`) fits a
full linear transform and translation in physical coordinates. It accepts
the same fixed and moving images and masks as the other registration
blocks. Start with geometry centers, an explicit offset, or a known
fixed-to-moving homogeneous matrix. The matrix can be entered in
**Initial transform** or connected from an upstream **Transform**
output. A connected matrix takes priority. With **Same ticket** selected,
the incoming matrix and moving image must match when both carry tickets.

**Center xyz** sets the optimizer pivot and defaults to the fixed physical
grid center. A supplied matrix represents the same starting mapping for
any pivot. **Info** includes that starting matrix, the fitted determinant
and principal stretches, and the metric and optimizer stop condition.
Wire the fitted **Transform** directly to **Resample medical image to
reference** for a separate image or label map on the moving grid.
[SimpleITK affine transform](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1AffineTransform.html)
· [Known-affine MRI example](<../examples/SimpleITK Tools/affine_registration/README.md>).

## Register medical images from coarse to fine

Translation, rigid, similarity and affine registration share a pyramid
schedule. Set **Shrink factors** in coarse-to-fine order, such as
`[4, 2, 1]`, and supply one **Smoothing sigma** per level, such as
`[2, 1, 0]`. The sigma units can be physical units or voxels. A zero
skips smoothing. Include a shrink factor of 1 to evaluate the metric at
full size in the final level. Projects with the default schedule use
one level at full resolution without smoothing.

**Iterations** limits optimizer updates per level. With **Regular** or
**Random** sampling, **Sampling fractions per level** can override the
common fraction. **All** uses the entire level grid before masking.
The block checks the coarsest grid size and the combined work across
levels. The fitted transform always resamples the original moving
intensities onto the full fixed grid.

**Info → Levels** records each level's grid, sampling fraction, iteration
count, metric values, valid points and stop condition. Compare metric
values within the same level because smoothing, voxel sampling and
overlap can change between levels.

During a Debug or Balanced run, select the registration block and open
**Results → Block diagnostics** to follow each level and periodic
optimizer updates. The same events appear in the activity timelines
and headless run reports as `registration_progress`. Lean keeps the
`registration_cancelled` warning and skips routine progress.

Use **Stop** on the toolbar to cancel. The block requests a native stop
at the next optimizer callback or aborts resampling at its next progress
callback. The native call can still prepare later pyramid levels before
returning. A cancelled invocation leaves the transform, offset, aligned
image and Info outputs empty so downstream blocks receive no partial fit.
[SimpleITK registration overview](https://simpleitk.readthedocs.io/en/latest/registrationOverview.html)
· [Coarse-to-fine MRI example](<../examples/SimpleITK Tools/multiresolution_registration/README.md>).

## Run registration in an isolated worker

On a translation, rigid, similarity, or affine registration block, set
**Execution mode** to **Isolated**. The worker performs the fit and
final resampling. **Worker timeout seconds** sets the wall-clock budget,
including startup and transfer. **Worker threads** caps the native worker
threads. On Windows, **Worker memory MiB** sets a job-wide memory limit.
Saved projects default to **In process**.

**Stop** or a timeout terminates the owned worker even during native
pyramid preparation. The block publishes output only after a successful
worker exit and result validation. Debug and Balanced relay progress to
Block diagnostics. **Info** records the execution mode and the worker thread
limit. The worker transfers voxel data, physical geometry,
and relevant ticket identities through temporary files and removes the
files on return.

## Save and replay a medical transform

Expose **Transform record** on a registration block and connect it to
**Save medical transform record**. It writes a new JSON file containing
the fixed-to-moving matrix or B-spline lattice, both physical grids, the fit settings and
diagnostics, and the backend version. Intensity registration also records
interpolation, output type and background fill. The file stores the fit
and its settings without embedding image voxels or image header tags.

Open the asset with **Load medical transform record** and connect its
**Record** output to **Transform** on **Resample medical image to
reference**. The resampler checks that the reference and moving grids
match the saved grids. Choose **Resampling settings → Record** to replay
the saved intensity settings. For label maps, keep **Block** settings
and choose **Nearest** with the label sample type.

The loader checks the record's content revision. **Expected SHA256**
also pins the exact file bytes. **Save As** copies project-contained
relative records with the project. Use the `.transform.json` suffix
to preserve LF line endings for tracked records in this repository.
The loader's bare **Transform** output is available for affine records
and stages that handle grid compatibility separately.
[Saved-transform MRI example](<../examples/SimpleITK Tools/saved_transform_replay/README.md>).

## Compose medical transforms for one resampling pass

Connect two **Transform record** or **Record** outputs to **Compose
medical transforms**. **First** maps a point from the final reference
grid to an intermediate space. **Second** maps it from that intermediate
space toward the source image. The first moving grid must match the
second fixed grid exactly, including size, origin, spacing and direction.

Connect the composite **Record** to **Transform** on **Resample medical
image to reference**, or save and reload it using the record blocks.
Resample the original source in one pass to avoid sampling each
intermediate image. **Record** settings use the final stage's intensity
sampling options. For discrete labels, choose **Block** settings and
**Nearest**.

A record can contain up to eight affine or B-spline stages in point
traversal order. Composing existing chains flattens their stages. The
JSON preserves each stage's revision and binds the overall record to the
first and last grids. Save and load accept up to 2 MiB per file.
[SimpleITK composite transform](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1CompositeTransform.html)
· [Saved composite MRI example](<../examples/SimpleITK Tools/composite_transform/README.md>).

## Register local medical deformation with B-splines

Connect fixed and moving intensities to **Register medical B-spline
deformation**. It accepts the same metric masks, intensity pyramid and
worker controls as the linear registration blocks. **Mesh size xyz**
sets the number of spline intervals along each image axis. Its default
is two per axis. **Spline order** controls the deformation basis, and
**Interpolation** controls intensity sampling. The control mesh stays
fixed as the optimizer moves through the intensity pyramid.

**Displacement** contains one physical X/Y or X/Y/Z vector at every
fixed-grid voxel. Adding the vector to a fixed physical point gives the
moving-image point to sample. Wire this output to **Displacement** on
**Resample medical image to reference** and select **Nearest** for
labels. The resampler checks the exact reference grid and, for fields
carrying fit metadata, the moving grid. Standalone vector fields also
need floating samples and the expected component count.

**Transform record** preserves the fitted spline order, coefficient
lattice and exact physical grids for replay or composition.

The block supports up to 2 million voxels per image and 4,096 control
coefficients, subject to the sample-iteration budget. **Info** reports
the fitted mesh, per-level metric, and displacement magnitudes.
[SimpleITK transform-to-displacement filter](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1TransformToDisplacementFieldFilter.html)
· [B-spline MRI example](<../examples/SimpleITK Tools/bspline_registration/README.md>).

## Measure displacement Jacobian and quality

Connect a physical vector field to **Measure displacement Jacobian and
quality**. **Jacobian** gives the local area ratio in 2D or volume
ratio in 3D for the mapping defined by that field. A value of 1 preserves
local size. Positive values below 1 indicate compression and values
above 1 indicate expansion. The calculation uses the field's spacing
and direction, with one-sided differences at image boundaries.

**Fold mask** marks included voxels whose determinant is zero or
negative. **Range mask** separately marks positive determinants outside
the enabled limits. An optional co-registered integer **Mask** limits
the counts, fractions and judgments. The determinant map still covers
the full field grid. Set the allowed fractions to control the block's
pass/fail decision. **Info** includes the counts, limits and percentiles.
[SimpleITK Jacobian determinant filter](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1DisplacementFieldJacobianDeterminantFilter.html)
· [MRI deformation diagnostics example](<../examples/SimpleITK Tools/jacobian_diagnostics/README.md>).

## Invert a medical displacement field

Connect a forward physical field to **Invert medical displacement
field**. The inverse maps moving points back to the original fixed
space. Connect the moving image to **Reference** to choose its grid.
Without that connector, the block uses the moving grid carried by
registration output or the original field grid for a standalone field.

The block rejects forward fields with nonpositive Jacobians. It
iteratively estimates a preimage within the measured forward grid for
each target voxel and checks the physical forward round-trip error.
**Tolerance** sets the maximum accepted residual. **Relaxation**
damps each update. **Valid mask** and **Residual** show coverage and
the last measured error on the inverse grid.

By default, every target voxel must pass the tolerance for the inverse
field to be emitted. Lower **Minimum valid fraction** to allow partial
coverage. Invalid vectors in a partial result are zero, and **Valid
mask** identifies the voxels to use. Connect an accepted inverse to
**Displacement** on the resampler, with the original moving grid as
the reference and an image from the original fixed grid as the source.
[Inverse MRI example](<../examples/SimpleITK Tools/inverse_displacement/README.md>).

## Initialize registration from paired landmarks

**Initialize medical registration from landmarks** (`sitk.register_landmarks`)
fits a fixed-to-moving matrix from ordered pairs. Connect the reference
and moving images and supply the same features in the same order. Enter
physical XY or XYZ rows in the parameters or wire them to each points
port. For voxel indices, use **Voxel index to physical point** with each
image first. The initializer checks the frame of each coordinate
document and, in **Same ticket** mode, compares each points ticket
with its associated image when both tickets are known.

**Translation** needs one included pair. **Rigid** and **Similarity**
need two distinct pairs in 2D or three noncollinear pairs in 3D.
**Affine** needs three noncollinear pairs in 2D or four noncoplanar
pairs in 3D. Spread landmarks across the region you want to align.
**Weights** are optional and default to equal weight. A zero excludes
that pair from the fit. **Residuals** reports the distance error for
every pair, and **Info** reports the weighted RMS and largest included
error in physical units.

Wire **Transform** to **Initial transform** on **Register medical
affine transform** for intensity refinement. It also connects directly
to **Transform** on **Resample medical image to reference**.
[Landmark-initialized MRI example](<../examples/SimpleITK Tools/landmark_registration/README.md>).

## Resample an image onto a reference grid

Connect the image to sample to **Image** and the target grid image to
**Reference** on **Resample medical image to reference** (`sitk.resample`).
Both must be 2D or both 3D. The output takes the reference size, origin,
spacing and direction. Its samples and component count come from the moving
image. The reference pixels are unused.

- Leave **Output to input** empty to sample at the same physical coordinates.
  For a known affine, enter a row-major nested 3×3 (2D) or 4×4 (3D) homogeneous
  matrix that maps each reference physical point to a point in the moving
  image. The last row is `[0, 0, 1]` or `[0, 0, 0, 1]`. A wired **Transform**
  supplies the same matrix format and overrides the saved matrix.
- Choose **nearest** and **source** for labels. Choose **linear** or cubic
  **bspline** for intensities. Use **float32** or **float64** to retain
  fractional interpolated values. Integer outputs use SimpleITK's native
  casting. For 64-bit integer outputs the supported exact sample range is
  ±2^53 because SimpleITK uses double precision when resampling.
- Choose **constant** to fill coordinates outside the moving image, or
  **nearest_edge** to use its nearest sample. The constant must be
  representable in the selected output sample type.

The output keeps the moving image's ticket and drops old pixel-grid mappings.
Read native tags upstream if you need them separately. The result has the new
physical geometry and a fresh image identity. **Info** records that grid,
the interpolation and the effective affine. Use identity only when the
images already share a physical coordinate system and unit convention.
[SimpleITK resampling API](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1ResampleImageFilter.html)
· [Runnable MRI label example](<../examples/SimpleITK Tools/reference_resampling/README.md>).

## Convert between voxel indices and physical points

Connect a native medical image as **Image** to **Voxel index to physical
point** (`sitk.index_to_physical`) or **Physical point to voxel index**
(`sitk.physical_to_index`). Set **Rows** to a list of `[x, y]` or
`[x, y, z]` rows matching the image dimension. A wired **Coordinates** input
overrides **Rows** and can carry the same array or a coordinate document from
the other block. Raw rows use the reference image's frame. Each conversion
uses the image's origin, spacing and direction. Integer indices identify
voxel centers. Outputs carry the reference image's ticket.

For physical-to-index conversion, choose **continuous** for subvoxel results
or **nearest** for integer indices. Halfway ties round toward the larger
index. **Inside** and **Inside count** describe the continuous image
footprint, from `-0.5` inclusive to `size - 0.5` exclusive along each axis.
Outside coordinates remain available for review and keep their actual
values. Enable **Fail if outside** to flag any outside point as an inspection
failure. A batch accepts up to 4,096 points.

**Coordinates** returns a JSON document with model
`simpleitk_coordinates_v1`, `space` (`index` or `physical`), `frame_id`
and `points_xyz`. Index documents also carry the native `grid` and
`index_mode`. The receiving block checks the coordinate space and frame.
Index documents also require an exact grid match. Leave **Frame ID** blank
when both blocks read the same image instance. To transfer physical points
between different grids, give both blocks the same explicit frame name after
confirming that the grids share physical axes, origin convention and units.
The name is a frame assertion. Alignment between different physical frames
requires a separate transform.
[SimpleITK coordinate methods](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1Image.html)
· [Runnable MRI coordinate example](<../examples/SimpleITK Tools/physical_coordinates/README.md>).

## Map physical landmarks through a saved transform

Connect the **Fixed** and **Moving** images and the saved **Record** to
**Map medical physical points**. Both images must match the exact grids
stored by the fit. **Fixed to moving** applies the same physical point
mapping as the image resampler. It accepts affine, B-spline and composite
records. **Moving to fixed** uses the inverse of an affine or affine-only
chain.

Wire **Points** from **Voxel index to physical point**, or enter
physical **Rows** for the selected source. A coordinate document must
use the source frame. A named frame is an assertion about the connected
images, so give each side of a registration its own name when they
represent different frames. The output names the destination frame
and carries the destination image's ticket. The default checks a wired
point packet's ticket against its source when both are present. Choose
**Physical grid** when applying an independently captured landmark set.

**Inside** checks each point against both image footprints. The default
flags an outside point as a failed inspection while still reporting
its coordinates. Connect mapped **Points** to a plane reviewing the
destination, and match its **Frame ID** to the document.
[SimpleITK point transforms](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1Transform.html)
· [Saved MRI landmark example](<../examples/SimpleITK Tools/composite_transform/landmark_review.json>).

## Inspect medical registration in batches

Import **Register and score medical labels** to fit a translation on
intensities, apply its record to a discrete label map, and score the
aligned labels against a reference annotation. Its inputs preserve the
native medical grids. The metric, fitting limits, label, and minimum Dice
are available as public settings.

The paired-case example assigns one ticket per case and uses a fresh
session for each row. It reports fitted offsets, transform revisions,
label scores and case failures. The bundled MRI cases exercise both
multimodal and longitudinal replay.
[ToolBlock, saved project, and batch instructions](<../examples/SimpleITK Tools/registration_toolblock/README.md>).

## Review a physical plane through a volume

Connect a scalar 3D SimpleITK volume to **Image** on **Review a medical
volume plane** (`sitk.review_plane`). Pick **Orientation** and a center
in native physical units. The default center is halfway between the first
and last voxel centers along each axis. You can wire a single
**Voxel index to physical point** result to **Center** and reuse it across
several views. Run the graph again after changing that shared point.

- **XY**, **XZ** and **YZ** follow the volume's native index axes. An
  **oblique** plane takes two perpendicular physical XYZ directions for
  columns and rows. Square **Pixel spacing** gives a scale-correct display
  even when the original voxel spacing differs along each axis.
- **Preview** renders the resampled plane in 8-bit color. The display window
  can follow the sampled range or use entered raw-value limits. **Image**
  emits float64 intensities before the window and overlay. Samples outside
  the volume have value zero.
- Wire a registered integer **Labels** volume on the same grid to display the
  selected **Label** in amber. The **Mask** output contains the same
  selection as a binary image. Labels always use nearest-neighbor sampling.
- Wire **Points** in the reviewed volume's physical frame. **Point
  tolerance** is the maximum perpendicular distance from the plane, in
  physical units. Points within that distance and visible crop appear as
  cyan crosses in the result graphics and linked slice review. The
  measured input and visible counts are reported by **Plane**. The
  outputs keep their original pixel values.

**Plane** supplies the physical position of the upper-left pixel center,
plus the physical step vectors for columns and rows. Follow the normal
`spatial.to_root` mapping first if a downstream block changes the raster
coordinates. This plane has its own pixel frame and is intended for review
or downstream OpenCV work. Use **SimpleITK to OpenCV** when you need an
original voxel slice that can be reinserted into the source volume.
[SimpleITK resampling API](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1ResampleImageFilter.html)
· [Four-plane MRI example](<../examples/SimpleITK Tools/plane_review/README.md>).

### Browse linked slices

Run once in **Debug**, select a **Review a medical volume plane** block and
click **Review linked volume slices…** in the block inspector. The window
opens XY, XZ and YZ slices around the completed plane's center. An oblique
block also opens its oblique view. The ticket in the title identifies the
completed volume being reviewed.

Click a view to move the crosshair, scroll over a view to move through its
slices, or enter X, Y and Z voxel indices. Every view tracks the same physical
point. The intensity window and label visibility apply to all views. The
window reviews a private copy of the completed inputs. Navigation and
display settings stay in the window, and the graph continues independently.

## Measure label shape and intensity

Connect a 2D or 3D integer **Labels** image to **Measure medical label shape
and intensity** (`sitk.label_statistics`). Each ID yields one row, including
when that label covers disconnected regions. Leave **Label IDs** empty to
discover up to 512 nonbackground IDs, or list the IDs to measure. The
optional **Mask** restricts measurements to its nonzero samples. The original
labels pass through unchanged.

- **Measurements** contains sample counts, physical area in 2D or volume in
  3D, the number of samples on the image border, and index bounding boxes
  in XYZ start-and-size form. It also contains physical and continuous-index
  centroids, principal moments, and a physical eigenvector row for each moment.
  Principal-axis signs are arbitrary, and equal moments do not identify
  distinct directions within their shared eigenspace.
- Enable **Compute perimeter** for SimpleITK's boundary-length estimate in
  2D or surface-area estimate in 3D. **Compute oriented box** produces
  physical box vertices and side lengths along the principal axes.
  **Length unit** names the source grid's units and leaves the scale unchanged.
- Wire a scalar **Intensity** image for minimum, maximum, sum, mean,
  sample variance, sample standard deviation, and histogram median. The
  median can vary with **Histogram bins**. Both auxiliary images must share
  the exact label grid. **Same ticket** also checks ticket values when present.
- **Centroids** emits one physical point per measured ID, in ascending ID
  order. To drive a **Review a medical volume plane** center, select one ID
  and give the two blocks the same **Frame ID** after confirming they share
  a calibrated physical space.

Requested IDs absent after masking are listed in **Measurements**. **Require
all labels** turns a missing ID into a failed judgment and still publishes any
measurements that were available.
[SimpleITK shape statistics](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1LabelShapeStatisticsImageFilter.html)
· [SimpleITK intensity statistics](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1LabelIntensityStatisticsImageFilter.html)
· [MRI label example](<../examples/SimpleITK Tools/label_statistics/README.md>).

## Compare medical label boundaries

Connect predicted integer labels to **Image** and ground truth to **Reference**
on **Compare medical label boundaries** (`sitk.label_boundaries`). The 2D or
3D images must share the exact physical grid. **Same ticket** also matches
known ticket values. An optional integer **Mask** restricts both inputs.
Leave **Label IDs** empty to compare their combined nonbackground IDs.
The predicted label image passes through as **Image**.

**Measurements** reports counts, Dice, Jaccard, physical area or volume,
and signed, absolute, and relative size errors per label. Relative error
uses the reference size as its denominator. The boundary metrics use voxel
or pixel centers scaled by native spacing. **Connectivity** selects face
neighbors or all neighbors. Outside-grid and masked-out samples are treated
as background, so the mask can introduce boundaries where it cuts objects.

- **Hausdorff** is the larger of the two maximum nearest-boundary distances.
  **Hausdorff at percentile** applies the chosen percentile separately in
  each direction, then takes the larger result. The default is HD95.
- **Mean surface distance** pools nearest-boundary distances from both
  directions. **Boundary Dice at tolerance** is the fraction of boundary
  samples that fall within the chosen physical distance of the other
  boundary. Both metrics weight samples equally.
- **Missing policy** can fail the inspection or just report absent labels.
  A missing surface has undefined distances. **Judge distance** can
  optionally fail any comparable label above **Maximum distance**.

The work limit is 512 label IDs, one million boundary samples on each side
of a label, and 64 million samples across its cropped comparisons. Narrow
the label selection or mask for a smaller review.
[SciPy boundary erosion](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_erosion.html)
· [SciPy nearest-point query](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query.html)
· [Runnable MRI boundary example](<../examples/SimpleITK Tools/label_boundaries/README.md>).

## Morphology and connected components

**Medical image morphology** (`sitk.morphology`) supports a 2D or 3D scalar
medical image. Choose erosion, dilation, opening or closing and a ball, box
or axis-cross kernel. Set **Radius XYZ** to one value for all axes or supply
one per native axis.

- **Voxel** radii are integers and use the native SimpleITK kernel. **Physical**
  radii sample the footprint at voxel centers using the input spacing. A
  physical ball becomes an ellipsoid when the radii differ by axis. The
  voxel and physical settings can select different boundary samples.
- **Binary** mode uses all nonzero samples or a single selected foreground
  value. It returns a UInt8 mask with values zero and one. Outside the image
  is background. **Grayscale** keeps the source depth and extends edge
  values beyond the image. The optional **Mask** selects where to write
  changes. Neighborhoods still read the surrounding input.
- The effective radius is limited to 64 voxels per axis. Large physical
  footprints also have a work limit. **Info** reports the effective voxel
  extent. The result keeps the original physical grid.

Wire the mask to **Label medical connected components**
(`sitk.connected_components`). It supports face or full connectivity
(6 or 26 neighbors in 3D), a minimum pixel or voxel count, and ordering by
descending size or initial scan order. Label zero is background. Retained
labels are numbered consecutively from one. Here a wired **Mask** removes
foreground outside its selection before labeling. **Info** reports retained
and removed counts, plus per-component sizes for up to 512 retained labels.
[SimpleITK native morphology](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1BinaryMorphologicalClosingImageFilter.html)
· [SimpleITK component relabeling](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1RelabelComponentImageFilter.html)
· [Runnable MRI morphology example](<../examples/SimpleITK Tools/volume_morphology/README.md>).

## Grow medical regions from seed points

Connect a scalar 2D or 3D image to **Grow medical regions from seeds**
(`sitk.region_grow`). Enter **Seeds XYZ** as one or more rows in the
chosen **Seed space**. You can also wire the **Seeds** input from a
coordinate block or a measured centroid. A typed coordinate document supplies
its own coordinate space and must match the image's frame. Seeds are rounded
to the nearest voxel center and must land inside the grid.

- **Connected threshold** grows through samples within the inclusive
  intensity interval. Choose face or full connectivity.
- **Neighborhood connected** requires the voxel neighborhood to fall inside
  the interval. Set one radius or one per native axis. Its connectivity is
  face-only.
- **Confidence connected** estimates an intensity interval from the seed
  neighborhoods. Set the initial radius, the standard-deviation multiplier
  and the number of re-estimations. **Info** includes the fitted mean and
  variance. Its connectivity is face-only.

The result is a UInt8 label image on the source grid. **Replace value**
sets the foreground label and **Count** gives the number of retained
samples. A same-grid integer **Output mask** clips the result after growth.
The input image, seed positions and method settings determine the growth and
any fitted statistics.
[Connected threshold](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1ConnectedThresholdImageFilter.html)
· [Neighborhood connected](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1NeighborhoodConnectedImageFilter.html)
· [Confidence connected](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1ConfidenceConnectedImageFilter.html)
· [MRI seeded-growth example](<../examples/SimpleITK Tools/seeded_region_growing/README.md>).

## Measure front arrival with fast marching

Connect a scalar 2D or 3D **Speed** image to **Medical fast marching**
(`sitk.fast_marching`). For a uniform speed inside an intensity band, set a
medical binary threshold to output 1 inside the band and 0 outside. Enter
**Seeds XYZ** or wire voxel or physical coordinates as in seeded region
growing. If a separate image supplies the physical seed, set the same named
**Frame ID** on both blocks.

Each seed starts at time zero on a voxel with positive speed. A speed of
zero forms a barrier. A same-grid integer **Mask** also blocks traversal
where it is zero. **Same ticket** checks known tickets on the speed and mask.
Choose **Physical grid** if the fixed domain mask is reused across tickets.

The solver uses native voxel spacing. **Normalization factor** divides the
input speeds, so increasing it slows the front. If spacing is in millimetres
and the effective speeds are in millimetres per second, arrival is in seconds.
**Stop time** includes samples at the stopping value. The UInt8 **Image**
is a 0/1 reached mask. The Float64 **Arrival** map uses `-1` for unreachable
samples and samples beyond the stop time. For display or further thresholding,
use the reached mask to exclude those values. **Count** and **Info** report
the reached sample count and effective seed indices. Both images retain the
speed image's grid, tags and ticket.
[SimpleITK FastMarchingImageFilter](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1FastMarchingImageFilter.html)
· [MRI fast-marching example](<../examples/SimpleITK Tools/fast_marching/README.md>).

## Evolve a geodesic active contour

Connect the source medical image to **Image** and the starting region to
**Initial** on **Medical geodesic active contour** (`sitk.geodesic_contour`).
Use a same-grid integer mask with a nonzero foreground or choose
**Signed level set** for a field with nonpositive values inside and positive
values outside. In mask mode, the block computes a signed distance using
voxel spacing. **Same ticket** also compares known tickets across inputs.

By default, the block derives an edge potential from image gradients.
**Gradient sigma** smooths the gradient in physical units. Set it to zero
to use the unsmoothed gradient. At **Edge scale**, the potential is 0.5.
The potential approaches one in flat areas and approaches zero at strong
edges. You can instead wire a same-grid **Potential** image in `[0, 1]`.

**Propagation** expands the contour when positive and contracts it when
negative with **Reverse expansion** off. **Curvature** controls smoothing
and **Advection** weights attraction toward edges. You can stop evolution
with the iteration cap or the RMS change threshold. The block returns a
UInt8 mask, the Float32 signed level set and the Float32 potential used.
**Info** gives the iteration count, final RMS change, whether it met the
threshold, potential source and segmented sample count.
[SimpleITK geodesic active contour](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1GeodesicActiveContourLevelSetImageFilter.html)
· [MRI contour example](<../examples/SimpleITK Tools/geodesic_contour/README.md>).

## Physical images and array order

A medical `sitk` connection carries a `MedicalImage` with its native SimpleITK
image, rather than pretending a volume is an OpenCV color array. Direct medical
→ OpenCV image connections are rejected: use the converters. Arbitrary vector
components are not automatically interpreted as RGB.

SimpleITK geometry uses **XYZ** index/size order; NumPy arrays use **ZYX** for
volumes, and YX for 2D planes. Physical points follow
`origin + direction @ (spacing * index)`. The direction columns may be oblique or
reflected. SimpleITK does not attach an intrinsic unit name to origin/spacing;
keep the source's units consistent and retain its metadata. File-reader coordinate
conventions remain native SimpleITK conventions; no extra RAS/LPS conversion is
silently applied. [Official image concepts](https://simpleitk.readthedocs.io/en/release/fundamentalConcepts.html),
[array order and image details](https://insightsoftwareconsortium.github.io/SimpleITK-Notebooks/Python_html/03_Image_Details.html).

The native connection type supports 2D/3D real scalar/vector images, up to 16
components, 32 million samples and 256 MiB per image. Use **Read medical
time frames** to select a 3D frame from a 4D source. Complex and run-length
label images need explicit conversion. Integer and floating sample types stay unchanged in
the bridge. Individual OpenCV blocks retain their own dtype/channel requirements;
window/cast explicitly where needed. RGB/RGBA vectors require an explicit mode,
or select one component of a general vector. A 3D extraction selects X, Y or Z
and a zero-based slice; the remaining axes retain their original ordering.

## Carry, expose and remerge metadata

`SimpleITK to OpenCV` emits an ordinary tagged image plus a JSON `metadata` output.
The image's connection payload also carries `simpleitk_bridge_v1`:

- Original dimension, XYZ size, spacing, origin, direction, pixel description and
  the complete bounded string-tag dictionary (`simpleitk_metadata_v1`).
- Source identity, selected axis/index/component and an independent root plane frame.
- The normal `spatial.to_root` mapping, updated by supported OpenCV geometry tools.

Ordinary OpenCV processing retains the payload automatically. Wire the image
through processing to **OpenCV to SimpleITK**. Its optional metadata input can also
receive the converter's explicit metadata output. **Read medical metadata** exposes
native geometry/tags, and **Apply medical metadata** can merge a captured dictionary
and user-entered tag changes. Geometry assignment is off by default; enabling it
requires matching actual dimensions and does not resample pixels.

For crop/resize/pyramid/affine paths, reconstruction maps current pixel centers
back to the source plane and recomputes the physical origin, direction and spacing.
It accepts only affine mappings with orthogonal physical axes. A projective warp
or physical shear fails clearly because it cannot be represented by the supported
orthonormal direction/spacing contract. Different source planes also fail. Custom
blocks that move pixels must provide correct spatial provenance.

A 3D slice reconstructs as a **3D singleton volume**, keeping its true oblique
position and slice thickness. Dropping to a 2D physical image would discard that
plane's position/orientation in 3D. **Reinsert processed medical slice** replaces
only that slice in the original volume. It requires the same source identity,
full slice grid, sample type and physical geometry; cropped/resized slices need
an explicit resampling step and are rejected by this first reinsertion tool.

When a custom path loses spatial provenance, reconstruction rejects it by default.
The **Assume same grid** option permits deliberate reattachment only when the
original plane dimensions are unchanged. It is an explicit caller assertion;
dimensions alone cannot prove that a custom operation kept the pixel mapping.

Native snapshots are detached and dictionary tags copied explicitly. The bridge
does not rely on Python `deepcopy(SimpleITK.Image)` or `CopyInformation` to retain
tags; `CopyInformation` omits the dictionary.
[Official image API](https://simpleitk.org/doxygen/v2_5/html/classitk_1_1simple_1_1Image.html).
Runtime metadata and snapshots are separate from project configuration. To retain
them outside a run, export the metadata output/receipt deliberately. Tags are
copied verbatim: application-specific intensity statistics or pixel-type
descriptors in those tags may need explicit updates after processing. The native
image's geometry and pixel-type fields describe the current result.
Medical file formats have their own dictionary restrictions: NIfTI does not preserve arbitrary
tags, and the tested native MHA/NRRD readers rename colon-delimited keys. In-memory
tag preservation and native pixel/physical-grid file round trips are tested
separately. Use a verified sidecar for exact geometry and tag restoration.

## Ground-truth examples and measurement scope

[SimpleITK Tools](<../examples/SimpleITK Tools/README.md>) contains three original,
unaltered MRI volumes with expert labels from Medical Segmentation Decathlon
Task04 Hippocampus, under **CC BY-SA 4.0**. Nine projects demonstrate metadata
remapping, crop/resize geometry and processed-label reinsertion/overlap. Every
project contains attribution and source hashes are recorded alongside the assets.
[Dataset and license record](https://registry.opendata.aws/msd/).

The label example starts from the supplied ground-truth labels and changes one
slice. Its Dice values measure those deliberate software changes; they do not
evaluate an MRI segmentation model. Missing labels in both inputs are reported
as undefined, rather than assigned a perfect score. Prediction/reference grids
must match; explicitly tolerated tiny geometry differences are treated as rounding
before the native comparison. There is no implicit registration/resampling.

Integral-valued floating label files are accepted only after checking every voxel
for finite whole numbers. Turn off **Allow integral float** to require native
integer label types. Fractional probability maps are rejected.

The [medical roadmap](simpleitk-roadmap.md) records the qualified processing,
registration, acquisition and review workflows.
