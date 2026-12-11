# SimpleITK medical images

Install the optional extra in the environment running the application:

```powershell
python -m pip install -e ".[simpleitk]"
```

The verified development environment uses **SimpleITK 2.5.7**, Python 3.14.3 and
OpenCV 5.0.0. Tools appear under the separate **SimpleITK** toolbox root, organized
as I/O, Converters, Metadata, Processing, Segmentation and Measurements. Existing
**scikit-image** and **Simple Plugins** roots remain separate. Without SimpleITK,
the catalog and ordinary OpenCV tools remain usable; a medical execution explains
which extra to install.

## Initial tools

| Block ID | Purpose |
| --- | --- |
| `input.simpleitk` | Read a 2D image or 3D volume with an optional required metadata sidecar |
| `input.simpleitk_cases` | [Replay an ordered medical case set](#replay-paired-medical-volumes) on one ticket per row |
| `input.simpleitk_dicom_series` | Discover series UIDs and reconstruct one physically checked classic DICOM stack |
| `input.simpleitk_frames` | [Replay selected 4D time frames](#read-medical-time-frames) on their native spatial grid |
| `input.simpleitk_tiles` | [Replay volume tiles](#replay-medical-volume-tiles) with halo and byte budgets |
| `sitk.trim_tile` / `sitk.assemble_tiles` | [Trim halos and assemble a complete physical volume](#assemble-processed-medical-tiles) |
| `output.simpleitk` | Create a new single-file NIfTI, MetaImage or NRRD image with optional verified metadata |
| `sitk.to_opencv` | Extract a 2D scalar/color image or a selected physical volume slice; expose bridge metadata |
| `sitk.from_opencv` | Reconstruct a medical image using attached or explicitly wired bridge metadata |
| `sitk.read_metadata` | Expose geometry, pixel description and string tags as editable JSON data |
| `sitk.apply_metadata` | Merge/update/remove tags, optionally assign explicitly supplied geometry |
| `sitk.insert_slice` | Reinsert a processed full slice into its original 3D reference volume |
| `sitk.window` | Explicit raw-intensity window and chosen output sample type |
| `sitk.gaussian` | Recursive Gaussian smoothing with sigma in physical units |
| `sitk.anisotropic_diffusion` | Gradient and curvature diffusion with bounded steps |
| `sitk.bilateral`, `sitk.median` | Calibrated neighborhood smoothing |
| `sitk.gradient`, `sitk.laplacian` | Physical or voxel derivatives, including recursive Gaussian variants |
| `sitk.n4_bias_correction` | [Fit a smooth multiplicative bias field](<../examples/SimpleITK Tools/n4_known_gain/README.md#use-the-tool-in-another-project>) and correct the original physical grid |
| `sitk.threshold` | Inclusive scalar binary threshold over 2D/3D data |
| `sitk.otsu` | Native Otsu with bins, output labels, midpoint option and optional physical mask |
| `sitk.multi_otsu` | Fit multiple thresholds and report class counts |
| `sitk.label_select`, `sitk.apply_mask` | Select exact labels and apply integer masks |
| `sitk.label_compose` | Merge labels with explicit conflict policies |
| `sitk.label_statistics` | [Measure each label](#measure-label-shape-and-intensity) and emit calibrated centroids |
| `sitk.watershed_markers` | Place UInt32 seeds at voxel or physical coordinates on a reference grid |
| `sitk.watershed` | Flood an intensity or gradient surface into labels, with optional markers and a slice review |
| `sitk.edge_speed` | [Build a gradient-based speed map](<../examples/SimpleITK Tools/fast_marching_edge_speed/README.md#use-the-tools-in-another-graph>) with sigmoid or reciprocal mapping |
| `sitk.fast_marching` | Propagate a front from seeds and report native arrival times and reached voxels |
| `sitk.register_demons` | [Fit a physical displacement field](<../examples/SimpleITK Tools/demons_notebook/README.md#use-the-blocks-in-another-project>) using native Demons filters |
| `sitk.apply_displacement` | Reuse a fixed-to-moving displacement field to resample intensities or labels |
| `sitk.label_overlap` | Selected-label Dice/Jaccard and counts on matching physical grids |

See the generated [parameter reference](block-parameters.md) or
`opencv-dataflow-api describe sitk.to_opencv` for current controls, limits and enum
values. New tools use the normal block executor: tickets, outcomes, validation,
exceptions, timing, logging, nested graphs, previews for processing blocks and
saved JSON/XML all follow the shared contracts.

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

The current boundary supports 2D/3D real scalar/vector images, up to 16 components,
32 million samples and 256 MiB per image. Complex/RLE-label/4D images need explicit
conversion or future tools. Integer and floating sample types stay unchanged in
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
separately. Lossless bound metadata sidecars are a roadmap item.

## Read a DICOM series

Set **Directory** on **Read DICOM series**. A folder with one series can
use a blank **Series UID**. When several are present, **Info** lists their
UIDs and the reader waits for a selection before emitting a volume. The
optional **Series UID** input overrides the configured value. Relative
directory paths use the project folder by default.

GDCM uses physical slice positions to order the files. The reader checks
study, series and frame identity, decoded sample type, orientation, in-plane
spacing and slice origins before emitting a regular volume in LPS
coordinates. **Position tolerance mm** controls the physical checks.
This reader accepts 2 to 2,048 scalar single-frame slices.
[SimpleITK DICOM series reader](https://simpleitk.readthedocs.io/en/v2.5.7/link_DicomSeriesReader_docs.html).

**Slices** lists each filename, position and selected header tags in
volume order. Add public lowercase `group|element` keys through
**Extra tags**. **Image** carries the checked series identity and source
ticket through the graph.
[Paired PROTEAS DICOM example](<../examples/SimpleITK Tools/dicom_series/README.md>).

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
and **Continuous** loops in the desktop. **Reset Flow State** reloads changes to the manifest.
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
shows the case and reference overlays side by side and reports overlap for each ticket.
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
selected frame. **Info** reports both decoded-byte estimates. Runtime copies, previews and native overhead have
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
adds a filmstrip entry for the volume after all eight cores have arrived.

## Save and restore bound medical metadata

Enable **Metadata sidecar** on **Write medical image** when the exact
origin, spacing, orientation or string tags must survive file I/O.
For single-file NIfTI, MetaImage and NRRD, the writer stores the
metadata in `<image filename>.sitk.json` with the image file's
SHA-256 and encoded byte count.

Set **Metadata sidecar** to **Require** on **Read medical image** and
keep the pair together. The reader verifies the encoded bytes,
decodes a private snapshot, checks the sample dimensions and type,
then restores the exact geometry and tags. **Info** includes the
checked image hash and sidecar revision. **Ignore** reads the native
image header.

The writer publishes the sidecar first and the image last using
exclusive file creation. If only the sidecar was published, retry
with the same metadata and byte-identical image encoding to complete
the pair. For different contents, choose a fresh filename.
[Verified read and paired export examples](<../examples/SimpleITK Tools/metadata_sidecar/README.md>).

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

## Resample an image onto a reference grid

Wire the moving image to **Image** and the output grid to **Reference**.
On **Resample medical image to reference**, an identity transform samples
the moving image at the reference grid's physical points. A wired matrix
or verified record maps each reference point back into the moving image.
Use **Nearest** for label maps and **Linear** or **Bspline** for scalar
intensities. Choose a constant background or nearest-edge extrapolation.

**Transform** accepts a fixed-to-moving matrix, a verified record, or an
ordered composition. A verified record binds both physical grids. Use
**Block** settings to replay the same transform on labels with nearest
interpolation. Use **Record** settings when the transform record contains
the original intensity resampling settings. The optional **Displacement**
input accepts physical fixed-to-moving vectors on the exact reference grid.

## Initialize registration from paired landmarks

**Initialize medical registration from landmarks** fits a translation,
rigid, similarity or affine matrix from ordered physical landmark pairs.
Use XY or XYZ rows in each image's physical frame. Wire a coordinate
document to a point port or enter the rows in the block. Pair weights
are relative and zero excludes a pair from the fit. **Residuals** reports
the error of every pair, including excluded pairs.

Wire the output record to **Resample medical image to reference** to
check both grids. **Save medical transform record** writes a new JSON
file. **Load medical transform record** checks its revision digest and
an optional exact SHA-256. **Compose medical transforms** chains records
whose intermediate grids match, so the final resampling needs one pass.
[Saved MRI landmark example](<../examples/SimpleITK Tools/landmark_notebook/README.md>).

## Compose medical transforms for one resampling pass

On **Compose medical transforms**, connect the record that maps points
from the final reference grid to **First**. Connect the next record
toward the moving source image to **Second**. Each stage's moving grid
must match the next stage's fixed grid. A record can mix affine-family
stages and B-splines. The persisted **Record** lists the stages in point
traversal order. SimpleITK processes a native composite from the back
of its queue; the block handles that ordering when loading the record.
[SimpleITK CompositeTransform reference](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1CompositeTransform.html).

Wire **Record** directly to the resampler's **Transform** input, or
store it with **Save medical transform record** and use **Load medical
transform record** for repeat runs. The resampler evaluates the full mapping for each output voxel.
For intensities, **Resampling settings → Record** uses the final
stage's stored interpolation and fill settings. For integer labels,
use **Block** settings and **Nearest** interpolation. A project-local
relative transform record travels with **Save As**.

[MRI fitting and replay projects](<../examples/SimpleITK Tools/composite_transform_notebook/README.md>).

## Register medical images from coarse to fine

Translation, rigid, similarity and affine blocks fit a physical
fixed-to-moving transform from image intensities. Choose mean squares,
correlation or Mattes mutual information. Use separate same-grid masks
to limit the metric, and set a seed when sampling only a fraction of
the voxels. The affine block can start from a wired landmark matrix.

Set **Shrink factors** from coarse to fine and provide a smoothing
sigma for each level. With **Physical** units, sigmas are in the
same units as the image spacing. Inspect **Info** for the sampled
points, metric values, iteration count and stopping conditions.
**Transform record** can replay the result on a different image type
with the same recorded grid, such as integer labels with nearest
interpolation.

**Isolated** execution runs the native fit in an owned worker with a
timeout, thread limit and Windows job memory budget. Cancelling that
worker suppresses partial results. In-process execution uses native
progress callbacks. The B-spline block additionally returns fixed-grid
physical displacement vectors for replay.
[Saved MRI refinement](<../examples/SimpleITK Tools/intensity_registration_notebook/README.md>).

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
lattice and exact physical grids for replay or composition. The block
supports up to 2 million voxels per image and 4,096 control coefficients,
subject to the sample-iteration budget. **Info** reports the fitted mesh,
per-level metric and displacement magnitudes.
[B-spline MRI example](<../examples/SimpleITK Tools/bspline_notebook/README.md>).

## Measure displacement Jacobian and quality

Connect a 2D or 3D physical vector field to **Measure displacement
Jacobian and quality**. **Jacobian** gives the local area ratio in 2D
or volume ratio in 3D. A value of 1 preserves local size. Positive values
below 1 indicate compression and values above 1 indicate expansion. The
calculation uses the field's spacing and direction, with one-sided
differences at image boundaries.

**Fold mask** marks included voxels whose determinant is zero or
negative. **Range mask** marks positive determinants outside the
enabled limits. An optional co-registered integer **Mask** limits the
counts, fractions and judgments. The determinant map still covers the
full field grid. Set the allowed fractions to control the block's
pass/fail decision. **Info** includes the counts, limits and percentiles.
[SimpleITK Jacobian determinant filter](https://simpleitk.org/doxygen/v2_5/html/classitk_1_1simple_1_1DisplacementFieldJacobianDeterminantFilter.html).

## Invert a medical displacement field

Connect **Displacement** to a calibrated 2D or 3D forward vector field.
The reverse mapping takes points on the moving grid back to the original
fixed space. Connect the moving image to **Reference** to choose the
inverse grid. With that connector empty, the block uses the grid bound
to the forward field, or the field's own grid for a standalone image.

The block screens the sampled forward Jacobian for folds, then estimates
an inverse using damped updates within the measured forward field. Each
proposed target voxel must pass the physical round trip under **Tolerance**.
**Valid mask** marks accepted estimates. **Residual** records the last
measured error even at voxels outside that mask.

The default **Minimum valid fraction** of 1 requires full coverage before
a reverse field is emitted. If you allow partial coverage, use the valid
mask to exclude invalid voxels from subsequent measurements. Those voxels
carry zero vectors as placeholders. Replay an accepted inverse through
**Displacement** on the resampler, with the inverse grid as the output
reference and the original forward grid as the source. Use **Nearest**
for integer labels.

[MRI inverse round trip](<../examples/SimpleITK Tools/inverse_displacement_notebook/README.md>).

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

Connect matching **Fixed** and **Moving** images and an affine, B-spline
or composite **Record** to **Map medical physical points**. Supply
physical rows or a coordinate document in the source frame. Use
consistent frame names across blocks that intentionally share a
physical space. A blank frame name scopes the coordinates to the
supplied image. The mapper verifies both saved grids, checks matching
source tickets when available, attaches the destination ticket and
reports points outside either grid. **Moving to fixed** is available
for invertible affine-only records.

<a id="review-a-medical-volume-plane"></a>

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

Wire **Preview** and **Result graphics** from the same plane to **Overlay
result graphics** to compose an annotated image. Enable result graphics
on the review plane when running in Balanced.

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
point. **Reset position** returns to the completed plane's center voxel.
The intensity window and label visibility apply to all views. The
window reviews a private copy of the completed inputs. Navigation and
display settings stay in the window, and the graph continues independently.

[Composite MRI landmark example](<../examples/SimpleITK Tools/composite_transform_notebook/README.md#review-physical-landmarks>).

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
  **Length unit** labels the units already used by the source grid.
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

**Compare medical label boundaries** evaluates registered scalar label
maps on the same exact physical grid. Select one or more **Label IDs**,
or leave the list empty to discover nonbackground labels. An optional
integer **Mask** restricts both maps. Choose **Physical grid** for
registered inputs from different tickets.

The report contains Dice and Jaccard, physical area or volume error,
and distances between voxel-center boundary samples. **Connectivity**
sets the boundary neighborhood. The report gives the maximum, a selected
percentile for each direction, pooled mean, median and standard
deviation, and the fraction of boundary samples within **Boundary tolerance**.
For HD95 the tool reports the larger directed 95th percentile.
Missing labels have undefined distances and can be reported or failed.

Enable **Include voxel hausdorff** to also compare all foreground samples.
The **Judge distance** setting can gate on the surface maximum, the
larger directed percentile or voxel Hausdorff. **Length unit** labels
the spacing already present in the input.
[Saved MRI and annulus comparisons](<../examples/SimpleITK Tools/boundary_evaluation_notebook/README.md>).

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

## Vote on aligned label maps

**Vote on medical labels** combines two to five registered integer maps.
The first map supplies the grid, output pixel type and ticket. **Majority**
requires more than half the votes, and **Plurality** takes the leading label.
Set an **Undecided label** or use connector order to resolve plurality ties.
The agreement and disagreement outputs identify where the source masks differ.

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

## Estimate label consensus with STAPLE

Connect two to five aligned integer label maps to **Estimate medical
label consensus (STAPLE)**. The first map defines the physical grid,
tags and ticket. **Same ticket** checks known tickets across the inputs.
Use **Physical grid** when separately ticketed label maps are already
registered. All maps still need the exact same grid.

**Foreground value** selects one label. The block returns a Float64
foreground probability map and a UInt8 consensus mask for probabilities
strictly above **Probability threshold**. **Confidence weight** scales
the foreground prevalence prior, which must lie strictly between zero
and one. The fit needs both foreground and background observations.
Inspect **Info** for per-port fitted sensitivity and specificity and
whether the iteration cap was reached. These are estimates from the
input masks. Use a separate reference to measure overlap.

[Saved majority-vote and STAPLE comparison](<../examples/SimpleITK Tools/segmentation_consensus_notebook/README.md>).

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

## Morphology and connected components

**Medical image morphology** operates on scalar 2D or 3D images. Choose
**Erode**, **Dilate**, **Open** or **Close**, and a ball, box or cross.
Set whole voxel radii for the native SimpleITK kernel. Choose **Physical**
to sample a footprint using the measured spacing. Enter one radius for all
axes or an XY/XYZ list in native order.

**Binary** mode accepts any nonzero foreground or one selected value.
**Binary output value** sets the foreground label in the UInt8 result.
**Grayscale** mode keeps the source pixel type. At image borders the binary
filter uses background and the grayscale filter extends edge values.
A same-grid integer **Mask** limits where results are written after filtering.

**Label medical connected components** uses face or full connectivity.
Choose **Size** to place larger components first or **Scan** to keep their
native order. **Minimum samples** drops smaller components. Its optional
mask excludes zero samples before labeling. Check `count` for retained
objects and `info` for count details and size per label.
[Notebook 30 MRI cleanup](<../examples/SimpleITK Tools/morphology_notebook/README.md>).

## Benchmark MRI registration across contrasts and visits

The [PROTEAS projects](<../examples/SimpleITK Tools/proteas_benchmark/README.md>)
apply a known translation to a moving volume and its reference labels.
Mutual information fits the images. A separate nearest-neighbor
resampler transfers the fit to the held-out labels. Compare the fitted
offset to the inverse of the injected shift and check Dice against the
unshifted moving labels. The original baseline-to-follow-up label
overlap is a separate measurement because the study annotations can
differ between visits.

## Inspect medical registration in batches

Import [Register and score medical labels](<../examples/SimpleITK Tools/registration_toolblock/register_and_score.toolblock.json>)
to fit translation on intensities and replay it on integer labels.
The ToolBlock accepts fixed/moving native images, their optional metric
masks and discrete moving/reference labels. Promote or configure its
public metric, fitting limits, label and minimum Dice in the parent
project.

The [paired-case example](<../examples/SimpleITK Tools/registration_toolblock/README.md#run-paired-cases-headlessly>)
runs each case with its own ticket and parameter overrides. Its JSON
report preserves the fitted offsets, transform revisions, measurements
and failure reasons.

## Grow medical regions from seed points

Connect a scalar 2D or 3D medical image to **Grow medical regions from
seeds**. Enter XY or XYZ rows in **Seeds XYZ** and choose **Seed space**.
You can also wire raw rows or a typed coordinate document to **Seeds**.
A document declares its own space and must match the image frame. Seed
positions are rounded to the nearest voxel center and must land in the grid.

- **Connected threshold** grows through samples inside the inclusive intensity
  bounds. Choose face or full connectivity.
- **Neighborhood connected** checks the intensity bounds over a neighborhood.
  Enter one radius for all axes or one radius per axis, in voxels.
- **Confidence connected** estimates the intensity interval using mean and
  variance around the seeds. Tune the standard-deviation multiplier and
  re-estimation count. A zero initial radius uses two or more distinct seed voxels.

The result is a UInt8 label image. **Replace value** sets the foreground label.
A same-grid integer **Output mask** clips the result after growth. **Count**
reports the number of retained samples. **Info** reports the resolved seeds,
settings and any fitted statistics.
[Saved MRI comparison](<../examples/SimpleITK Tools/region_growing_notebook/README.md>).

## Grow regions using multiple medical channels

**Compose medical image channels** combines two to four scalar volumes
on the exact same physical grid into a Vector Float64 image. The first
input provides the grid, tags and ticket. **Same ticket** also checks
known input tickets. Use **Physical grid** for separately ticketed
acquisitions that have already been registered.

Connect the vector image to **Grow medical regions from vector intensities**.
Supply XY/XYZ seed rows in voxel indices or physical coordinates. The
filter estimates a channel mean and covariance around the seeds and grows
through neighboring pixels using Mahalanobis distance. **Initial radius**
sets the neighborhood, **Multiplier** controls the distance limit, and
**Iterations** controls how many times the fit is updated. Zero iterations
shows the initial grow. The native filter can raise the distance limit to
include the seed voxels.

The block rejects ill-conditioned covariance, including duplicate or flat
channels. Use a neighborhood with independent channel variation and
intensity scales suitable for the underlying solver. **Info** contains the
resolved seed indices, fitted means and covariance. **Count** reflects
the optional same-grid **Output mask**, which clips the labels after growth.
[Saved T1/T2 atlas comparison](<../examples/SimpleITK Tools/vector_region_growing_notebook/README.md>).

## Measure spherical fiducials in 3D

**Medical Canny edges** runs the native hysteresis detector on scalar
2D or 3D medical images. Enter the lower and upper thresholds in native
response units. Set the Gaussian variance and approximation error to
one value for all axes or a list in native XY/XYZ order. The optional
same-grid integer **Mask** clips the edges after detection. The UInt8
output uses one for edge voxels.

**Measure a medical sphere** selects a single integer label in a 3D
image. **Volume** mode reports the physical centroid and the radius of
a sphere with the selected voxel volume. **Edge fit** mode fits a sphere
to selected edge voxel centers in physical coordinates and reports a
radial RMS residual. It needs non-coplanar edge samples from one isolated
object. The radius is in the source grid's units. The **Center** port
emits a physical-coordinate document with the chosen frame name.

[Saved cone-beam CT comparison](<../examples/SimpleITK Tools/fiducial_notebook/README.md>).

## Evolve a geodesic active contour

Wire a scalar 2D or 3D medical image to `image` and a starting region to
`initial`. In **Mask** mode, the block converts nonzero integer labels
to an inside-negative signed distance using the physical spacing.
In **Signed level set** mode, supply a scalar field with nonpositive values
inside. Both modes require inside and outside samples.

Leave `potential` disconnected to compute `1 / (1 + gradient / edge_scale)`
from the image. **Gradient sigma** sets smoothing in physical units. Or wire a
scalar potential in `[0, 1]` to control where the contour slows. The initial
region and potential must share the image's exact grid. **Same ticket**
also checks known tickets. Use **Physical grid** for a deliberately
reused initial region from another ticket.

**Propagation** moves the contour, **Curvature** smooths it, and **Advection**
draws it toward edges. The solver stops at **Max iterations** or
**Max RMS error**. Inspect `info` for the stopping metrics, `image` for
the integer mask, and `level_set` and `potential` for the native Float32 fields.
Use **SimpleITK to OpenCV** to slice them for review.
[Saved MRI comparison](<../examples/SimpleITK Tools/geodesic_fast_marching/README.md>).

The [medical roadmap](simpleitk-roadmap.md) separates this foundation from future
DICOM-series handling, volumetric segmentation, registration, resampling and
volume review.
