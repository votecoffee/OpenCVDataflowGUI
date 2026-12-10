# SimpleITK medical imaging roadmap

SimpleITK is an optional, separate image/volume backend. Its work is tracked
independently from OpenCV's four coverage stages and from scikit-image. The
checklist below describes selected application workflows, not exhaustive coverage
of the SimpleITK API. [Current contracts and setup](simpleitk.md).
[GitHub tracking issue #19](https://github.com/votecoffee/OpenCVDataflowGUI/issues/19).

## M1 — Physical images and OpenCV interoperability

- [x] SI-01: Optional installation and lazy imports; separate SimpleITK toolbox root.
- [x] SI-02: Typed native medical image connections with bounded 2D/3D real scalar/vector data.
- [x] SI-03: Single-file medical read and exclusive `.nii/.nii.gz/.mha/.nrrd` writes.
- [x] SI-04: Native-to-OpenCV converters with explicit XYZ/ZYX and slice/component/color choices.
- [x] SI-05: OpenCV-to-native reconstruction with preserved raw samples and explicit color interpretation.
- [x] SI-06: Exposed/remergeable JSON geometry and string tags, plus in-memory snapshot isolation.
- [x] SI-07: Physical crop/resize/pyramid/orthogonal-affine mapping; reject unsupported shear/projective geometry.
- [x] SI-08: Full processed-slice reinsertion on the exact original physical grid/source identity.
- [x] SI-09: Physical Gaussian smoothing and explicit intensity window/cast.
- [x] SI-10: Native binary/Otsu thresholding, including Otsu mask controls.
- [x] SI-11: Label Dice/Jaccard/counts with physical-grid checks and undefined-label handling.
- [x] SI-12: Public MRI/expert-label fixtures, source hashes/attribution, independent coordinate/count checks,
  saved projects and targeted GUI/headless validation.

Exit: raw samples, physical points, tickets and tags survive the qualified paths;
invalid combinations fail inside blocks. Examples are under
[`examples/SimpleITK Tools`](<../examples/SimpleITK Tools/README.md>). Native file
formats' metadata limitations are documented separately from in-memory retention.

M1 validation: **128 focused tests**, **24 installed Debug/Lean CLI outcomes**
(18 passes and six intended metric failures), deterministic example regeneration,
exact hashes for all six original MRI/label files and strict JSON/link checks.
No broad regression suite was repeated for this increment.

## M2 — Acquisition, metadata persistence and volume review

Use [pydicom header inspection](pydicom-headers.md) for selected-frame
attributes and transfer syntax. Its
[optional backend roadmap](optional-vision-backends-roadmap.md#vb-11--pydicom)
tracks frame decoding. This milestone covers physical grid construction
and medical image interoperability.

- [x] SI-13: [Read DICOM series](simpleitk.md#read-a-dicom-series) selects a
  Series Instance UID and assembles classic single-frame files in GDCM order.
  It verifies slice positions, in-plane spacing, orientation and series
  identity, and reports ordered per-slice metadata. The paired MRI example
  checks decoded samples against the corresponding public NIfTI crops.
- [x] SI-14: [Bound metadata sidecars](simpleitk.md#save-and-restore-bound-medical-metadata)
  preserve exact medical geometry and string tags, verify the encoded image bytes,
  and recover an interrupted publication when the repeated write matches the receipt.
- [x] SI-15: [Native finite medical case replay](simpleitk.md#replay-paired-medical-volumes)
  reads a manifest in order, keeps primary and reference images paired with
  their labels under one filename ticket, and reports each case through Run All
  and the headless CLI. The MRI example checks overlays and label overlap.
- [x] SI-16: [Physical index/point conversion](simpleitk.md#convert-between-voxel-indices-and-physical-points)
  with frame-checked coordinate documents, continuous or nearest indices, and
  per-point bounds reporting. The MRI replay checks subvoxel and outside points.
- [x] SI-17: [Orthogonal and oblique review](simpleitk.md#review-a-physical-plane-through-a-volume)
  with square physical pixels, window limits and label overlays. The
  [linked viewer](simpleitk.md#browse-linked-slices) supports clicking, scrolling
  and voxel-index navigation in the same completed volume.
- [x] SI-18: Streaming/tiled volumes, work/memory budgets and explicit 4D/time/channel support.
  - [x] [Bounded 3D MetaImage tile replay](simpleitk.md#replay-medical-volume-tiles)
    reads one native tile at a time with clipped halos, source-grid metadata,
    tile and decoded-byte budgets, and scalar or vector samples.
  - [x] [Trim and assemble tile results](simpleitk.md#assemble-processed-medical-tiles)
    checks core occupancy, geometry and the replay traversal before emitting a bounded full volume.
    The public MRI example matches the independently calculated whole-volume threshold.
  - [x] [Qualify MRC and binary VTK tile replay](simpleitk.md#replay-medical-volume-tiles)
    with bounded row reads and checked geometry and sample storage. Both formats
    reassemble the public cryo-EM crop exactly.
  - [x] [Select 4D time frames](simpleitk.md#read-medical-time-frames) with explicit
    indices, stride, temporal coordinates and units, and unchanged spatial pixel
    components. Supports native MetaImage streaming and bounded NIfTI fallback.

Exit: a public multi-series or multi-volume dataset replays without changing patient,
series, slice or physical-frame associations; metadata exports remain bound to the
exact pixel files. DICOM export/de-identification needs its own explicit contract.

## M3 — Volumetric processing, segmentation and measurements

- [x] SI-19: [Reference-grid resampling](simpleitk.md#resample-an-image-onto-a-reference-grid)
  with explicit output-to-input physical affine, interpolation, border behavior
  and nearest-neighbor label handling. The public MRI example replays a known
  label translation and its inverse and checks exact recovery on the MRI grid.
- [x] SI-20: [Native N4 bias correction](simpleitk.md#correct-slowly-varying-intensity-bias)
  fits positive samples using a wired or automatic mask, shrink factors and
  per-level convergence controls. It returns the fitted field and corrected
  full-resolution MRI. A controlled fixture checks known multiplicative bias.
- [x] SI-21: [Gradient and curvature diffusion](simpleitk.md#smooth-medical-images-with-anisotropic-diffusion)
  support physical or unit-voxel spacing, bounded time steps and an MRI comparison.
  [Bilateral and median](simpleitk.md#apply-bilateral-or-median-smoothing)
  expose physical sigma or physical and voxel radii on 2D and 3D grids.
  [Gradient, Laplacian and LoG](simpleitk.md#measure-medical-image-derivatives)
  add physical and voxel derivatives, signed components and a real MRI comparison.
- [x] SI-22: [Binary and grayscale morphology](simpleitk.md#morphology-and-connected-components)
  uses 2D or 3D voxel and physical radii. Native connected components support
  face and full connectivity, minimum size and relabel ordering. The MRI
  example opens a supplied expert label and measures the retained component.
- [x] SI-23: [Seeded region growing](simpleitk.md#grow-medical-regions-from-seed-points)
  now supports connected threshold, neighborhood connected and confidence
  connected with voxel or physical seeds.
  [Fast marching](simpleitk.md#measure-front-arrival-with-fast-marching) adds
  speed-weighted arrival times and a reached mask with a real MRI example.
  [Native geodesic level-set segmentation](simpleitk.md#evolve-a-geodesic-active-contour)
  evolves a starting region toward edges and reports the signed field,
  final mask and RMS change. The MRI example compares overlap before and after.
- [x] SI-24: [Native Multi-Otsu](simpleitk.md#split-a-medical-image-into-intensity-classes)
  supports full-image and masked fitting, with class counts and a real MRI example.
  [Label selection](simpleitk.md#select-labels-and-create-a-mask) keeps or
  excludes exact IDs and creates a medical mask.
  [General masking](simpleitk.md#apply-a-mask-to-medical-image-samples) fills
  outside a selection without changing scalar or vector pixel types.
  [Label voting](simpleitk.md#fuse-medical-labels-by-voting) fuses aligned maps
  by plurality or majority and exposes disagreement.
  [Label composition](simpleitk.md#compose-medical-label-maps-and-masks)
  preserves labels or assigns IDs to binary masks, with explicit conflict
  policies and separate overlap and conflict outputs.
- [x] SI-25: [Native per-label physical measurements](simpleitk.md#measure-label-shape-and-intensity)
  include shape and intensity statistics, surface estimates, centroids, index
  and oriented boxes, and principal axes. The real MRI example measures
  both expert labels and wires a measured centroid to plane review.
- [x] SI-26: [Per-label boundary and overlap measurements](simpleitk.md#compare-medical-label-boundaries)
  include bidirectional distances, Hausdorff and HD95, boundary Dice,
  physical-size error and explicit absent-label behavior. The real MRI
  example checks a known two-voxel translation.

Exit: compare native calls and independent truth on labeled public cases; record
algorithm quality separately from interoperability and software correctness.
Reuse existing OpenCV/scikit-image compositions for suitable 2D tasks.

## M4 — Registration and reusable medical applications

- [x] SI-27: [Translation](simpleitk.md#register-medical-images-with-a-translation),
  [2D/3D rigid](simpleitk.md#register-medical-images-with-a-rigid-transform),
  [2D/3D similarity](simpleitk.md#register-medical-images-with-a-similarity-transform)
  and [2D/3D affine registration](simpleitk.md#register-medical-images-with-an-affine-transform)
  provide fixed-to-moving matrices, native metrics, masks, seeded sampling
  and optimizer controls. Saved MRI projects recover known shifts, rotations,
  scale and shear and apply them to expert labels.
  [Landmark initialization](simpleitk.md#initialize-registration-from-paired-landmarks)
  fits paired physical coordinates with per-pair weights and residuals.
  The affine block accepts an initial matrix from a landmark or intensity fit.
- [x] SI-28: [Multiresolution registration schedules](simpleitk.md#register-medical-images-from-coarse-to-fine)
  are available for translation, rigid, similarity and affine fits, with per-level
  metric diagnostics and a combined work budget. Live progress goes to block
  diagnostics and registration cooperates with the graph's Stop request.
  [Isolated workers](simpleitk.md#run-registration-in-an-isolated-worker) add
  termination on Stop or timeout, configurable native threads and a Windows
  job memory limit. [Transform records](simpleitk.md#save-and-replay-a-medical-transform)
  preserve the fitted matrix, grid geometry, fit provenance and intensity
  settings in verified JSON. A saved MRI example replays without refitting.
- [x] SI-29: [B-spline registration](simpleitk.md#register-local-medical-deformation-with-b-splines)
  fits 2D and 3D deformation and emits physical displacement vectors on
  the fixed grid. The resampler can apply the field to images and labels.
  [Jacobian quality checks](simpleitk.md#measure-displacement-jacobian-and-quality)
  add grid-aware determinant maps, fold masks and volume-change limits.
  [Displacement inversion](simpleitk.md#invert-a-medical-displacement-field)
  supplies a verified reverse field, valid mask and round-trip residuals.
  [Composite transform records](simpleitk.md#compose-medical-transforms-for-one-resampling-pass)
  preserve ordered affine and B-spline stages with grid binding and replay an
  MRI and its labels in one resampling pass each.
- [x] SI-30: [Medical transform replay](simpleitk.md#save-and-replay-a-medical-transform)
  uses grid-bound records for intensities and discrete labels.
  [Physical landmark mapping](simpleitk.md#map-physical-landmarks-through-a-saved-transform)
  checks the source and destination grids and point frame, reports out-of-bounds
  coordinates and supplies point overlays on medical review planes. Reverse point
  mapping is available for affine-only records.
- [x] SI-31: The public [PROTEAS benchmarks](<../examples/SimpleITK Tools/proteas_benchmark/README.md>)
  cover multimodal and longitudinal MRI using known translations, held-out
  reference labels and repeatable offset-error and Dice reports.
- [x] SI-32: The [medical registration ToolBlock](<../examples/SimpleITK Tools/registration_toolblock/README.md>)
  replays typed image and label pairs with per-case settings, reports, and
  isolated case failures. Consider volumetric ML/DNN when a workflow needs it.

Exit: reusable applications preserve spatial/ticket/model provenance through
save/reopen and replay, with measured quality and performance on the named datasets.
