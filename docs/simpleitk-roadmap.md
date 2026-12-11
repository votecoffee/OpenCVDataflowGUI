# SimpleITK medical imaging roadmap

SimpleITK is an optional, separate image/volume backend. Its work is tracked
independently from OpenCV's four coverage stages and from scikit-image. The
checklist below describes selected application workflows, not exhaustive coverage
of the SimpleITK API. [Current contracts and setup](simpleitk.md).
[GitHub tracking issue #19](https://github.com/votecoffee/OpenCVDataflowGUI/issues/19).
[Official examples and notebook coverage](<../examples/SimpleITK Tools/upstream-examples.md>).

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

- [x] SI-13: [DICOM series acquisition](simpleitk.md#read-a-dicom-series)
  selects a classic single-frame stack by UID, checks GDCM physical slice
  ordering and geometry, and reports slice tags and series identity.
- [x] SI-14: [Verified medical metadata sidecars](simpleitk.md#save-and-restore-bound-medical-metadata)
  bind exact geometry and string tags to encoded image bytes and support
  exclusive paired publication and verified recovery.
- [x] SI-15: [Finite medical case replay](simpleitk.md#replay-paired-medical-volumes)
  keeps primary and reference images paired with their labels on one filename ticket.
  The paired MRI example shows both overlays and reports label overlap for each case.
- [x] SI-16: [Physical index/point conversion](simpleitk.md#convert-between-voxel-indices-and-physical-points)
  uses frame-checked coordinate documents, continuous or nearest indices and per-point bounds.
  The [MRI replay](<../examples/SimpleITK Tools/physical_coordinates/README.md>) verifies subvoxel
  round trips and shows the visible points on a physical review plane.
- [x] SI-17: [Physical plane review](simpleitk.md#review-a-physical-plane-through-a-volume)
  samples orthogonal and oblique views with square physical pixels, intensity windows and label overlays.
  The [linked viewer](simpleitk.md#browse-linked-slices) supports click, scroll, voxel-index and reset navigation.
  The [MRI example](<../examples/SimpleITK Tools/plane_review/README.md>) shows all four views on one ticket.
- [x] SI-18: Bounded streaming and independent 4D/time replay.
  - [x] [3D volume tiles](simpleitk.md#replay-medical-volume-tiles) check count and decoded-byte budgets.
    Supports inline MetaImage, MRC and binary legacy VTK.
  - [x] [Trim and assemble cores](simpleitk.md#assemble-processed-medical-tiles) with geometry and coverage checks.
    The MRI and cryo-EM projects verify the complete volume against the original samples.
  - [x] [Select 4D time frames](simpleitk.md#read-medical-time-frames) with bounded decoding.
    The OpenNeuro fMRI example verifies selected frame samples, spatial grids and time coordinates.

Exit: a public multi-series or multi-volume dataset replays without changing patient,
series, slice or physical-frame associations; metadata exports remain bound to the
exact pixel files. DICOM export/de-identification needs its own explicit contract.

## M3 — Volumetric processing, segmentation and measurements

- [x] Morphological watershed and sparse labeled markers in 2D/3D, with physical
  grid checks, typed labels and review images. [Notebook 32 projects](<../examples/SimpleITK Tools/watershed_notebook/README.md>).

- [x] SI-19: [Reference-grid resampling](simpleitk.md#resample-an-image-onto-a-reference-grid)
  with explicit transform direction, border behavior and nearest-neighbor label replay.
- [x] SI-20: [Native N4 bias correction](<../examples/SimpleITK Tools/n4_known_gain/README.md>)
  with masks, shrink factors, convergence controls and full-resolution correction.
  The known-gain MRI replay compares two automatic mask strategies.
- [x] SI-21: [Anisotropic diffusion](simpleitk.md#smooth-medical-images-with-anisotropic-diffusion),
  [bilateral and median](simpleitk.md#apply-bilateral-or-median-smoothing), and
  [gradient, Laplacian and LoG](simpleitk.md#measure-medical-image-derivatives)
  support calibrated grids and output masks. Saved MRI projects compare the methods with ticketed previews.
- [x] SI-22: 2D/3D binary and grayscale morphology with voxel or physical radii,
  plus connected-component labeling, size filtering and relabeling.
  [Notebook 30 closing and component review](<../examples/SimpleITK Tools/morphology_notebook/README.md>).
- [x] SI-23: [Seeded scalar region growing](<../examples/SimpleITK Tools/region_growing_notebook/README.md>)
  with connected threshold, neighborhood connected and confidence connected,
  voxel or physical seeds and expert-label overlap review.
- [x] [Vector confidence connected](<../examples/SimpleITK Tools/vector_region_growing_notebook/README.md>)
  composes registered channels, validates covariance and compares two fits
  on paired T1/T2 MRI with atlas labels.
- [x] [Fast Marching](<../examples/SimpleITK Tools/fast_marching_edge_speed/README.md>)
  builds edge-dependent speeds and verifies reached voxels and physical arrival times.
- [x] [Geodesic active contours](<../examples/SimpleITK Tools/geodesic_fast_marching/README.md>)
  evolve a starting mask or signed field and measure overlap against expert labels.
- [x] SI-24: [Native Multi-Otsu](simpleitk.md#split-a-medical-image-into-intensity-classes),
  [exact label selection](simpleitk.md#select-labels-and-create-a-mask),
  [typed masking](simpleitk.md#apply-a-mask-to-medical-image-samples) and
  [label composition](simpleitk.md#compose-medical-label-maps-and-masks).
  MRI examples compare masked fits, complementary masks and explicit conflict policies.
- [x] [Notebook 34 consensus](<../examples/SimpleITK Tools/segmentation_consensus_notebook/README.md>):
  compare majority voting and STAPLE probabilities against independent expert labels.
- [ ] SI-25: Physical label-shape/intensity statistics, surfaces, centroids, bounding boxes,
  principal axes and per-label result collections.
- [x] [Notebook 33 spherical fiducial](<../examples/SimpleITK Tools/fiducial_notebook/README.md>):
  compare Otsu volume and a 3D Canny edge fit on a public calibrated CBCT crop.
- [x] SI-26: [Segmentation boundary evaluation](<../examples/SimpleITK Tools/boundary_evaluation_notebook/README.md>)
  reports directed surface distances, HD95, foreground Hausdorff, overlap and physical-size
  errors by label. Missing labels have an explicit policy.

Exit: compare native calls and independent truth on labeled public cases; record
algorithm quality separately from interoperability and software correctness.
Reuse existing OpenCV/scikit-image compositions for suitable 2D tasks.

## M4 — Registration and reusable medical applications

- [x] [Demons registration notebook](<../examples/SimpleITK Tools/demons_notebook/README.md>)
  fits a known MRI deformation across scales, reviews intensity alignment, transfers
  the moving labels and measures physical landmark error.

- [x] [Landmark initialization](<../examples/SimpleITK Tools/landmark_notebook/README.md>)
  fits a physical transform and replays the grid-bound record on MRI and labels.
- [x] SI-27: Translation, rigid, similarity and affine intensity registration,
  with fixed-to-moving records, metrics, sampling and optimizer controls.
  [Landmark-seeded MRI refinement](<../examples/SimpleITK Tools/intensity_registration_notebook/README.md>).
- [x] SI-28: [Multiresolution registration](simpleitk.md#register-medical-images-from-coarse-to-fine),
  isolated workers, progress and cancellation, and persisted transform replay.
- [x] SI-29: Deformable registration and transform workflows.
  - [x] [B-spline MRI example](<../examples/SimpleITK Tools/bspline_notebook/README.md>)
    demonstrates displacement-field replay, expert-label overlap and
    physical Jacobian quality checks.
  - [x] [Inverse displacement replay](<../examples/SimpleITK Tools/inverse_displacement_notebook/README.md>)
    checks per-voxel round-trip error and coverage before reusing a reverse field.
  - [x] [Composite MRI fitting and replay](<../examples/SimpleITK Tools/composite_transform_notebook/README.md>)
    saves a grid-bound B-spline and translation chain, then uses it in a
    single resampling pass per volume.
- [x] SI-30: Replay trained transforms on images, labels and physical points.
  [MRI landmark replay](<../examples/SimpleITK Tools/composite_transform_notebook/README.md#review-physical-landmarks>)
  verifies fixed/moving frames, grid and ticket checks, subvoxel mapping and
  plane-aligned overlays. The companion replay graph uses separate intensity
  and label interpolation.
- [x] SI-31: [PROTEAS multimodal and longitudinal MRI benchmarks](<../examples/SimpleITK Tools/proteas_benchmark/README.md>).
  The controlled shifts supply a known physical reference. Each graph fits
  intensities and evaluates the result on held-out reference labels. The
  longitudinal graph reports original cross-visit label overlap separately.
- [x] SI-32: The [medical registration ToolBlock](<../examples/SimpleITK Tools/registration_toolblock/README.md>)
  fits paired native images, replays on integer labels and grades label overlap.
  Batch runs keep per-case settings, results, tickets and failures.

Exit: reusable applications preserve spatial/ticket/model provenance through
save/reopen and replay, with measured quality and performance on the named datasets.
