# SimpleITK Tools

Medical-image and volume examples for the separate **SimpleITK** toolbox group.
Install `python -m pip install -e ".[simpleitk]"` in the application's environment.
Open any project normally; no additional Python plugin file is needed.
The [upstream example coverage](upstream-examples.md) maps official SimpleITK examples and notebooks to saved projects.

The shared assets contain **three public MRI cases and their expert segmentations**
from Medical Segmentation Decathlon Task04 Hippocampus. Images/labels are original,
unaltered NIfTI files, licensed **CC BY-SA 4.0**. Code/project authoring is MIT;
the dataset assets retain their own license. [Attribution and source hashes](assets/msd_hippocampus/README.md).

| Folder | Projects and review points |
| --- | --- |
| [metadata_roundtrip](metadata_roundtrip/README.md) | Window an MRI volume, process a slice in OpenCV, remerge tags and inspect recovered physical metadata |
| [Paired DICOM series](dicom_series/README.md) | Select two series by UID, verify physical slice order and review each volume under its own ticket. |
| [Replay BOLD fMRI time frames](fmri_time_frames/README.md) | Select alternate frames, check their timestamps and compare the resulting center slices. |
| [Replay and assemble MRI tiles](tiled_mri/README.md) | Inspect halo bounds and assemble a thresholded volume on the MRI grid. |
| [Reassemble cryo-EM density](cryo_em_tiles/README.md) | Compare two encodings of the same real density crop tile for tile. |
| [Replay paired MRI cases](volume_replay/README.md) | Use Run All with paired images and labels, filename tickets and per-case overlap. |
| [Verified metadata sidecars](metadata_sidecar/README.md) | Restore exact geometry and tags from a hash-bound file pair, then export a new verified pair. |
| [Mask MRI intensities](<apply_mask/README.md>) | Compare the MRI inside and outside an expert label. |
| [Compose medical labels](<label_composition/README.md>) | Reconstruct the expert map and inspect shifted-mask conflicts. |
| [Measure expert label geometry](label_statistics/README.md) | Measure both expert labels and review the MRI at their physical centroids. |
| [Select medical labels](<label_selection/README.md>) | Keep one exact ID and exclude it to create a complementary mask. |
| [Compare Multi-Otsu fits](<multi_otsu/README.md>) | Inspect whole-volume and masked fits with a common label palette. |
| [Compare diffusion and Gaussian smoothing](anisotropic_diffusion/README.md) | Review both diffusion methods and Gaussian smoothing on the same MRI plane. |
| [Compare bilateral and median smoothing](bilateral_median/README.md) | Review two physical neighborhood filters at a shared display window. |
| [Review medical derivative maps](image_derivatives/README.md) | Compare gradient magnitude, direct Laplacian and Laplacian of Gaussian. |
| [Review four MRI planes](plane_review/README.md) | Compare XY, XZ, YZ and oblique slices with an expert-label overlay and synchronized navigation. |
| [Locate landmarks on an MRI](physical_coordinates/README.md) | Round-trip voxel indices and physical points, flag outside points and review the axial landmarks. |
| [geometry_roundtrip](geometry_roundtrip/README.md) | Crop/resize an MRI slice and reconstruct the correct physical origin, spacing and direction |
| [label_roundtrip](label_roundtrip/README.md) | Process one expert-label slice, reinsert it, then compare against the original labels using Dice/Jaccard |
| [Watershed notebook](watershed_notebook/README.md) | Compare basin suppression and labeled marker flooding on real MRI, with label overlap and a review image. |
| [Demons registration notebook](demons_notebook/README.md) | Recover a known smooth MRI deformation, transfer labels and check physical landmark error. |
| [N4 bias correction](n4_known_gain/README.md) | Compare positive and Otsu masks when removing a known smooth gain from real MRI. |
| [Edge-guided Fast Marching](fast_marching_edge_speed/README.md) | Turn MRI gradients into speeds and compare two stopped fronts on the same source slice. |
| [Geodesic active contour](geodesic_fast_marching/README.md) | Refine a Fast Marching mask with an edge potential and compare before/after overlap with expert labels. |
| [Seeded region growing](region_growing_notebook/README.md) | Compare three growth methods from one MRI seed with a shared slice view and expert-label Dice. |
| [Vector region growing](vector_region_growing_notebook/README.md) | Fuse paired T1/T2 MRI channels and compare vector fits against a public atlas label. |
| [Morphology cleanup](morphology_notebook/README.md) | Close gaps in a grown T1 region, count components and compare before/after atlas overlap. |
| [CBCT spherical fiducial](fiducial_notebook/README.md) | Compare the equivalent radius from an Otsu mask with a sphere fit to 3D Canny edges. |
| [Segmentation consensus](segmentation_consensus_notebook/README.md) | Compare majority voting and STAPLE on three MRI estimates, with independent expert-label scoring. |
| [Segmentation boundary evaluation](boundary_evaluation_notebook/README.md) | Measure contour accuracy in mm on MRI and compare two Hausdorff definitions on an annulus. |
| [Landmark registration](landmark_notebook/README.md) | Recover a known rigid motion, exclude a perturbed landmark and replay onto the fixed MRI grid. |
| [B-spline deformation and Jacobian](bspline_notebook/README.md) | Recover a local MRI warp, replay its fitted field on expert labels and review a determinant map in the filmstrip. |
| [Inverse displacement round trip](inverse_displacement_notebook/README.md) | Verify a reverse field against the forward map, restore the MRI and expert labels, and review residuals. |
| [Composite MRI fitting and replay](composite_transform_notebook/README.md) | Save a fitted B-spline and translation chain and reopen it for single-pass replay on MRI and expert labels. |
| [Composite MRI landmark replay](composite_transform_notebook/README.md#review-physical-landmarks) | Map expert-label voxel centers to moving physical coordinates and review both slice overlays. |
| [PROTEAS MRI registration benchmarks](proteas_benchmark/README.md) | Recover known physical shifts across contrasts and visits, then compare held-out label Dice. |
| [Register and score medical labels](registration_toolblock/README.md) | Import a reusable registration ToolBlock and run paired cases with individual settings and a JSON report. |
| [Intensity refinement](intensity_registration_notebook/README.md) | Refine noisy MRI landmarks through three image resolutions and compare expert-label overlap. |

The metadata, geometry and label roundtrips have projects for cases **001**,
**003** and **004**. Start with `hippocampus_001.json` in any of those folders.
The other examples link to their own projects and expected results above.
Every project includes an attribution comment.

These are software interoperability/measurement demonstrations. The label example
uses supplied ground-truth labels as an input; it does not claim to segment a new
MRI scan or establish clinical performance.

From the repository root, run a case with:

```powershell
.\.venv\Scripts\opencv-dataflow-run.exe "examples/SimpleITK Tools/metadata_roundtrip/hippocampus_001.json"
```

Use `opencv-dataflow-api run <project> --profile debug --report <new-file.json>
--artifacts <new-directory> --summary` to collect detailed receipts and image review
previews. Native volumes are typed objects; **SimpleITK to OpenCV** provides a
reviewable 2D image without treating Z slices as color channels.

[`build_examples.py`](build_examples.py) regenerates nine projects and their
expectations from the pinned dataset subset. [SimpleITK contracts](../../docs/simpleitk.md)
and [medical roadmap](../../docs/simpleitk-roadmap.md).
