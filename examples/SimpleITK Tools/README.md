# SimpleITK Tools

Medical-image and volume examples for the separate **SimpleITK** toolbox group.
Install `python -m pip install -e ".[simpleitk]"` in the application's environment.
Open any project normally; no additional Python plugin file is needed.

The shared assets contain **three public MRI cases and their expert segmentations**
from Medical Segmentation Decathlon Task04 Hippocampus. Images/labels are original,
unaltered NIfTI files, licensed **CC BY-SA 4.0**. Code/project authoring is MIT;
the dataset assets retain their own license. [Attribution and source hashes](assets/msd_hippocampus/README.md).

## Real MRI projects

| Folder | Projects and review points |
| --- | --- |
| [Read paired DICOM MRI series](dicom_series/README.md) | Select two Series Instance UIDs from a shared folder and review physically ordered volumes. |
| [Replay paired MRI cases](volume_replay/README.md) | Use Run All with paired images and labels, filename tickets and per-case overlap. |
| [Replay and assemble overlapping MRI tiles](tiled_mri/README.md) | Read eight native tiles with clipped halos, or threshold the tiles and assemble a complete volume. |
| [Replay cryo-EM tiles from MRC and VTK](cryo_em_tiles/README.md) | Read the same density crop with bounded tiles and reconstruct it on the original grid. |
| [Replay BOLD fMRI time frames](fmri_time_frames/README.md) | Select 3D frames with a stride and inspect their acquired time coordinates. |
| [Restore medical metadata from a verified sidecar](metadata_sidecar/README.md) | Compare a NIfTI header read with the same pixels and the original tags restored from verified JSON. |
| [Benchmark registration on PROTEAS MRI](proteas_benchmark/README.md) | Recover known shifts across contrasts and visits, then score the held-out labels. |
| [Register and score medical labels](registration_toolblock/README.md) | Import a typed registration ToolBlock and replay a paired-volume batch with per-case scores. |
| [Inspect an MRI volume](mri_processing/README.md) | Start here to compare native previews of an original scan, Gaussian smoothing and an intensity mask. |
| [Resample MRI labels](reference_resampling/README.md) | Use a physical affine and its inverse to check nearest-neighbor label preservation on the MRI grid. |
| [Locate points on an MRI](physical_coordinates/README.md) | Convert voxel centers and subvoxel positions to physical points and back, with bounds checks. |
| [Review four MRI planes](plane_review/README.md) | Compare three orthogonal views and one oblique view with the expert label overlaid, then navigate them in a linked viewer. |
| [Measure expert MRI labels](label_statistics/README.md) | Measure the two annotated structures and drive an MRI plane review with a measured centroid. |
| [Compare MRI label boundaries](label_boundaries/README.md) | Check a known shift against expert labels using overlap, boundary distances and volume error. |
| [Clean up an MRI label volume](volume_morphology/README.md) | Compare physical-radius binary opening, voxel-radius grayscale closing, and component cleanup on a real MRI. |
| [Grow a region from an MRI seed](seeded_region_growing/README.md) | Compare three native region-growing methods from one physical seed and inspect overlap with the expert label. |
| [Trace arrival times from an MRI seed](fast_marching/README.md) | Use an intensity-defined speed image and review the section reached by a time limit. |
| [Evolve an MRI contour toward edges](geodesic_contour/README.md) | Initialize from fast marching, inspect the evolved contour and measure overlap against expert labels. |
| [Split MRI intensities into classes](multi_otsu/README.md) | Compare the thresholds and counts from whole-volume and masked Multi-Otsu fits. |
| [Select expert MRI labels](label_selection/README.md) | Keep anterior label 1, isolate the posterior region by exclusion, and compare both on the same MRI slice. |
| [Mask MRI intensities](apply_mask/README.md) | Apply complementary rules to the same expert label map and inspect the retained raw MRI values. |
| [Fuse MRI label maps](label_voting/README.md) | Vote on three deliberately shifted label maps and compare fused labels and disagreement on the MRI. |
| [Compose MRI label maps](label_composition/README.md) | Rebuild the expert annotation from binary masks and review conflicts from a shifted mask. |
| [Correct MRI intensity bias](n4_bias_correction/README.md) | Fit a masked N4 field on a smaller grid and review original and corrected intensities at the same scale. |
| [Compare MRI smoothing methods](anisotropic_diffusion/README.md) | Compare native gradient diffusion and Gaussian smoothing on the same physical MRI plane. |
| [Compare bilateral and median MRI smoothing](bilateral_median/README.md) | Review filters with physical distance and voxel neighborhood controls, using a common MRI display window. |
| [Compare MRI derivative responses](image_derivatives/README.md) | Review gradient magnitude, signed Laplacian and LoG on one physical MRI slice. |
| [Recover a known MRI translation](translation_registration/README.md) | Estimate a physical shift and reuse the transform to resample the shifted expert labels. |
| [Recover a known rigid MRI transform](rigid_registration/README.md) | Fit a 3D rotation and translation, then measure expert-label overlap before and after. |
| [Recover a known MRI similarity transform](similarity_registration/README.md) | Recover a uniform scale change along with rotation and translation. |
| [Refine a known MRI affine transform](affine_registration/README.md) | Use a similarity fit to start affine registration and recover different axis scales and shear. |
| [Start MRI registration from landmarks](landmark_registration/README.md) | Convert voxel landmarks to physical points, fit a weighted transform and refine it from intensities. |
| [Register a larger MRI shift from coarse to fine](multiresolution_registration/README.md) | Compare a single-resolution fit with a three-level pyramid, then verify label recovery. |
| [Replay a saved MRI transform](saved_transform_replay/README.md) | Reload a verified fit and reproduce intensity and label alignment without running registration. |
| [Replay a saved composite MRI transform](composite_transform/README.md) | Reuse the exact B-spline fit and global shift in one pass for MRI intensities or labels. |
| [Map MRI landmarks with a saved transform](composite_transform/README.md#review-physical-landmarks) | Project mapped landmarks on the moving MRI and compare the reference slice. |
| [Recover a local MRI deformation](bspline_registration/README.md) | Fit a B-spline and reuse its displacement field to align expert labels. |
| [Inspect MRI deformation quality](jacobian_diagnostics/README.md) | Review local compression and expansion on a determinant slice and on the original MRI. |
| [Invert a known MRI displacement](inverse_displacement/README.md) | Validate reverse mapping at every voxel and reuse it for label recovery. |
| [metadata_roundtrip](metadata_roundtrip/README.md) | Window an MRI volume, process a slice in OpenCV, remerge tags and inspect recovered physical metadata |
| [geometry_roundtrip](geometry_roundtrip/README.md) | Crop/resize an MRI slice and reconstruct the correct physical origin, spacing and direction |
| [label_roundtrip](label_roundtrip/README.md) | Process one expert-label slice, reinsert it, then compare against the original labels using Dice/Jaccard |

Each roundtrip folder has projects for cases **001**, **003** and **004** and
independent expected measurements. The example slice index shows the largest
cross-section in the supplied labels. Every MRI project includes an attribution
comment.

The label roundtrip demonstrates interoperability and measurement using supplied
expert labels. Use it to check reassembly and agreement on the original grid.

## Synthetic volume projects

| Folder | Projects and review points |
| --- | --- |
| [Random walker volume](random_walker_volume/README.md) | Segment a synthetic anisotropic volume and measure overlap against known labels. Also uses `.[skimage]`. |
| [Morphological active contour volume](morphological_contour_volume/README.md) | Compare region-driven and geodesic contours and measure Dice on an anisotropic grid. Also uses `.[skimage]`. |
| [SLIC supervoxels](slic_volume/README.md) | Fit labels inside a calibrated volume mask and inspect a label and boundary slice. Also uses `.[skimage]`. |
| [Morphological reconstruction volume](reconstruction_volume/README.md) | Compare face-only and corner-inclusive propagation on a calibrated volume. Also uses `.[skimage]`. |
| [Convex hull volume](convex_hull_volume/README.md) | Examine the material added between two blocks on an anisotropic voxel grid. Also uses `.[skimage]`. |

From the repository root, run a case with:

```powershell
.\.venv\Scripts\opencv-dataflow-run.exe "examples/SimpleITK Tools/mri_processing/hippocampus_001.json"
```

Use `opencv-dataflow-api run <project> --profile debug --report <new-file.json>
--artifacts <new-directory> --summary` to collect detailed receipts and image review
previews. Debug and Balanced automatically display the middle Z slice of native
volume outputs. Use **SimpleITK to OpenCV** to select a slice or send its pixels
to an OpenCV block.

[`build_examples.py`](build_examples.py) regenerates nine projects and their
expectations from the pinned dataset subset. [SimpleITK contracts](../../docs/simpleitk.md)
and [medical roadmap](../../docs/simpleitk-roadmap.md).
