# SimpleITK example coverage

Use the [official examples](https://github.com/SimpleITK/SimpleITK/tree/359b1c5a1b703a283e589a43cfb7429486ac288c/Examples)
at SimpleITK 2.5.7 and the [Python notebook collection](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/tree/c977d45817884c8f9371987d5e06a391c2443edb/Python)
as source indexes. The [rendered notebook index](https://insightsoftwareconsortium.github.io/SimpleITK-Notebooks/#python)
gives the lesson sequence. This is a workflow map for the imaging tasks that
fit a saved graph.

| Upstream topic | Example or next step |
| --- | --- |
| Image basics, metadata, viewing and reading | [MRI-to-OpenCV metadata roundtrip](metadata_roundtrip/README.md) covers image read, geometry, intensity windowing and viewing. |
| Medical image file metadata | [Verified MRI sidecars](metadata_sidecar/README.md) compare native header fields with exact restored tags and geometry. |
| Resampling and transformations | [Physical geometry roundtrip](geometry_roundtrip/README.md) covers crop and resize with geometry recovery. See the [medical roadmap](../../docs/simpleitk-roadmap.md#m4--registration-and-reusable-medical-applications) for native transforms. |
| Segmentation evaluation, notebook 34 | [MRI consensus](segmentation_consensus_notebook/README.md) compares majority vote and STAPLE with expert-label overlap. [Label roundtrip](label_roundtrip/README.md) measures a controlled label change. |
| Surface-distance evaluation, notebook 34 | [MRI and annulus comparisons](boundary_evaluation_notebook/README.md) report physical surface errors and show where the foreground and boundary definitions of Hausdorff differ. |
| Watersheds, notebook 32 | [Compare levels and markers](watershed_notebook/README.md) demonstrates automatic basin suppression, labeled seeds and overlay review. |
| DICOM metadata and series reader | The [acquisition milestone](../../docs/simpleitk-roadmap.md#m2--acquisition-metadata-persistence-and-volume-review) tracks the dedicated series reader and metadata workflows. Series export is a separate acceptance item. |
| N4 Bias Field Correction | [MRI with an imposed gain](n4_known_gain/README.md) compares positive and Otsu fitting masks and reports full-resolution error against the original. |
| Fast Marching Segmentation | [Edge-guided MRI fronts](fast_marching_edge_speed/README.md) maps gradients to speeds, compares stopping times, and verifies arrival maps. |
| Level-set segmentation, notebook 31 | [Geodesic contour on MRI](geodesic_fast_marching/README.md) refines a seeded mask with a shared edge potential and measures before/after Dice. |
| Region growing, notebook 30 | [Scalar MRI growth](region_growing_notebook/README.md) compares three methods. [Vector MRI growth](vector_region_growing_notebook/README.md) uses the notebook's paired T1/T2 data and seed, with an atlas overlap check. |
| Region-growing cleanup, notebook 30 | [MRI closing and component review](morphology_notebook/README.md) follows the notebook's scalar confidence grow and 3D binary closing with atlas overlap and component measurements. |
| Thresholding and edge detection, notebook 33 | [CBCT fiducial measurement](fiducial_notebook/README.md) compares the radius from Otsu foreground volume and from a 3D Canny sphere fit. |
| Landmark Registration and Notebook 21 resampling | [Known rigid MRI motion](landmark_notebook/README.md) fits paired physical landmarks and replays the fit on MRI and integer labels. |
| Intensity registration, notebook 60 | [MRI landmark-seeded refinement](intensity_registration_notebook/README.md) compares a starting affine with a multiresolution fit and replays both on expert labels. |
| ImageRegistrationMethodBSpline1 | [Known MRI deformation](bspline_notebook/README.md) fits a B-spline to MRI intensities, tests expert-label replay and maps the determinant over the fixed grid. |
| Inverse displacement fields | [MRI round trip](inverse_displacement_notebook/README.md) verifies a reverse field voxel by voxel on an explicit target grid. See also [SimpleITK 2.5.7's native inverse filter](https://simpleitk.org/doxygen/v2_5/html/classitk_1_1simple_1_1InvertDisplacementFieldImageFilter.html). |
| Composite transforms | [MRI fitting and replay](composite_transform_notebook/README.md) applies a saved B-spline and translation in one resampling pass per volume. |
| Physical landmarks and transforms | [MRI landmark replay](composite_transform_notebook/README.md#review-physical-landmarks) maps fixed voxel centers into a moving volume and filters markers by distance to the review plane. |
| Multimodal and longitudinal registration | [PROTEAS MRI benchmarks](proteas_benchmark/README.md) test intensity-only fitting against a known translation and held-out labels. |
| Demons registration, notebook 66 and official Examples 1/2 | [Known MRI deformation](demons_notebook/README.md) compares label overlap and physical landmark error, with a coarse-to-fine fit and reusable displacement field. |

Follow the [SimpleITK Tools gallery](README.md) for the projects available in
your checkout. Name the upstream lesson and revision in each adaptation. Keep
the data source and its reuse terms with the example, along with an expected
image, geometry or quantitative result.
