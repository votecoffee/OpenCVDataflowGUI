# Custom tools

This category demonstrates project-defined algorithms, inspection/metrology
tools and integrations with libraries other than OpenCV or scikit-image.
Examples include flat-field/reference-shadow models, contrast and slanted-edge
measurements, trained shape patterns, region construction/transforms, controlled
distortion fixtures, LightGlue and Annoy. Check each README for dependencies.

The [complete custom-tool index](../README.md#custom-tools) lists these examples.
Native OpenCV operations and module workflows are under
[OpenCV tools](<../opencv tools/README.md>), while scikit-image examples are under
[skimage tools](<../skimage tools/README.md>). Guided editor/runtime tours are
under [Demos](../demos/README.md). Python plugin authoring examples remain in
[user_tools](../README.md#user-tools-and-plugins), and Simple Plugins keep their
[dedicated collection](<../Simple Plugins/README.md>).

[All examples](../README.md)

For external descriptor tensors, learned matching and explicit detector limits,
try [local features](local_features/README.md). The [SuperPoint v6 projects](superpoint_v6/README.md)
show trained extraction and planar matching with a known shift.

For real learned extraction, known transforms and separate PCB photographs,
try [DISK and LightGlue](disk_matching/README.md).

For ALIKED presets, native subpixel/fallback controls and matching local weights,
try [ALIKED and LightGlue](aliked_matching/README.md).

[L0 image smoothing](l0_smoothing/README.md) Compare SciPy and OpenCV DCT on a 16-bit step and narrow stripe.

[Trimap alpha matting](<trimap_matting/README.md>) Recover soft opacity from foreground and background seeds and compare against analytic truth.

For image measurements on a shared pixel or physical grid, try [profile resampling](profile_resampling/README.md).
For conditional motion-kernel estimation, separate validation and gated restoration, try [motion blur estimation](motion_blur_estimation/README.md).

[OBJ point-cloud interchange](cloud_obj_interchange/README.md) compares two
file formats for the same colored, oriented scan.

[Organized PCD interchange](organized_pcd/README.md) compares ASCII and binary
scans with missing pixels, color and normals.

[Organized depth mesh](organized_depth_mesh/README.md) shows how an axial
depth-jump limit changes which neighboring pixels are joined into triangles.

[Oriented cloud extents](oriented_cloud_extents/README.md) measures a
rotated cuboid and compares PCA with known fixture axes.

[Virtual point-cloud sections](cloud_sections/README.md) measures two
fixture-relative profiles on a stepped channel and verifies a gap.

[Surface measurement against a datum](cloud_datum/README.md) checks signed
height, peak-to-valley spread and grid coverage on three registered scans.

[Cloud inspection attributes](cloud_inspection_attributes/README.md)
traces intensity, confidence and source indices through measured-row operations.

[Point-cloud surface quality](cloud_surface_quality/README.md) estimates
oriented normals and curvature and reports sparse or ambiguous neighborhoods.

[Cylinder and bore measurement](cloud_cylinder/README.md) recovers metric shaft
and bore diameters from partial scans and shows the fit's supporting rows.

[Robust plane and sphere fitting](cloud_model_fitting/README.md) recovers
metric models and row-aligned residuals from two scans with known outliers.

[Normal-based cloud region growing](cloud_region_growing/README.md)
separates touching faces and isolates high-curvature seam rows.

[Euclidean cloud clustering](cloud_clustering/README.md) separates parts by
XYZ distance and filters components by point count and physical size.

[Point-cloud outlier rejection](cloud_outlier_rejection/README.md) compares density
rules and verifies retained corners and flange points on a colored PLY.

[Tiled radius filtering](tiled_cloud_radius/README.md) checks exact radius counts
across tile boundaries and preserves file order during export.

[Recorded point-cloud sequence](recorded_cloud_sequence/README.md) replays a
mixed-format recording and keeps each scan’s timestamp through batching.

[Voxel representatives](voxel_representatives/README.md) compare measured rows
and centroids in the same per-axis voxel grid.

[Point-cloud sampling](cloud_sampling/README.md) compares coverage at an
equal point budget and preserves the source cloud's row IDs.

[Perturbed point-cloud fixture](perturbed_cloud_fixture/README.md) verifies
sampling, pose recovery and tolerances against seeded scan ground truth.

[Scanner range image](scanner_range_image/README.md) rasterizes angular
returns with intensity, source IDs and a choice of return policy.

[Point-cloud octree queries](cloud_octree_query/README.md) check nearest and
radius results against known coordinates in a colored PLY.

[Time-of-flight depth cleanup](tof_depth_cleanup/README.md) flags low-confidence,
mixed-edge and isolated depth samples while preserving the raw exposure and true
depth step.

[Mesh interchange](mesh_interchange/README.md) compares topology and per-vertex
attributes on the same folded panel encoded as OBJ and PLY.

[Triangle mesh validity and measurement](mesh_validity/README.md) compares
area, volume and topology across three box fixtures.

[Mesh simplification for bounded review](mesh_simplification/README.md)
reduces a crowned panel and preserves its perimeter, cutout and retained attributes.

[Dimensional cloud comparison](cloud_dimensional_comparison/README.md) separates
measured defects from differences in scan coverage.

[Scan-to-mesh comparison](scan_mesh_comparison/README.md) distinguishes signed
surface deviations, open boundaries and points beyond the search radius.

[Registered scan merging](cloud_scan_merge/README.md) combines three posed clouds
and tests cross-scan overlap suppression and provenance.

[Classical multi-frame super-resolution](<multi_frame_super_resolution/README.md>) Reconstruct a 2× image from five shifted observations and measure error against bicubic and known truth.
[Run-length binary morphology](<run_length_morphology/README.md>) Compare sparse opening with dense OpenCV and check that the decoded result matches exactly.
[Spatial texture covariance](<spatial_texture_covariance/README.md>) Compare sliding patch covariance on normal and directionally defective textures.
