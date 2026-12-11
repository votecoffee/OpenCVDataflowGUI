# skimage tools project notes

Use the project link to locate the saved graph. The note identifies what the
graph inspects, measures or demonstrates and what result to review.

| Project | Inspects or measures | Purpose and expected result |
| --- | --- | --- |
| [skeleton_pruning/skeleton_pruning.json](<skeleton_pruning/skeleton_pruning.json>) | Thick binary trace with spur · Skeletonization and spur pruning | Pruning measures path length from an endpoint to a junction, counting cardinal steps as one pixel and diagonal steps as the square root of two pixels. |
| [skimage_region_properties/skimage_region_properties.json](<skimage_region_properties/skimage_region_properties.json>) | Original inspection fixture · Comprehensive region measurements | Compare counts, pixel centroids and topology against expected.json: the rectangle has 1200 pixels. The ring alone has Euler number zero. |
| [skimage_thresholding/skimage_thresholding.json](<skimage_thresholding/skimage_thresholding.json>) | Original inspection fixture · Multi-Otsu and advanced thresholding | The connected region block measures all classes, including zero. |
| [tsdf_mesh/tsdf_mesh.json](<tsdf_mesh/tsdf_mesh.json>) | Mesh from posed depth | The graph loads a synthetic, tilted surface observed from a calibrated camera pose and shows the reconstructed triangle wireframe. |
