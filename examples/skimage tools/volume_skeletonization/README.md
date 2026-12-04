# Volume skeletonization

Install the SimpleITK and scikit-image extras, open
[volume_skeletonization.json](volume_skeletonization.json), and run.
Compare **Tube center slice** with **Skeleton center slice**. Both show the
same XZ slice on the source grid. **Thin with Lee** processes the full volume.

The synthetic tube starts with **1,050 foreground voxels**. The skeleton has
**39 voxels** in one connected component and spans 17 Z slices. The block
outputs a binary volume, the skeleton voxel count, and Info with foreground
counts. Origin, orientation, spacing, and ticket follow the volume.

The repository contributors provide the synthetic tube under the MIT
license. [build_example.py](build_example.py) regenerates the project and its
volume in a fresh destination.
