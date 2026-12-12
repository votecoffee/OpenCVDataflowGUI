# Data and method notes

The depth inputs were generated for this example by rendering the first intersection of each calibrated camera ray with horizontal rectangular surfaces or a flat floor. The retained and occluded cases preserve the part at its original world coordinates. The occluded case adds a closer rectangular plane. The missing case removes the target's after-camera depth samples. The color images and overlays are generated illustrations of those same controls.

The diagnostic branch uses DataflowGUI's built-in **Warp RGB-D by camera pose** block and OpenCV's `warpFrame`. It renders a depth raster into the old viewpoint from observed samples. The projected case tests the old points along rays in the actual after view. [OpenCV warpFrame documentation](https://docs.opencv.org/5.0/main_modules/ptcloud_rgbd.html#warpframe)
