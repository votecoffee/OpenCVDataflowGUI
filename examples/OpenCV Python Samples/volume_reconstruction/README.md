# Compare three OpenCV TSDF volumes

Open [volume_reconstruction.json](volume_reconstruction.json) and click
**Run**. Three original RGB-D captures of a painted step feed one batch.
Every branch uses the same camera intrinsics, measured depth and
camera-to-world poses. Open any **Cloud** output in Flyaround to compare
the surfaces. The step is 150 mm high in the world Z direction.

| Branch | What to inspect |
| --- | --- |
| **Fixed depth TSDF** | A fixed-volume point cloud and a metric depth raycast from a new camera. |
| **Sparse HashTSDF** | A point cloud grown within the block limit. **Report** shows the allocation and integration decisions. |
| **Fixed ColorTSDF** | A colored point cloud and a color raycast from the same new camera as the depth branch. |

The two raycasts have a shared 96 × 72 target grid. Use **Valid mask** when
measuring raster output. The reference uses camera Z rather than distance
along the ray. **Extract posed depth frames** takes one packed RGB-D view
or a batch, preserves the individual depth tickets, and emits the camera
poses in the same order. To use your own captures, align color to depth,
provide undistorted intrinsics for the acquisition grid, and use metric
poses in one named world frame.

The two painted planes are at world Z = 0.940 and 1.090 m. Away from the
step boundary, 95% of sampled surface points were within 7 mm of their
reference plane for both fixed volumes and within 15 mm for HashTSDF.
The corresponding depth raycasts stayed within 13 mm at the 95th percentile.
ColorTSDF retained both original RGB values in the tested interiors.
See [analytic reference](assets/surface_truth.json).

The synthetic input captures and reference are MIT-licensed.
Adapted from [OpenCV's volume reconstruction sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/volume.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). The sample graph
uses the app's point-cloud and calibrated raycast outputs for review.
