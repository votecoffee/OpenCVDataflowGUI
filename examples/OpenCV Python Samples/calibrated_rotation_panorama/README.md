# Panorama from calibrated camera rotation

Open [the saved project](calibrated_rotation_panorama.json) and run once.
The project uses two [synthetic pinhole views](<../../opencv tools/rotating_panorama/README.md>)
with a 36° relative yaw at one optical center. **Calibrated views side by side**
shows both inputs. The main output is **Stitch with reference pixels preferred**.

1. **Invert world-to-moving rotation** and **Compose moving into reference rotation**
   derive the relative pose from the saved world-to-camera poses.
2. **Convert calibrated rotation to pixel warp** calculates
   `H = K_reference × R_relative × inverse(K_moving)`.
   Its output includes the source and target image sizes.
3. **Stitch image pair** uses the reference for overlapping pixels and
   retains the moving view where it adds coverage. Its canvas expands to
   show both visible footprints. Inspect **Coverage**, **Overlap**, and
   **Layout** to see where the views contribute.

The fixture uses focal lengths of 420 pixels and a principal point at
(240, 180) in each 480 × 360 image. Use intrinsics for the undistorted grids.
A camera translation introduces depth-dependent parallax, so the rotation
homography requires a shared optical center. A view that crosses the
reference camera's horizon also requires a different projection.

Adapted from the [OpenCV rotating-camera tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/features/Homography/panorama_stitching_rotating_camera.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
This graph uses the repository's generated texture and sizes the output to cover
both images.
