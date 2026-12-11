# Review a saved OpenCV pinhole calibration

Open [mono_calibration_file.json](mono_calibration_file.json) and click **Run**.
The graph reads a [native YAML calibration](assets/checkerboard.yml) and
shows its three fitted views.

- **Board fixed** shows the optical centers and viewing directions in the
  board frame. **Camera fixed** shows where the target appeared in each view.
- Open either **Cloud** output in Flyaround to orbit it. Each pose scene
  also has a rendered image for a fixed preview. Set **View number** to
  1–3 to isolate a view, or zero for the complete set.
- Inspect **Fit report** for board-to-camera rotation vectors in radians,
  translations and per-view RMS errors. **Info** includes the imported file
  digest and any saved board grid. The board outline here spans 150 × 100 mm
  between its outermost inner corners.

## Use your own file

Find **Load OpenCV pinhole calibration** (`input.opencv_calibration`) under
OpenCV calibration. Select a YAML, XML or JSON file with the pinhole field
names emitted by OpenCV's [calibration sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/cpp/calibration.cpp).
Set **Units** to the units used for the original target. Translations and
grid values keep their original scale. A file with only intrinsics emits
**Calibration**. To show poses, include `extrinsic_parameters` and
`per_view_reprojection_errors` (the C++ sample's `-oe` option), and connect
both **Calibration** and **Fit report** to **View fitted camera and board
poses**. The importer accepts up to 64 poses and files up to 2 MiB.

The fixture and [known poses and image points](assets/reference.json) were
generated for this example and are MIT-licensed. They support offline
verification of pose direction and reprojection. The example adapts
[OpenCV's monocular calibration visualizer](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/visualize_mono_calibration.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). Its scene is
a Dataflow point cloud that can also be wired to **Save PLY / PCD point cloud**.
