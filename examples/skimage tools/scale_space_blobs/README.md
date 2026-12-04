# Scale-space blob detection

Open [scale_space_blobs.json](scale_space_blobs.json) and press **Run Once**.
The 16-bit panel contains three disks with radii of 7, 12, and 20 pixels.
The collection contains each center, native sigma, and estimated radius.
Result graphics draw the estimated outlines on the source image.

| Detector | Count | Radius estimates, in ascending size | Center error |
| --- | --- | --- | --- |
| Laplacian of Gaussian | 3 | 7.07, 11.31, 19.80 px | 0 px |
| Difference of Gaussians | 3 | 5.91, 11.45, 18.82 px | 0 px |
| Determinant of Hessian | 3 | 7.00, 13.00, 21.00 px | About 1.41 px |

The estimates depend on the filter's sampled scales. Each block checks that
at least three blobs are detected. Adjust the threshold, scales or selection
to see how the count changes.

The fixture was made for this project by OpenCVDataflowGUI contributors and
is distributed under the [MIT license](../../../LICENSE).
