# Scale-space volume blobs

Install the `skimage` and `simpleitk` extras in the app environment.
Open [volume_blobs.json](volume_blobs.json) and press **Run Once**.
Both branches find one feature at voxel index **(20, 16, 12)**. The volume
has spacing of **(0.4, 0.7, 1.8)**, an origin of **(10, 20, 30)**, and a
90° in-plane rotation. The physical center is **(−1.2, 28.0, 51.6)**.

Inspect the **Blobs** output for the grid, center, and estimated radius along
each image axis in both voxel and physical units. The slice branch previews
the feature at Z index 12. Detection searches the whole volume.

The fixture was made for this project by OpenCVDataflowGUI contributors and
is distributed under the [MIT license](../../../LICENSE).
