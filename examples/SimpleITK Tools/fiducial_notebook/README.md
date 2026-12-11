# Measure a spherical fiducial on cone-beam CT

Open [cbct_spherical_fiducial.json](cbct_spherical_fiducial.json) and run once
in Debug or Balanced. The left filmstrip panel shows the Otsu foreground.
The right shows the edges detected by Canny on the 3D volume. Both are
overlaid on the center slice of the same CBCT crop.

| Approach | Selected voxels | Radius (mm) | Fit residual (mm RMS) |
| --- | ---: | ---: | ---: |
| Otsu foreground volume | 684 | 2.459 | — |
| Canny edge fit | 198 | 1.990 | 0.140 |

The two **Measure a medical sphere** blocks report their centers in the
same calibrated physical frame. The Otsu path converts the occupied
foreground volume to the radius of a sphere with that volume. The Canny
path fits the centers of detected edge voxels. The numbers describe this
crop and the saved settings. Canny expects one isolated sphere in the
fit region. Try adjusting its thresholds or smoothing and inspect the
edge overlay and RMS before interpreting the radius.
[Block settings](../../../docs/simpleitk.md#measure-spherical-fiducials-in-3d).

## Attribution

The workflow adapts [SimpleITK Notebooks 33, Thresholding and Edge Detection](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/c977d45817884c8f9371987d5e06a391c2443edb/Python/33_Segmentation_Thresholding_Edge_Detection.ipynb)
(Apache-2.0). This project uses a separate fiducial crop from
Ziv Yaniv's *Localizing Spherical Fiducials in C-arm Based Cone-Beam CT*
dataset, the `phantom2_reconstruction.zip` asset at
[Zenodo DOI 10.5281/zenodo.4445444](https://doi.org/10.5281/zenodo.4445444)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The dataset accompanies the [Medical Physics paper](https://doi.org/10.1118/1.3233684).

`phantom2_fiducial.mha` is a modified excerpt. The original archive has
MD5 `158245046254df3af8060e95455fa476`. GDCM ordered its reconstruction
slices, then we cropped XYZ start `[37, 248, 92]` and size `[25, 25, 23]`.
The crop retains the physical grid and decoded intensity samples, using
Int16 storage and omitting the DICOM tags. Its SHA-256 is
`d7e8490217a7bc5e5f4be9bb4ae3df128a469f2d420c976321724082e7ab1fad`.
