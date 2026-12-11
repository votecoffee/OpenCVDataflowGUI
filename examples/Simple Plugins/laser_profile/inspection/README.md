# SimpleLaserProfile: inspection

Open a project below in OpenCVDataflowGUI. The app loads its Simple Plugin automatically.

| Project | Output |
| --- | --- |
| [Real WLI 1](real_wli1.json) | 110 fitted visible line segments across the original photograph |
| [Real WLI 2](real_wli2.json) | 127 fitted visible line segments |
| [Real WLI 3](real_wli3.json) | 131 fitted visible line segments |
| [Real WLI 4](real_wli4.json) | 87 fitted visible line segments |
| [Calibrated multiple lines](calibrated_multiline.json) | Three simulated laser planes and six 3D polylines, a sparse depth map and a Flyaround cloud |
| [Calibrated missing](calibrated_missing.json) | No returns |
| [Calibrated step](calibrated_step.json) | Single calibrated stripe measuring a known step |
| [Calibrated unavailable](calibrated_unavailable.json) | Missing, competing and saturated returns |
| [Geometry rejected](geometry_rejected.json) | Invalid triangulation with a deliberate wrong plane |
| [Graphics off](graphics_off.json) | Single-stripe numerical results with optional graphics off |

Run a WLI project and select **Output / overlay** for the fitted lines on the
original image. **lines_2d** contains the numerical polylines in source pixels.
Colors help distinguish saved fragment guides. A color change or gap can occur
within one projected stripe. Broad flares and unresolved returns leave gaps.
The WLI projects estimate centers of thin clipped peaks for pixel review. The
WLI release supplies images and centerlines, with no camera calibration or
individual laser-plane calibration for these four files.

Open **Calibrated multiple lines** and select **Cloud / cloud** for Flyaround,
or **Depth / depth** for axial Z in meters on the original camera grid. At each
of three laser planes the known surface steps from 0.800 m to 1.000 m. The
break stays empty in both the depth raster and **lines_3d**. Each guide uses
a separate sealed laser plane with the same camera calibration.

The original single-ROI evaluations remain in the
[development guide](../dev/README.md). The four original JPEGs are reused
byte-for-byte. The full-frame guides and fitted lines are derived from those
images. [WLI-Set v3 attribution and CC BY 4.0 terms](../dev/DATASET_CREDITS.md)
