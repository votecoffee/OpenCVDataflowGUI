# Register a known MRI deformation with Demons

Open [demons_known_mri_deformation.json](demons_known_mri_deformation.json)
after installing the SimpleITK extra, then click **Run**. Open the filmstrip
image or the **Review** output on the registration block. Fixed intensities
are magenta and aligned moving intensities are green. Matching intensities
appear gray.

The fixed image and expert labels come from a real hippocampus MRI. The
moving images apply a controlled smooth displacement of up to 2.4 mm along
the image's X axis. The known displacement depends on Y and Z, so the
inverse is available analytically. The fitter receives only the intensity
images. A separate branch applies its field to the moving labels with
nearest-neighbor interpolation and compares them with the original labels.

| Check on case 001 | Before | After |
| --- | ---: | ---: |
| Anterior Dice | 0.860 | 0.989 |
| Posterior Dice | 0.789 | 0.996 |
| Mean error at five known landmarks | 1.989 mm | 0.059 mm |

The after branches expect Dice of at least 0.96 for this controlled replay.
The scores describe recovery of a known warp on this one scan.

## Use the blocks in another project

**Register medical images with Demons** (`sitk.register_demons`) takes
scalar fixed and moving images on the same calibrated physical grid.
Prealign the images before fitting. Use corresponding intensity scales.
You can choose classic, symmetric, fast symmetric or diffeomorphic Demons.
Set the coarse-to-fine **Shrink factors**, **Smoothing sigmas**, and
**Iterations**. A schedule of `[1]` and `[0.0]` fits at full resolution
only. The accumulated-field and update-field sigmas are in voxels at each
level. The smoothing sigmas for the input pyramid are in physical units.
A wired initial field can seed the fit.

Wire **Displacement** into **Resample with a medical displacement field**
(`sitk.apply_displacement`) to reuse the same fit with a moving image or
label map. The field samples physical vectors on the fixed grid and points
into the moving grid. A field with recorded provenance checks the moving
image's geometry. For a raw field loaded from disk, supply vectors in that
same direction. Nearest neighbor keeps label IDs. Linear interpolation
suits intensity images. The **Info** output reports fit metrics for each
scale. Hide **Review** to skip rendering the display slice.

Adapted from [SimpleITK Notebook 66, Registration Demons](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/c977d45817884c8f9371987d5e06a391c2443edb/Python/66_Registration_Demons.ipynb)
under [Apache-2.0](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/c977d45817884c8f9371987d5e06a391c2443edb/LICENSE).
The original fixed files are from [MSD Task04 Hippocampus](../assets/msd_hippocampus/README.md),
crediting Vanderbilt University Medical Center and the Medical Segmentation
Decathlon contributors. [Moving MRI](assets/moving_mri.mha) and
[moving labels](assets/moving_labels.mha) are controlled derivatives of the
same CC BY-SA 4.0 assets. The moving MRI uses linear interpolation and the
moving labels use nearest neighbor. The graphs and application code are
project-authored.
