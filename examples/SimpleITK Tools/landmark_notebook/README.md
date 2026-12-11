# Recover a known MRI motion from landmarks

Open [mri_rigid_landmarks.json](mri_rigid_landmarks.json) and run once in
Debug or Balanced. The filmstrip shows the moved MRI on the left and the
MRI resampled onto the fixed grid on the right.

1. **Apply a known half-turn and shift to MRI** rotates around the center of
   the 3D grid and offsets the image by 2 mm along physical Z.
2. **Fit a rigid transform with four trusted pairs** fits ordered physical
   landmarks. The deliberately displaced fifth pair has zero weight. Its
   5 mm residual stays visible in **Residuals**.
3. The grid-bound **Transform record** goes to both resamplers. The label branch
   uses **Nearest** and recovers the expert label image exactly. Dice for label 1
   goes from **0.000 to 1.000** on this known transform.

The landmark pairs are calculated from the imposed motion. This is a
controlled registration replay. Try giving the fifth pair a weight and
compare the residuals and final overlay. To reuse the fit, connect
**Transform record** to **Save medical transform record** with a new JSON
path. **Load medical transform record** verifies the stored revision and
allows replay on the recorded fixed and moving grids.

This graph follows the workflow in the [SimpleITK Landmark Registration example](https://simpleitk.readthedocs.io/en/v2.5.7/link_LandmarkRegistration_docs.html).
The original images are from Medical Segmentation Decathlon Task04
Hippocampus case 001, Vanderbilt University Medical Center and the MSD
contributors (CC BY-SA 4.0). All moved images are generated during the run.
[Data attribution and source hashes](../assets/msd_hippocampus/README.md).
