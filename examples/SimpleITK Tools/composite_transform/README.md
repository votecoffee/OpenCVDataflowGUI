# Replay a saved composite MRI transform

Open [hippocampus_001.json](hippocampus_001.json) and run once. The graph
uses the existing [B-spline example's known local
deformation](../bspline_registration/README.md) and adds a known global
4, −3, 2 mm translation to the MRI and expert labels.

**Load the verified affine and B-spline chain** loads a record with a
fitted B-spline followed by a fitted translation. The two resamplers
apply the same chain once per image. The MRI uses the recorded linear
interpolation and the labels use nearest neighbor. Label 1 Dice rises
from **0.248** to **0.950**. Open the moving and aligned review blocks
to see the same slice before and after alignment.

To make a new record, fit the local deformation as in the B-spline
example. Fit the global translation with the locally warped image as
the fixed input and the globally shifted image as the moving input.
Wire the B-spline **Transform record** to **First** and the translation
record to **Second** on **Compose medical transforms**. Save the result
to a new JSON file.
[Transform composition guide](../../../docs/simpleitk.md#compose-medical-transforms-for-one-resampling-pass).

## Review physical landmarks

Open [landmark_review.json](landmark_review.json) and run it in Debug.
The graph converts four expert-label voxel centers into fixed physical
coordinates, applies the same saved chain, and displays the corresponding
points on the moving MRI. All four are inside both image grids. Three
fall within 0.5 mm of the selected plane on each volume. The fourth
belongs to a different slice and stays available in the points output.
Open **Physical landmarks** in either review block's results, or open
**Review linked volume slices** to move through the landmark positions.
[Physical point mapping guide](../../../docs/simpleitk.md#map-physical-landmarks-through-a-saved-transform).

The original MRI and expert annotation are from Medical Segmentation
Decathlon Task04 Hippocampus, Vanderbilt University Medical Center and
the MSD contributors, under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
