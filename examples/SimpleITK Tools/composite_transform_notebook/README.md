# Fit and replay a composite MRI transform

The two projects use the bundled MRI and expert labels from Medical
Segmentation Decathlon case 001. The input graph applies a known local
deformation and then a global translation of **4, −3, 2 mm** to create
the moving volume.

## Replay the bundled record

Open [MRI composite replay](mri_replay_composite.json) and run once in
Balanced or Debug. The graph loads a [pinned transform record](hippocampus_001.composite.transform.json)
and applies its B-spline followed by its translation, with one
resampling pass per volume. It uses linear interpolation for intensities
and nearest neighbor for integer labels. Expert-label 1 Dice improves
from **0.248 to 0.950**.

Double-click the filmstrip result to compare the original, warped and
aligned MRI at slice 15.

![Original, warped, and aligned MRI slices, left to right](composite-preview.png)

## Review physical landmarks

Open [MRI landmark replay](mri_landmark_replay.json). Four voxel centers
from expert label 1 are converted to fixed physical coordinates and
mapped through the saved chain. All four land inside the moving image.
The graph also reports their fractional moving voxel indices.

The filmstrip shows the fixed and moving planes side by side. Cyan
markers identify the three points within 0.5 mm of each plane. The
fourth point remains in the coordinate output on a different slice.
Run in **Debug**, then open **Review linked volume slices** on either
review block to move among the captured XY, XZ and YZ planes.

![Fixed and moving MRI planes with cyan landmark markers and amber label overlays](landmark-preview.png)

[Physical point and plane settings](../../../docs/simpleitk.md#map-physical-landmarks-through-a-saved-transform).

## Fit another record

1. Open [MRI composite fitting](mri_fit_composite.json) and save a working
   copy before running it. The graph fits the fixed-to-local B-spline and the
   local-to-moving translation in separate isolated workers. The estimated translation is approximately **−4, 3, −2 mm**.
2. **Compose the two physical mappings** combines the two fitted records
   in point traversal order. **Write a new transform record** creates
   `fitted-mri-chain.transform.json` alongside the working copy and reports
   its SHA-256. Choose a fresh output name for another fit.
3. To try that fit in the replay graph, save a replay copy in the same
   working folder. Set **Load the verified transformation chain** to the
   new filename and the SHA-256 reported by the save block.

[Transform order and settings](../../../docs/simpleitk.md#compose-medical-transforms-for-one-resampling-pass).

The MRI, labels and previews are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The source is MSD Task04 Hippocampus, Vanderbilt University Medical Center
and the MSD contributors. The previews use windowed and transformed
slices with review overlays, enlarged for display.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
