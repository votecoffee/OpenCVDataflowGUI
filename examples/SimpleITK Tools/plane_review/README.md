# Review four planes through a real MRI

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or Balanced.
Double-click the filmstrip result to compare the views. XY and XZ are on
the top row. YZ and oblique are on the bottom row.

![Four views of the MRI with expert label 1 in amber](four-plane-review.png)

For linked navigation, run in **Debug**, select the **Oblique plane** block
and click **Review linked volume slices…**. Click or scroll in a view to
move the linked crosshair. **Reset position** returns to the completed
plane's center voxel and leaves the display settings in place. The intensity
window and label toggle apply to all views.
[Viewer controls](../../../docs/simpleitk.md#browse-linked-slices).

All four planes pass through MRI voxel `[18, 37, 11]`, which has physical
coordinates `[-19, -38, 12]`. Each output is 97 × 97 pixels at 0.55 native
physical units per pixel. Amber shows expert label 1. The center pixel is
inside this label in all four planes.

Change **Rows** on **Choose a point in the expert label** to inspect a
different point, then rerun the graph. The review blocks have their own window
limits, label opacity, spacing and field of view controls. **Image** and
**Mask** expose the raw resampled intensities and the selected label mask.
[Parameters and pixel geometry](../../../docs/simpleitk.md#review-a-physical-plane-through-a-volume).

The original MRI and labels are from Medical Segmentation Decathlon Task04
Hippocampus, Vanderbilt University Medical Center and the MSD contributors,
under CC BY-SA 4.0.
[Dataset attribution and exact source hashes](../assets/msd_hippocampus/README.md).
