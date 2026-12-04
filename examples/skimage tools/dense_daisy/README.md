# Dense DAISY descriptor matching

Open [dense_daisy.json](dense_daisy.json) and press **Run Once**. Each
branch keeps 63 interior grid centers and produces a 78-value descriptor
at each center. The train texture is translated 12 pixels right and down.
The matcher and evaluator check all 63 correspondences against that shift.

The result overlay marks the retained grid positions and draws the
histograms for the selected descriptor row. The **Features** output
includes the original grid shape, spacing, and row indices for the points
that survive the region selection.

The fixtures were made for this project by OpenCVDataflowGUI contributors
and are distributed under the [MIT license](../../../LICENSE).
