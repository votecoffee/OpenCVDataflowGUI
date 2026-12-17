# Lap seam

Open [project.json](project.json) and click **Run once**. The app loads the
bundled SimpleWeld and calculates a nominal torch path for a 180 mm lap seam.
Open the block's `preview` output in Flyaround to see its approach, pass and
retract. The `timeline` output shows nominal process timing.

## Compare saved plans

1. Select **Lap seam**, then open **Results → Review saved MoveIt plan…** in the
   block inspector. Click **Open plan and recipe…**.
2. Choose [review-checked.json](assets/review-checked.json), then
   [recipe.json](recipe.json). Select **weld** in the phase table to isolate
   the cyan torch path. The **Retimed gas and arc** tab shows the example's
   11.3 s cycle with the arc on from 2.0 to 10.0 s.
3. Repeat with [review-blocked.json](assets/review-blocked.json) and the same
   recipe. The `weld` row shows 40.0%. Flyaround marks the requested path and
   blocker in red and the last returned point in yellow. The timing tab is
   disabled because the receipt has no complete schedule.
4. Use **Export review…** to save the original recipe and receipt, the
   selected Flyaround cloud and the process image when available. The dialog
   stays on its captured run until you click **Capture latest completed run**.

The supplied review files are generated from the nominal poses to demonstrate
the two outcomes offline. Their timings and blocked path are illustrative.
The reviewer checks the original recipe bytes and the completed nominal
layout against each receipt. All review steps run offline.

[MIT license](LICENSE).
