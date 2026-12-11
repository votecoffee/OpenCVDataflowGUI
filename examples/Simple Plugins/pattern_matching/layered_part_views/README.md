# Layered part across viewpoints

## Independent pitch and yaw

Open [pitch_yaw_project.json](pitch_yaw_project.json) and run the first
frame to find six layered parts at independently varied pitch and yaw.
**Pitch and yaw** uses one field with four learned motion modes.
The **Image results filmstrip** shows the fit overlay with green found edges,
red missing edges, and marked X/Y pose axes. The next frame is blank and
should yield zero matches. The trainer retains all eight aligned captures.

Open the trainer on **Pitch and yaw**, select **Compare on separate images…**,
and load [the labeled validation set](assets/pitch-yaw-validation.json).
Select **Run comparison** for **Rigid reference** and **Learned parallax**
fits with the saved training. The table reports how many of the six datums
land within tolerance. A blue diamond marks a fit at an individual mode limit.
A blue square marks a combination outside the joint coverage of the teaching
views with the individual modes still in range. Select the fit below the image
to see its bounds, joint gap and paired datum error. Choose **All fits** to
return to the full tray. **Export comparison…** saves both overlays and the
per-fit details.

At the example's 0.55 acceptance threshold, the learned field finds all six
parts within 2 source pixels. The rigid reference accepts zero. Both return
zero on the blank frame. The diamond on the lower-middle placement is **Fit 6**,
paired with datum 5. Modes 3 and 4 reach their lower bounds there, with a datum
error of 1.36 source pixels.

Four other placements lie outside jointly taught combinations while their
individual modes stay in range. The largest of those is **Fit 5** at about
1.70 training pixels RMS from the closest interpolation of the teaching views.

## Preview a capture with a full draft

Save a copy of [pitch_yaw_project.json](pitch_yaw_project.json) and open the
trainer on **Pitch and yaw**. On **Inspect**, open the
[pitch and yaw tray](assets/pitch-yaw-tray.png) as the scene and enter
`103 113 -4 1 1` as the **Seed** for its first part.

Select **Preview parallax capture…**. The new crop tracks about 84% of the
reference edges. The destination table shows the coverage tradeoff for all
eight slots. Select **Capture 8**, then **Capture 3** to compare their edge
overlays with the candidate. The gaps are measured in training pixels RMS
using the current field.

| Slot | Candidate gap | Existing gap after swap |
| --- | ---: | ---: |
| 8 | 1.17 | 6.06 |
| 3 | 1.35 | 1.81 |

The old view stays closer to the revised teaching set with slot 3. **Cancel**
keeps all eight original captures. Choosing **Replace capture 3** changes
just that slot. Use **Restore trained captures** to return to the saved set
before learning, or clear **Seed** and select **Learn parallax** to update the
field. If you learn from this crop, use a different tray for the next
separate-image comparison.

## Check capture coverage

Open [capture_coverage_project.json](capture_coverage_project.json) and
open the trainer on **Four teaching angles**. On **Train**, select
**Check capture coverage…**. The tool fits each aligned crop both with
its own edge tracks included and with them left out. The ±9° crops still
fit when omitted. The left-out +23° crop scores about 0.63 with a datum
shift of about 3.5 px. Its fixed-datum fit scores about 0.44 against the
0.55 cutoff. Select that row to compare the overlays and see which
learned limits it reaches.

**At taught pose** scores the left-out capture with its teaching alignment
held fixed. Select **Show left-out fit at taught pose** to compare that
overlay with the pose-adjusted fit.

## Replay the parallax comparison

Open [parallax_project.json](parallax_project.json) and select **Run once**.
**One parallax edge model** fits six previously unseen viewpoints from a
single trained edge set. Open **Results** to see its fitted projections, found
and missing edges, and datum pose. The next input is blank and yields zero
matches. The other matcher shows the historical captured-view fit.

When a deformation coordinate reaches its learned limit, the matcher
holds it there for steps that would push it outward and solves with the
remaining coordinates. Apply the same recipe to the held-out images to
see the fits and any reached limits.

To try a teaching-alignment check, open the trainer on **One parallax edge
model** and load `assets/interpolation-tray.png` in **Inspect**. Enter
`76 68 -3 1 1` in **Seed** and select **Add parallax sample**. This places
the teaching datum deliberately off target. The current field scores
about 0.18 at that pose and 0.90 after shifting the datum about 4.9 px.
In **Train**, switch from **Taught datum** to **Suggested datum** to inspect
the re-centered crop and its fixed-pose score. Switch back to compare the
two crops. **Learn parallax** uses the selected crop. The independent datum
label for this placement is at `72 71`. The suggestion reduces the datum
error from 5.0 to 0.19 pixels and raises the fixed-pose fit from 0.176 to 0.920.

Open the trainer on **One parallax edge model** and select either of its
saved captures on **Train**. The preview shows its aligned crop and the
tracked edges. Use **Remove selected capture** and teach a replacement to
try a new field. **Restore trained captures** returns to the original set
before staging. Save As carries the trained capture set into the new project.

To train the field yourself, open the trainer on **One presentation** in
[project.json](project.json). Open the two files `assets/teach-left.png` and
`assets/teach-right.png` on **Inspect**, one at a time. For each scene, use
**Place teaching pose** to click the same datum at (53, 55). The purple
outline shows the aligned crop. Select **Add parallax sample**, then open
**Train** and select **Learn parallax** once both samples have been added.
For exact placement, use `53 55 0 1 1` in **Seed** for each sample and clear
the seed before staging a full-frame recipe. Use **Compare on separate images…**
with [interpolation-validation.json](assets/interpolation-validation.json) to
check the datums on the six unseen views.

On **Train**, turn on **Cross-view support** to see which edges tracked most
consistently. Green edges tracked in all training images, including the
reference. Amber edges have less support and carry less weight in the fit.
During training, confirmed tracks are corrected to the measured subpixel edge
across the contour. Optical flow supplies their motion along the contour.
In completed result review, select a match and turn on **Parallax motion** to
see how far the edge locations moved relative to the datum. Magenta lines
connect the reference positions to the fitted ones. The summary reports
whether a mode reached its learned limit.

## Compare candidate teaching views

Open a fresh copy of [parallax_project.json](parallax_project.json) and use
**One parallax edge model**. On **Inspect**, open the
[+21° teaching view](assets/capture-yaw-21deg.png), set **Seed** to
`53 55 0 1 1`, and select **Preview parallax capture…**. The **Add to draft**
row shows a candidate gap of about 0.15 training pixels RMS. Cancel and
preview the [+30° teaching view](assets/capture-yaw-30deg.png) at the same seed.
Its candidate gap is about 1.98 pixels RMS, with 0.48 pixels RMS of
unexplained edge-normal motion.

Leave **Add to draft** selected and open **Trial on separate images…**.
Open the [+34° validation set](assets/capture-contribution-validation.json)
and select **Run comparison**. On this separate generated view, the
datum error falls from 3.55 to 0.45 source pixels and the fit score rises
from 0.605 to 0.829. Close the trial, select **Capture 1**, and reopen
**Trial on separate images…** to compare a replacement. The +34° image,
expected datum and tolerance are already loaded. Select **Run comparison**.
Close the trial to compare both rows in **Validation**. Each passes 1 of 1
labeled images with about 0.45 source pixels of datum error. Hover over
either summary to see the current model's result.
To keep the added view, choose **Add to draft** and
**Add capture**, clear **Seed**, then select **Learn parallax**. The final
**Compare on separate images…** opens with the same validation inputs.

### Check for overlapping draft captures

Start with a fresh copy of [parallax_project.json](parallax_project.json).
Add the [+29° view](assets/capture-yaw-29deg.png) and the
[+30° view](assets/capture-yaw-30deg.png) at the same `53 55 0 1 1` seed.
On **Train**, select the +29° crop. Its gap from the current field is
about 1.81 pixels RMS. Its gap from the other draft captures drops to
0.00 pixels RMS with +30° in the list. Select +30° to see that it still
adds about 0.18 pixels RMS beyond a draft containing +29°.

### Align a teaching datum using landmarks

Open [parallax_project.json](parallax_project.json) and select **One
parallax edge model**. Open the [+30° teaching view](assets/capture-yaw-30deg.png)
on **Inspect** and enter `57 52 0 1 1` as an approximate **Seed**.
Choose **Align teaching datum from landmarks…**.

Use the upper-left and lower-right corners of the base silhouette in the
same order on both crops. Their approximate crop coordinates are below.

| Crop | Landmark 1 | Landmark 2 |
| --- | --- | --- |
| Reference | (6, 12) | (89, 74) |
| Teaching capture | (7, 15) | (79, 77) |

With the reference marks in place, **Suggest capture landmarks** can
fill the teaching crop. Review both points against the base silhouette
and use **Undo point** to revise a mark before applying it.

Select **Use landmark datum** to move the teaching pose near the
generated datum at (53, 55). **Preview parallax capture…** shows tracking
with the corrected alignment before you add or replace a capture.
To keep the reference landmarks for later, clear the temporary **Seed**,
select **Stage recipe**, and apply the configuration. The reference
points reappear in the landmark editor after **Save As** and reopening.

### Realign a saved teaching crop

In a copy of [parallax_project.json](parallax_project.json), select a saved
capture on **Train** and choose **Realign selected capture…**. Use the same
two base corners shown above on the reference and saved crop. Open the
side-by-side preview with **Use landmark datum** and check the datum and
tracked edges. Darkened border pixels fall outside the saved crop after
alignment.

For the trial, set **Maximum results** to 8 on **Inspect** before opening
the realignment preview. This lets the trial check a count of 6 without
reaching the search cap. Before replacing the capture, use **Trial on
separate images…**. Add
[`interpolation-tray.png`](assets/interpolation-tray.png) with an expected count of
6 and [`blank.png`](assets/blank.png) with a count of 0. Run the comparison
to see the fit and count for both alignments. Close the comparison to see
the pass counts on the capture preview and decide whether to replace it.

To compare individual parts, choose **Open validation set…** and load
[`interpolation-validation.json`](assets/interpolation-validation.json).
It uses the six known datum locations from the generated tray. Run the
comparison and select a datum below the overlays to zoom both views to
the same part. The summary computes RMS error on datums matched by both
models and shows how many were returned on only one side.

To keep the realignment, choose **Replace capture**, **Learn parallax**,
and **Stage recipe**, then **Apply configuration**. Reopen the project to
review the adjusted crop again.

## Replay the captured-view comparison

Open [project.json](project.json) and select **Run once**. Both matchers search
the same generated tray at the same score threshold. **One presentation**
finds five parts. **Three presentations** finds all six, using the same 2-D
datum in every view. The second frame is blank and should produce zero matches
in both blocks.

Select either matcher and open **Results** to see the datum, found and missing
edges, and the view used by the selected fit. The three-view matcher also
reports a zero-based `presentation` on accepted matches.

To compare the older models in the trainer, open **Three presentations**, remove
both additional presentations, and choose **Compare on separate images…**.
Add `assets/holdout-tray.png` and
`assets/blank.png`. The tray has five paired detections and one found only
by the full three-view model when compared with the frontal reference.
The blank shows zero matches. Purple rings mark unpaired detections.
**Export comparison…** saves both recipes, the overlays and the per-match
datum shifts.

The images are generated and included under the repository license. The
teaching angles are 0° and ±23°. At ±24° in the replay, the three-view recipe
located both datums within 0.2 image pixels. The 12° part still had a 3.1 px
offset. These numbers describe this generated fixture.

## Between the captured viewpoints

Open [intermediate_project.json](intermediate_project.json) to compare the
three captured views with the same recipe plus two learned midpoints. The tray
shows six separate placements between the original angles. Both branches
should find six matches in the tray and zero in the blank. On this generated
tray, mean datum error fell from 2.31 px to 0.49 px.

To recreate the extra views, open the original project's **Three presentations**
trainer. On **Train**, choose **Add intermediate view…** and select Reference and
Presentation 2. Repeat with Reference and Presentation 3. Use **Compare on
separate images…** with the interpolation tray before applying. The overlays
show the same datum for every presentation, with the edges used by each fit.

In that comparison, choose **Open validation set…** and select
[interpolation-validation.json](assets/interpolation-validation.json).
It restores the tray, blank, [known X/Y locations](assets/interpolation-datums.txt)
and a 2 source-pixel tolerance. Both recipes find all six parts. The captured
views place two within tolerance and the intermediate views place all six
within tolerance. The exported report includes signed offsets and the
largest placement error.

In the **With intermediate views** trainer, turn on **Use intermediate views
to recover misses** to compare the recovery policy. Run the interpolation tray
with a result limit of six. The captured views reach six matches, so the
preview reports that both midpoints were skipped. Clear the checkbox to
compare the datum accuracy from allowing all views to compete.
