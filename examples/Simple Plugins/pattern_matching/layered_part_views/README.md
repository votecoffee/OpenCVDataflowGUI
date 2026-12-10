# Layered part across viewpoints

Open [project.json](project.json) and select **Run once**. Both matchers search
the same generated tray at the same score threshold. **One presentation**
finds five parts. **Three presentations** finds all six, using the same 2-D
datum in every view. The second frame is blank and should produce zero matches
in both blocks.

Select either matcher and open **Results** to see the datum, found and missing
edges, and the view used by the selected fit. The three-view matcher also
reports a zero-based `presentation` on accepted matches.

To try teaching, open **Train geometric recipe…** on **One presentation**. On
**Inspect**, open `assets/teach-left.png` as the scene image. Use **Place
teaching pose**, then click the datum near working pixel (53, 55), slightly
left of center. Zoom to place it accurately. The purple outline shows the
crop that will be learned. Use **Add presentation**, then repeat with
`assets/teach-right.png`. Both views use 0° in-plane rotation. For exact numeric
replay, clear any placed teaching pose and enter `53 55 0 1 1` in **Seed** with
**Show all** selected. The **Train** tab shows the aligned photographs and
edge models.

Choose **Compare on separate images…** and add `assets/holdout-tray.png` and
`assets/blank.png`. The tray has five paired detections and one found only
by the draft. Each presentation wins twice. The blank shows zero matches on
both sides. Purple rings mark detections with no close counterpart in the
other model. **Export comparison…** saves both recipes, the overlays and the
per-match datum shifts. The comparison searches the whole region. If you used
a numeric teaching seed, clear it before staging the full-frame recipe in a copy
of the project.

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

Select the tray in that comparison and choose **Edit expected datums…**.
Paste the [known X/Y locations](assets/interpolation-datums.txt) and set
tolerance to 2 source pixels. Both recipes find all six parts. The captured
views place two within tolerance and the intermediate views place all six
within tolerance. The exported report includes signed offsets and the
largest placement error.

In the **With intermediate views** trainer, turn on **Use intermediate views
to recover misses** to compare the recovery policy. Run the interpolation tray
with a result limit of six. The captured views reach six matches, so the
preview reports that both midpoints were skipped. Clear the checkbox to
compare the datum accuracy from allowing all views to compete.
