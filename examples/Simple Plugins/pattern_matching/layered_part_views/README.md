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
**Inspect**, open `assets/teach-left.png` as the scene image. With **Show all**
selected, enter `53 55 0 1 1` in **Seed** and use **Add presentation**. Repeat
with `assets/teach-right.png`. The **Train** tab shows the aligned photographs
and edge models.

Choose **Compare on separate images…** and add `assets/holdout-tray.png` and
`assets/blank.png`. The tray has five paired detections and one found only
by the draft. Each presentation wins twice. The blank shows zero matches on
both sides. Purple rings mark detections with no close counterpart in the
other model. **Export comparison…** saves both recipes, the overlays and the
per-match datum shifts. The comparison searches the whole region without the
teaching seed. Clear the seed before staging the full-frame recipe in a copy
of the project.

The images are generated and included under the repository license. The
teaching angles are 0° and ±23°. At ±24° in the replay, the three-view recipe
located both datums within 0.2 image pixels. The 12° part still had a 3.1 px
offset. These numbers describe this generated fixture.
