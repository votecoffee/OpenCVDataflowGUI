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
and edge models. Clear the seed for full-frame matching, then stage and apply
the recipe in a copy of the project.

The images are generated and included under the repository license. The
teaching angles are 0° and ±23°. At ±24° in the replay, the three-view recipe
located both datums within 0.2 image pixels. The 12° part still had a 3.1 px
offset. These numbers describe this generated fixture.
