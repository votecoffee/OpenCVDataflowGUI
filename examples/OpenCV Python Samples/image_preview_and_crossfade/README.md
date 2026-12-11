# Open, preview, save and crossfade a PCB photo

## Open, preview and save a photo

Open [open_preview_and_save.json](open_preview_and_save.json) and click
**Run**. Double-click the filmstrip thumbnail to inspect the PCB. Select
**Open PCB photo** to see the decoded image and its dimensions and pixel
format in the Results tab.

To save a copy, choose a new `.png` path on **Save a new PNG copy**. In
**Open PCB photo**, open the **Block** tab and set **Ticket value** to the
JSON string `"export"`. Apply the settings and click **Run**. The case
block sends the image to the PNG writer on that ticket. Set the ticket back
to `"preview"` for regular viewing. The writer requires a new destination
for each export.

This is the saved-graph adaptation of OpenCV's load, display and optional
write tutorial. [OpenCV display_image.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/introduction/display_image/display_image.py)

## Crossfade for alignment review

Open [live_alignment_crossfade.json](live_alignment_crossfade.json) and
click **Run** once. Select **Crossfade reference and shifted PCB**, turn on
**Live results**, and change **Alpha** in the Parameters tab. Use the Results
tab to inspect the updated preview. **Run block** also previews a single
edit. Click **Apply configuration** to keep the weight for future runs.

- **Alpha = 1** shows the reference image.
- **Alpha = 0** shows the image shifted 14 pixels right and 8 down.
- **Alpha = 0.5** makes the misaligned outlines visible together.

The original trackbar controls one weight. In `cv.blend`'s **Crossfade**
mode, Alpha is between zero and one and Beta equals 1 minus Alpha.
The block pairs samples by pixel index. Match the size, channels, and
depth of the two inputs. A wired **Alpha** can supply a weight per execution.
Use **Independent** mode when you need to set both weights separately.
Gamma adds a constant to the weighted intensity in either mode. The sample
keeps Gamma at zero. [OpenCV AddingImagesTrackbar.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/highgui/trackbar/AddingImagesTrackbar.py)

Both upstream tutorials are [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
The graphs reuse the bundled VisA PCB2 photo 0000, resized and letterboxed,
under CC BY 4.0. The crossfade translates the photo in the graph.
[Dataset and attribution](../../assets/showcase/SOURCES.md#visa-pcb-photographs)
