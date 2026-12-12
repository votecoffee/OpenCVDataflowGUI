# Stroke-width text detection

Open one of these projects and select **Run Once**. The result image shows
character boxes in gold and grouped text boxes in green.

| Project | Expected result |
| --- | --- |
| [Dark text](dark_text.json) | CODE 314 produces seven character boxes and two groups. One group exactly covers the outlined glyph bounds. |
| [Bright text](bright_text.json) | PORT produces four character boxes and one group that exactly covers the outlined glyph bounds. |
| [Isolated strokes](non_text.json) | Three strokes produce zero groups and a failed text-presence judgment. |

All three projects use the same original synthetic plate and select separate
regions. The [reference bounds](truth.json) are measured from the rendered
glyphs in the source image, with drawing thicknesses of 5 and 7 px for the
two labels. Both full-label groups match those bounds on OpenCV 5.0.0.

## Using the block

Add **Detect stroke-width text** from **OpenCV → Scene Text Detection (text)**.
Select **Dark on light**, **Light on dark**, or **Both**. A mask and region
intersect. Detection runs over the selection's enclosing rectangle, and each
reported box must fit entirely within the selection. The output keeps the
source image and frame, including the ticket. The detector converts the
working patch to 8-bit BGR.

Connect **Regions** to an OCR block to read the grouped text. The
**Components** port contains individual character boxes retained by the
native grouping algorithm. Groups may overlap. The report counts malformed
native boxes that were discarded. The isolated worker obeys the configured
timeout, and a result that exceeds the box limit fails with its available
regions. [OpenCV SWT API](https://docs.opencv.org/5.0/javadoc/org/opencv/text/Text.html)

The original synthetic plate is covered by the repository license. Run
`python build_example.py --output <directory>` to recreate the projects and
assets.
