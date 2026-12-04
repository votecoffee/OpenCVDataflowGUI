# Detect a rotated ellipse from edges

Open [hough_ellipse.json](hough_ellipse.json) and run it. The source contains
an ellipse, a circle, and a line. **Exclude distractor edges** limits voting
to the area around the target. **Find the rotated ellipse** ranks the
hypotheses by votes and highlights the strongest outline.

The reference ellipse has center `[70, 46]`, full axes of 62 and 36 pixels,
and a clockwise angle of 28°. Pixel rasterization introduces small
differences in the detected dimensions and angle. **Use the highest-vote
ellipse** turns the strongest fit into a mask and region on the same grid.

The synthetic fixture and project were created by OpenCVDataflowGUI
contributors under the [MIT license](../../../LICENSE).
