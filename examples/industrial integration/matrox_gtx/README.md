# Matrox capture replay for grid calibration

Open [project.json](project.json) and select **Run once**. The source verifies a
completed capture, shows its raw grayscale frame and feeds that frame to the
calibration grid. The fixture camera reports **FAIL**, while
`capture_ok` is **true** and the independent grid finds **24 centers** with
a **12.5 mm** pitch. Select **Map the calibration plane** to see the annotated
origin and the pixel-to-plane mapping. The capture block's annotated JPEG is
also available for display.

The grayscale target, annotation and shot receipt were generated for this
example. A matched receipt and source image exercise the file association
without customer imagery, a connected camera or a plugin. You can replay a
qualified private capture by pointing **Receipt path** to its `shot.json` and
setting the calibration grid to match the target in that image.

Keep the `capture` folder beside the project when copying this example. The
[Matrox integration guide](../../../docs/matrox-gtx.md) describes the outputs,
ticketing and optional local bridge.
