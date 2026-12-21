# Read pixels and review edge polarity on a PCB

Open [project.json](project.json) in OpenCVDataflowGUI and run once. The graph
loads a real PCB photograph, takes a 240 × 160 crop and uses the same crop-local
pixel in three branches. The run is offline and writes no output files.

| Block | Expected result |
| --- | --- |
| **Read the original BGR pixel** | At crop pixel (90, 70), the report gives B = 145, G = 148 and R = 144. The numeric output is 144 because Channel is R. The crop begins at source pixel (120, 75), so the probe is at (210, 145) in the full photograph. |
| **Confirm the edited BGR pixel** | The rectangle selects exactly one pixel. Intensity Transform sets its three channels to zero on this branch. The original probe still reads the original values. |
| **Convert grayscale to unit float32** | The same gray sample goes from 146 in the byte image to approximately 0.573 after scaling into [0, 1]. |
| **Read the signed gradient** | The horizontal Sobel derivative at (90, 70) is −485. This is a transition from light to dark when moving right. **Display the signed range in 8 bits** stretches the gradient into an 8-bit review image. Keep the signed gradient for measurements. |

Open a probe's **Results** tab to see its crosshair, or inspect **Sample** for
the coordinate, stored format, dtype and all channel values. The crosshair is
drawn as a result layer. The **Image** output still carries the unmodified array
from that probe's input. To probe another location, change **X** and **Y** in
the block editor and run again. Keep the rectangle and probes on the same
coordinates when moving the edit demonstration. Coordinates always refer to
the incoming image, including any crop or pyramid level selected upstream.

The input and result viewers supply the image-loading and display workflow.
Add a **Save Image** block with a destination if you want to write a branch
result to disk.

Adapted from [OpenCV's matrix operations tutorial snippets](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/core/mat_operations/mat_operations.py)
at revision 70bf1653 under the [Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
The saved project uses the
[VisA PCB2 normal photograph 0000](../../assets/showcase/SOURCES.md#visa-pcb-photographs)
by Yang Zou and collaborators under CC BY 4.0.
