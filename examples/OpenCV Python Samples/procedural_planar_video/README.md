# Render and replay a moving planar target

## Render and segment

Open [render_moving_target.json](render_moving_target.json) and click **Run All**.
A moving checkerboard changes position, angle, scale, and perspective. Several
frames crop the target at the image edge. The segmentation block thresholds
the scene, and the inspection block compares its mask with the renderer's
visible footprint. Double-click a filmstrip thumbnail to see the inspected
boundary. All 16 frames should report zero missing and extra pixels. Raise
**Scalar** in **Segment the bright target** from 120 to 210 to see some dark
checks disappear and the inspection fail.

## Replay the recording

Open [replay_procedural_capture.json](replay_procedural_capture.json) and click
**Run All**. The two branches assign the zero-based frame index as their ticket
and join corresponding frames. **Check for any changed sample** reports the
largest absolute channel difference within each pair. All 16 pairs should
report zero. The bundled [FFV1 clip](assets/planar_scene.avi) uses lossless
compression. The project uses explicit generated and file sources.

## Use it in your own graph

Find **Synthetic planar target** (`input.synthetic_planar_scene`) by searching
the toolbox. Set the scene and checkerboard dimensions, motion amplitudes,
noise, and clip length. Wire optional **Background** and **Target** images to
use their dimensions and display colors. The scene uses BGR8, and a target
texture covers its whole rectangular footprint. Use static assets for a
repeatable clip. The background is flat gray when unwired.

| Output | What it contains |
| --- | --- |
| **Image** | Ticketed frame for the inspection pipeline. |
| **Foreground mask** | An 8-bit binary mask on the scene grid. It includes exactly the target pixels visible after clipping. |
| **Transform** | A 3 × 3 homography from target-texture pixel centers to scene pixel centers. Use it with a target-space region to check mapped geometry. |
| **Frame index** | Zero-based index within the clip. |
| **Info** | Nominal timestamp, clip and loop indices, projected corners, and visible area in pixels. |

**FPS** sets nominal timestamps. Continuous mode processes as fast as the
graph allows. After a loop, the frame indices and pixels repeat while tickets
and sequence time advance. Compare clips with **Run All** if pairing by index.

These projects adapt the moving-patch and procedural capture concepts from
[tst_scene_render.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tst_scene_render.py)
and [video.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/video.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
The project graphs and generated clip are original MIT-licensed fixtures.
