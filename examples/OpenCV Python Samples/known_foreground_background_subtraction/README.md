# Known-foreground background subtraction

Open [the project](known_foreground_background_subtraction.json) and use **Run** to step through the clip.
The same source feeds four independent models. **Known foreground from red
pixels** uses an inclusive BGR range to mark only the synthetic red part. The
marked pixels travel to the two **with known foreground** branches on their
**Known foreground** inputs. The other branches receive the source image alone.

Open **Mask** in the blocks' **Results** tabs. The model outputs warm up for
eight frames. At frame 12 all four masks pick up the arriving part. At frame 34
the stationary part has faded from the two unmasked outputs, while each masked
output still reports its full rectangle. At frame 35 the red mask clears
as the part leaves. **Run All** replays the whole clip. Step through from a
freshly opened project to inspect an earlier comparison frame.

**Mask** reports foreground for this frame. **Background** shows what the
model learned. They can differ. On the tested OpenCV 5.0.0 CPU build, the
known-foreground KNN branch still learned the stationary part at frame 34
while continuing to report it in **Mask**. MOG2 kept the clean background
under the mark. Both masked branches here use the native
`knownForegroundMask` input with no restored clean reference.

Adapted from [OpenCV's known-foreground mask example](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/background_subtractor_mask.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). The bundled
[synthetic video](../assets/README.md#background-subtraction-replay) and
color-based mask replace the live camera and positioned rectangles. Each
branch has its own history so the two calls receive the same frame once
per model.
