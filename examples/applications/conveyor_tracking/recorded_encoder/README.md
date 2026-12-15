# Track conveyor parts at the recorded encoder position

Open [conveyor_encoder_replay.json](conveyor_encoder_replay.json) and choose
**Run All**. The source reads 15 original synthetic frames with exposure
timestamps. The encoder has its own clock. Paired triggers establish its
clock conversion, then **Encoder at capture time** returns an unwrapped count
with the original image ticket.

| Capture | Result to inspect |
| --- | --- |
| `frame_00.png` and `frame_01.png` | The camera sees counts 252 and 258 across rollover of the 256-count counter. |
| `frame_04.png` | The second part is missed by the detector. Its predicted position remains on its original track. |
| `frame_07.png` | A 100 ms encoder bracket exceeds the 35 ms limit. Detection and tracking have no output event for this frame. |
| `frame_08.png` | The two tracks retain their IDs and advance 12 pixels from the last accepted frame. |
| `frame_14.png` | The second track remains available beyond the camera view. Its status distinguishes that prediction from a visible detection. |

Select **Encoder at capture time** to inspect the source and converted timestamps
and the raw and unwrapped bracket counts. Select **Track conveyor parts** for
the overlay and the `tracks` output. Only observed in-frame poses appear on
**Poses**. The example uses one pixel of forward belt motion per encoder count.

[build_example.py](build_example.py) regenerates the MIT synthetic images and
recordings. See the [recorded conveyor guide](../../../../docs/encoder-at-capture.md)
for the input formats, rollover limits and wiring.
