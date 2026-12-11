# Compare DIS spatial and temporal propagation

Open [dis_propagation.json](dis_propagation.json) and click **Run All**.
Open **Compare all four panels** or double-click a filmstrip frame.
The first video frame primes each flow block. The comparison starts on frame 1.

| | Left | Right |
| --- | --- | --- |
| Top | Source frame | DIS without propagation |
| Bottom | Spatial propagation | Advected previous flow |

All three branches use the Medium preset. Spatial propagation considers nearby
vectors while solving the current pair. **Advected previous** samples the
preceding unmasked field onto the next pair's reference grid and uses it as the
initial estimate. It only has a field to reuse from frame 2 onward.
**Flow** reports signed displacement on the previous frame's grid in pixels.
The hue indicates direction and full brightness represents at least 4 pixels
of motion. Compare the upper lane in frames 4 and 5 as it reverses. The lower
lane continues left, so its hue remains similar.

The [two-lane clip](assets/two_lanes.avi) and
[known offsets](assets/motion_truth.json) are original MIT-licensed fixtures.
The upper lane moves right 3 pixels per frame through frame 4 and left 3
pixels per frame afterward. The lower lane moves left 2 pixels per frame
throughout. The boundary between the two textures has mixed motion, so the
numerical check uses the lane interiors.

This graph adapts the settings and field advection from
[OpenCV's DIS sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/dis_opt_flow.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
It uses the graph's fixed-scale HSV panels for review. The upstream
vector-glyph overlay and glitch effect are outside this example.
