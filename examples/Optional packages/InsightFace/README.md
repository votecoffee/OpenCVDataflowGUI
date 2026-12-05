# InsightFace SCRFD geometry

Set up the [isolated InsightFace environment](../../../docs/insightface-detection.md#runtime-setup).
Open [insightface_scrfd.json](insightface_scrfd.json) and run once.

The authored ONNX fixture emits two preset SCRFD candidates. One maps to the
cartoon and the other falls in network padding. **Count** should be one.
**Collection** should show a box at x=60 with width 40 and five landmarks.
**Report** should show 128×128 network input and 128×65 resized content.
Both the chart and the fixture use the repository's MIT license.

Use this graph to check the setup and source coordinates before selecting
licensed, trained weights. [build_example.py](build_example.py) recreates the
fixture and project in a new folder using the `ml-test` extra.
