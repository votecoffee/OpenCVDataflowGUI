# BING objectness proposals

Open [bing_objectness.json](bing_objectness.json) and select **Run Once**.
Two blocks propose windows on the same synthetic scene. Select a block and
open **Results** to inspect its image overlay and proposal data. The bundled
model is verified at run time and works offline.

| Block | Ordering | Best overlap with each of the three parts at 128 proposals |
| --- | --- | --- |
| Model order | OpenCV's returned proposal sequence | 0.612, 0.535, 0.514 |
| Native score | Descending raw BING scores | 0.198, 0.108, 0.163 |

Overlap is intersection over union against the part rectangles in
[truth.json](assets/truth.json). This fixture shows why the block defaults
to model order on OpenCV 5.0.0. Its raw values derive from per-model
rank and color-space weighting. Each proposal includes the original OpenCV
rank and unmodified raw score. Use the windows as candidates for downstream
inspection. The model supplies no part identities or calibrated probabilities.
[OpenCV BING implementation](https://github.com/opencv/opencv_contrib/blob/755e50675d97db9b7d449d8bd6b09888646f6c6e/modules/saliency/src/BING/objectnessBING.cpp)

The proposal rectangles use source pixels, with zero-based
`[x, y, width, height]` bounds. Connect a mask or region to filter proposal
centers after inference. **Max Boxes** controls the output count, and
**Preview Count** controls how many boxes appear on the image.

The scene is an original synthetic fixture covered by this repository's
license. The nine OpenCV model files and their license ship with the app.
[Model provenance](../../../src/opencv_dataflow/models/bing/SOURCES.md)
