# Compare morphology kernel shapes

Open [morphology_kernel_shapes.json](morphology_kernel_shapes.json) and click
**Run**. Open the image on **Compare the source and five kernels**. The top
row shows the original, rectangle and ellipse. The bottom row shows the
cross, diamond and custom diagonal kernel.

The five branches start with one iteration of dilation and a 15 × 15 kernel.
The isolated point on the left of the image shows each kernel's footprint.
The point pairs show which directions each kernel connects.

| Kernel | Footprint pixels | Horizontal pair | Vertical pair | Diagonal pair |
| --- | ---: | --- | --- | --- |
| Rectangle | 225 | Joins | Joins | Joins |
| Ellipse | 169 | Joins | Joins | Joins |
| Cross | 29 | Joins | Joins | Stays separate |
| Diamond | 113 | Joins | Joins | Stays separate |
| Custom diagonal | 15 | Stays separate | Stays separate | Joins |

Select a Morphology block to change **Operation**, **Shape**, **Kernel** or
**Iterations**. Use **Edit kernel…** on the custom branch to draw a different
footprint. The holes, broken traces and thin stroke in the lower part of the
fixture let you compare how erosion, opening, closing, gradient, top hat and
black hat respond to the same features.

The [synthetic image](assets/kernel_probes.png) and
[probe coordinates](assets/probe_truth.json) are MIT. All seven operations
were checked against direct OpenCV for each kernel. Adapted from
[OpenCV's interactive morphology sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/morphology.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
