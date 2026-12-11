# Compare seams and exposure in a PCB mosaic

Open [detailed_scan_stitching.json](detailed_scan_stitching.json) and click
**Run all**. The graph collects three overlapping PCB views and stitches them
in three branches. In each branch, open **Image** to see the mosaic,
**Coverage** to see the supported pixels, and **Layout** to inspect the fitted
translations and overlap statistics. The corrected branches also report the
per-view gains, and the graph-cut branch reports its seam selections.

| Branch | What to look for | Right-side RMSE | Glare-area RMSE |
| --- | --- | ---: | ---: |
| Raw stitch | Dark bands from underexposed tiles and glare from the first view | 23.05 | 94.73 |
| Exposure correction and graph-cut seams | Brightness restored and clean pixels selected from the neighboring view | 0.54 | 0.45 |
| Exposure correction and multiband blend | Brightness restored with some glare blended into the overlap | 0.54 | 46.57 |

RMSE is measured in 8-bit channel levels against the clean photograph on
this fixture. The three views retain 100%, 80%, and 65% of the original
brightness, before adding simulated glare to the first view. Both corrected
branches recover gains of approximately 1.00, 1.25, and 1.54. The known
translations are (0, 0), (116, 9), and (224, 18) pixels, in replay order.
See [scene_truth.json](assets/scene_truth.json) for the crops and glare
location.

Use the graph-cut result to see what changes when the composer selects one
source at a seam. Use the multiband result to see what changes when it blends
samples across scales. For defects or intensity measurements near seams,
inspect the original source views alongside the mosaic.

This planar project adapts the registration, exposure, seam and blending
stages of [OpenCV's detailed stitching sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/stitching_detailed.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
See also the [rotating-camera project](../automatic_panorama_and_scan/README.md)
for spherical projection.

The crops derive from the bundled [VisA PCB2 normal photograph 0000](../../assets/showcase/visa-pcb2-0000.png)
by Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer
(ECCV 2022). The photograph and the edited crops are covered by
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the
[showcase provenance record](../../assets/showcase/SOURCES.md#visa-pcb-photographs).
