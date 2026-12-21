# Evaluate semantic segmentation on a PCB

Open [project.json](project.json) and select **Run once**. **Score annotated
pixels** compares a blue-excess threshold against existing labels on a real
VisA PCB photograph. Green shows agreement, red shows a wrong class, and the
unmarked areas retain the photograph. Look at **Report** for the confusion
matrix and class-wise IoU. The graph uses a 95% mean-IoU requirement.

| Project | Mean IoU | Pixel errors | Judgment |
| --- | ---: | ---: | --- |
| [project.json](project.json), cutoff 15 | 97.45% | 271 | Pass |
| [tight_threshold.json](tight_threshold.json), cutoff 90 | 84.15% | 1,775 | Fail |

Both variants score the same 21,065 labeled pixels and ignore 300,685 unmarked
pixels. The tight cutoff misses 1,775 labeled laminate pixels. It produces no
false laminate detections within the annotated area. The reported rates apply
to the marked subset of this photograph.

This is an offline Dataflow adaptation of the pinned
[OpenCV VOC segmentation evaluation helper](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/dnn/dnn_conversion/common/test/voc_segm_test.py).
It uses the label-comparison stage with two live threshold candidates. For a
model workflow, connect **Decode semantic segmentation → Labels** to **Prediction**.
The [block guide](../../../docs/semantic-segmentation.md#evaluate-a-label-map)
defines the class IDs, void handling, and score.

## Source and reproduction

The photo is VisA PCB2 normal 0621 by Zou et al., under CC BY 4.0. This example
uses a 650 × 495 area-resized copy of the original and its saturating blue-minus-red
channel. The sparse annotation is the existing Dataflow PCB laminate
[validation mask](<../../Simple Plugins/pixel_segmentation/pcb_laminate/validation-labels.png>).
Its original IDs 0, 1 and 2 become 255 for void, 0 for background, and 1 for
laminate. See the [photograph attribution](../../assets/photograph-sources.md#visual-anomaly-visa-pcb-photographs)
and [provenance](provenance.json) for exact source paths, fixture hashes and
independently counted confusion matrices.

Copy this folder with its assets to move the project. Rebuild from the bundled
sources with the application Python.

```powershell
python "examples/OpenCV Python Samples/semantic_pixel_evaluation/build_example.py"
```
