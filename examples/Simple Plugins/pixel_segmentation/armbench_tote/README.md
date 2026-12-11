# Segment inventory in a real ARMBench tote

This example uses **SimpleSegmentation** to separate visible inventory from
a blue tote. It trains on two photos and replays a separate loaded tote
and an empty tote. Touching items can form one connected foreground region.

Open [the project](project.json) in the current OpenCVDataflowGUI and click
**Run once** twice. The app loads its bundled SimpleSegmentation. Select
**Show outlines on the photo** for the foreground outlines on the original
color image. The segmentation block also exposes the binary **mask**, raw
**score map**, and **inspected** region.

The **Measure blue dominance** block computes the grayscale input used
by the pixel model. The fixed region limits evaluation to the tote cavity.
This example is scoped to the blue tote and similar camera placement.

## Read the mask and coverage

![ARMBench loaded tote, observed empty tote and unavailable-observation control with evaluated mask and fixed-scale forest votes](result_views/tote-coverage-replay.png)

[Open the coverage comparison](result_views/tote-coverage-replay.png).
The loaded frame reports 97,845 foreground pixels. The empty frame reports
zero foreground over 183,848 inspected pixels. The
[validity control](../dev/completed_runtime/unobserved/project.json) reuses
the loaded photo and supplies an all-zero valid mask, so its inspection is
unavailable with zero inspected pixels. Use **Inspected** to distinguish those
last two cases. The vote display uses the same 0–1 scale in both observed views
and colors unavailable pixels amber.
[Rebuild the comparison](../../dev/README.md#rebuild-the-spatial-result-previews).

## Pick candidate replay

Open [the pick candidate project](pick_candidate.json) and click **Run
once** twice. Select **Show candidate on the photo** to see the foreground
outlines and a red cross at the chosen point.

The distance transform measures the Euclidean distance from each
foreground pixel to the nearest background pixel in the predicted mask.
**Minimum interior clearance (px)** keeps points at least 12 px from
background by default. Adjust its **Lower** bound to change the minimum.
**Best image-space pick candidate** reports `maximum_location` as [x, y]
in the photo and `value` as clearance in pixels. With no eligible pixels,
both outputs are empty and `selected_count` is zero.

The loaded tote gives [213, 194] and 95.5 px of clearance. Its thin
false-positive region along the tote wall reaches only 5 px, below the
12 px threshold. The empty tote gives no candidate. The output is a
2D image point, and touching items can appear as one region.

## Validation

The saved recipe uses a 0.50 vote cutoff and a minimum foreground area of
180 pixels at 612 × 512. These results compare with approximate manual
polygons drawn for this example, within the observed region.

| Held-out photo | Result |
| --- | --- |
| Loaded tote | 94.8% foreground IoU, 98.5% precision, and 96.2% recall |
| Empty tote | Zero foreground pixels after area filtering, over 183,848 inspected pixels |

## Retrain or replay

Open **Train segmentation candidate…** on the segmentation block and load
[`training.json`](training.json). The label files are editable in the trainer.
[`validation.json`](validation.json) points to the separate evaluation labels.
Label values are 0 for ignore, 1 for background, and 2 for inventory. Training
labels leave a narrow ignore band along object boundaries.

```powershell
opencv-dataflow-run "examples/Simple Plugins/pixel_segmentation/armbench_tote/project.json" --all-images
```

The [builder](build_example.py) recreates the color images, model inputs,
masks, pinned recipe, and both projects from Amazon's tiny archive and the
[saved polygons](polygons.json). [Source archive, changes, and attribution](SOURCES.md)
