# SimplePathWidth · Industrial weld bead

Open [project.json](project.json) to measure three real industrial weld photographs
and see why an acceptable mean width can still accompany a failed inspection.
OpenCV Dataflow loads the bundled SimplePathWidth automatically. Each run adds
an annotated weld image and its final judgment to the filmstrip.

The recipe uses a fixed path through the upper weld crop, with **Nominal
width** set to 130 px and **Edge search radius** set to 25 px. These
settings restrict the search to bands 40–90 px from the path on each side.
The saved recipe requires 100–160 px width and 90% station coverage. These
limits define the example's expected outcomes. The publisher supplies
segmentation masks, and the measurements are in pixels.

| Frame | Result | Measured stations | Mean measured width |
| --- | --- | ---: | ---: |
| Setup · `20230930_21h03m42s_B11_1.png` | Pass | 31/31 | 130.9 px |
| Held out · `20231113_19h46m30s_B13_3.png` | Pass | 31/31 | 130.1 px |
| Held out · `20231114_11h25m52s_B04_3.png` | Fail | 18/31 | 132.5 px |

The last weld has 13 stations with unavailable widths, including a 24 px
missing-edge gap. It fails both coverage and station tolerance, even though
the mean of its measured widths is inside the width range.

## Compare completed welds

1. Click **Run once**, select **SimplePathWidth**, and open **Results → Review
   completed path width…** in the block inspector. Click **Pin as comparison
   reference** on the setup photograph.
2. Run each held-out image once and click **Capture latest completed run**
   after each run. In **Compare captures**, the clear weld has 31 paired
   widths. The difficult weld has 18 numeric width changes and 13
   unavailable changes. Select a station to inspect its profiles, or use
   **Export comparison…** to save both completed results and the paired rows.
3. On the difficult weld, open **Review problem groups…** and use **Inspect
   middle station** on a missing-edge group. In **Preview width limits…**,
   try **0** and **200** px to see some width violations clear in the preview.
   The 13 missing measurements and the recorded coverage failure remain.
4. Open **Compare with mask…** and choose the matching `_mask.png` from
   `assets/`. On the difficult weld the mask supplies 11 widths where the
   tool found no pair. The 16 stations with both widths have a mean absolute
   difference of 17.8 px. The source masks are used for review after the run.

This workflow uses captured stations and pixels. Review and preview leave
the recipe and ticket judgments unchanged. [Source and license](SOURCES.md)

## Replay the validation set

Open **Results → Validation image sets…** and run **Weld width and edge
coverage**. The expected result is three matches, including
`coverage_below_minimum` on the third frame.

```powershell
opencv-dataflow-api run-validation "examples/Simple Plugins/path_width/weld_bead/project.json" --set weld_stations --report weld-validation.json --summary
```

The [fixture pose replay](pose_replay/README.md) rotates and translates the
second weld, then uses the supplied pose to align the inspection path. It
also demonstrates the **Edge continuity** setting.
