# Calibrated curved-bead inspection

Open [curved_bead_inspection.json](curved_bead_inspection.json) and choose
**Run All**. The ToolBlock rectifies a perspective view onto a workplane,
straightens the closed bead path, and measures across it. It groups adjacent
failures, measures their lengths in millimeters, and marks them on the
rectified image in the filmstrip.

| Ticket | Expected result |
| --- | --- |
| `01_nominal.png` | Pass. All 553 stations measure within the 1.8–3.2 mm width range. |
| `02_short_narrow.png` | Pass. One narrow run measures 1.2 mm long, below the 2 mm limit. |
| `03_long_narrow.png` | Fail. The narrow run is about 14.8 mm long. |
| `04_seam_gap.png` | Fail. A single 5.0 mm gap wraps across the start of the closed path. |
| `05_unobserved.png` | Fail. A section of the bead is unmeasurable because the observation mask excludes it. |
| `06_wide.png` | Fail. One run exceeds the maximum width. |

Choose **Results → Validation image sets → Calibrated curved bead controls**
to check the six verdicts and their expected failure codes. The ToolBlock's
`measurements` output summarizes width and coverage. The `defects` report
gives each run's type, length, first and last station, and whether it crosses
the path start. The filmstrip shows the sampling guides and mapped defect
marks. An unobserved area can clip the projected marks.

![The curved-bead control with a gap on the right](assets/04_seam_gap.png)

## Use the ToolBlock

1. Import [curved_bead_inspection.toolblock.json](toolblocks/curved_bead_inspection.toolblock.json)
   from **ToolBlocks → Import ToolBlock**. Connect an 8-bit camera image and a
   planar calibration in millimeters. The saved example uses a fixed camera grid.
   The optional `mask` is an aligned 8-bit observation mask. The replay reads
   its availability from each PNG's alpha channel.
2. Set the nominal `path` in **rectified** pixel coordinates. Toggle `closed`
   for loops. In **Rectify the bead plane**, match the workplane origin, size, and
   resolution to your calibration. In **Straighten the closed bead**, set the
   sampling width to include background on both sides.
3. Set the foreground `threshold`, the minimum and maximum widths, and the
   per-kind `defect_limits`. The saved recipe permits one narrow run up to
   2 mm long. Omitted defect types are rejected. Connect `summary` to
   **Final ticket judgment** to keep verdicts and reason text for each ticket.

The controlled geometry is generated and projected over a photographed metal
texture. These cases verify planar scaling, width limits, gap grouping, and
missing observations. Physical measurement accuracy and independent lateral
offset limits need separate qualification. For real weld images with published
segmentation masks, see the [weld-bead example](<../../Simple Plugins/path_width/weld_bead/README.md>).

The folder includes its replay assets and calibration profile. Run
`build_example.py` from the application environment to regenerate it using the
[source photograph](SOURCES.md) already present in the repository.
