# Bead width calipers

Open [project.json](project.json), then choose **Run all**. Seven dark-edge
calipers measure short, fixed-position sections of three real weld photographs.
Select **Paired-edge bead calipers** and inspect the edge graphics and
`measurements` rows. These show which local edges met the saved width band.

| Capture | Scans between 100 and 155 px | Result |
| --- | ---: | --- |
| B11_1 | 7 of 7 | Pass |
| B13_3 | 6 of 7 | Pass with one rejected scan |
| B04_3 | 0 of 7 | Fail. Some scans pair texture edges inside the bead. |

The preset requires at least 80% passing scans. A fixed search window is
sensitive to bead position and texture. The limits are in pixels and describe
only this replay. The dataset supplies reference masks, with no physical
width calibration or accept/reject labels.

[Hyun Soo Kim's weld images and evaluation masks](<../../Simple Plugins/path_width/weld_bead/SOURCES.md>)
are MIT-licensed and reused without modification. For guided search bands,
see the [SimplePathWidth weld example](<../../Simple Plugins/path_width/weld_bead/README.md>).

Use [bead_calipers.json](bead_calipers.json) for the original generated
fixture with known edge positions.
