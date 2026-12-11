# Parallel laser motion replay

Open a project in OpenCVDataflowGUI and run once. The **Motion Scan** block
replays a calibrated 20 mm generated step using the same profile and pose
checks with one or several worker processes.

| Project | Workers | Expected result |
| --- | ---: | --- |
| [Complete](complete.json) | 4 | 55,296 metric points from 288 captures. |
| [Partial](partial.json) | 2 | 2,856 points from 15 of 18 declared captures. Missing pose, missing image, timestamp disagreement and a partial stripe remain visible. |

Review **Cloud / cloud** in Flyaround to see the measured surface. Color
follows capture order. Switch to **Output / overview** for capture
availability and check **report** for capture IDs, failed pose pairings,
and the point range from each contributing capture.

Set **workers** on the Motion Scan block to choose execution parallelism.
For short runs or when scheduling several scan blocks together, start with
one worker. Replay with the same worker setting from the CLI using
`simple-laser-profile scan assets/taught.slp assets/complete.json --workers 4 --output replay`.

These MIT-licensed generated inputs verify saved-image replay and a known
metric surface. Physical motion synchronization and independently gauged
scan accuracy remain open. [Example license](LICENSE)
