# Review a completed bin-to-grid run and an observation-pose hold

These projects compare two native simulator runs of the same six-cell bin-to-grid task. Use them to inspect where the gripper moved, which phases have measured joint feedback, and why the earlier sequence held. Open either project and click **Run once** to replay files in DataflowGUI.

| Project | What to inspect | Expected outcome |
| --- | --- | --- |
| [Completed six-pick grid](completed_grid.json) | Open the motion thumbnail in **Flyaround** and select **Cell** 1–6. Compare the phase-colored planned paths, pink feedback samples, and before/after overlays. In **Results**, open **Motion review image** for planned and feedback sample counts, post-retiming check counts, and TCP path offsets in mm. | Six placed and released parts. Independent final camera shows the empty bin and the 3×2 grid. |
| [Observation-pose hold](observation_hold.json) | Read **Motion review image** on the recorded pick. The independent camera was acquired separately after the hold. | The initial observation plan returned MoveIt error 99999 before arm motion. Cell 1 held and cells 2–6 were skipped. No pick-source frame or motion path was recorded for the held pick. |

The completed run started capture from a stationary arm under a fixed overhead camera, then recaptured before the remaining picks. The review separates the pregrasp screening plans from the plans actually sent for execution. The **Motion review** data port includes stage evidence, participating plan IDs, and path offsets in metres. An absent offset is shown as a dash. End offset compares the last retained TCP sample with the planned endpoint.

Both are file-only projects using the current bundled SimpleBinPicking. The motion and placement findings apply to the simulator's fixed-joint grasp assistance and sampled kinematic evidence. The [live simulation and acceptance record](../bin_to_grid/README.md) describe original source data, calibration, joint feedback, and evaluation. These portable copies keep the motion cloud and overlay images for each completed cell, the original receipts with project-relative archive paths, the episode summary images, and the independent camera views. [Provenance](provenance.json) records the original outcome hashes.

Original examples and authored fixture data are MIT licensed. Robot model and simulator dependencies retain their own [licenses and attribution](../bin_to_grid/ATTRIBUTION.md).
