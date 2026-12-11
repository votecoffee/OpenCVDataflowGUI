# SimpleDeflectometry repeatability

Open a project in OpenCVDataflowGUI and select **Run once**. The five sealed
good captures under `assets` share one camera grid and phase sequence.
Each project compares a separate captured sequence against those references.

| Project | Expected result |
| --- | --- |
| [Held-out good](heldout_good.json) | 3,072 comparable pixels and no exceedances. Normal variation on the right is higher than on the left. |
| [Local phase change](local_change.json) | 168 exceedances in the changed 12 × 14 pixel rectangle. |
| [Missing coverage](missing_coverage.json) | 2,208 comparable pixels. The observed 168 exceedances remain reviewable. The evaluated count is unavailable at 71.9% coverage. |

Select **Learn Repeatability → Results → Output / spread_view** to see where
normal variation is higher. The support map records how many good references
contributed usable X/Y fits at each pixel. Amber indicates insufficient
reference support. Orange indicates excessive reference spread.

Select the inspection block and open **Results → Output / overlay**. Green
indicates measurements within the local limits, magenta shows exceedances, and
bluish gray marks unavailable test measurements. **Output / relative_view**
shows the magnitude of the wrapped phase change relative to its local limit.

For your own captures, stage 3 to 16 known-good X/Y captures as distinct sealed
`.sdef` recipes in the same setup. Use the first recipe to define your
inspection region. Place the files under your study directory and use
`simple-deflectometry-repeatability study.json assets/good-1.sdef assets/good-2.sdef assets/good-3.sdef`
to write the checksummed manifest. Set **Learn Repeatability → study_manifest**
to the new JSON and connect a separate registered test capture.

The examples use original generated sinusoidal phase sequences with known
changes and masks. Project files and generated example assets use the
[MIT license](LICENSE). Independent acquired repeatability remains to be
measured. Whole-period phase ambiguity limits the wrapped-phase result.
