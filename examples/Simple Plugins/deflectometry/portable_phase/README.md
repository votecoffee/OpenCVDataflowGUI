# Portable Deflectometry phase inspection

Open one of these projects, run it and select **SimpleDeflectometry**. The
overlay shows the inspected region, phase-change exceedances and unavailable
pixels. In Debug, use **Review completed patterns and phase changes…** to
inspect the exact recorded X/Y frames and the corresponding phase maps.

| Project | Expected evidence |
| --- | --- |
| [Analytic clean](analytic_clean.json) | A generated stable test compared to the trained reference. |
| [Analytic change](analytic_change.json) | A generated local change exceeds the trained phase limit. |
| [Analytic missing](analytic_missing.json) | Missing observations reduce usable coverage below the trained minimum. |
| [SOFAST mirror facet](sofast_self_review.json) | Acquired mirror data replayed against itself using uncalibrated camera codes. |

Use **Save As** to copy the sealed test `.sdp` and trained `.sdef` together.
The example does not need the raw-file paths preserved inside the acquisition
manifest. To pack another recorded test with the Deflectometry package installed, run
`simple-deflectometry-pack-phase capture.json assets/test.sdp`. Select
**Capture archive** and enter that path and its printed SHA-256 on the block.

The SOFAST project retains the OpenCSP Team's NSTTF facet observations from
Sandia National Laboratories under **CC BY-SA 4.0**. The reused data average
each 2 × 2 group of camera codes, propagate ceiling samples and retain the
upstream inspection mask on the reduced grid. The archived acquisition
declaration preserves links and provenance. The SOFAST data terms accompany
the retained observations. This self-comparison establishes replay behavior.
It provides no independent physical accuracy or defect labels.
[SOFAST data](https://opencsp.sandia.gov/opencsp-data/sofast-2-0-data-examples/) ·
[Data terms](assets/sofast/OpenCSP_Box_license.txt) ·
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The generated controls and example configuration use the [MIT license](LICENSE).
