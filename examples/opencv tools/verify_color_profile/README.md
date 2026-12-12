# Verify a saved color correction profile

Open [verify_stable.json](verify_stable.json) and select **Run Once**. The
project loads the named `simulated-camera / r1` profile and verifies it
on a separate simulated chart capture. The corrected image outlines
included patches in green or red and excluded patches in gray. The
report shows the profile checksum, the sampling exclusions, and the
before-and-after CIEDE2000 errors.

| Project | Mean ΔE00 before | Mean ΔE00 after | Worst ΔE00 after | Result |
| --- | ---: | ---: | ---: | --- |
| [Stable capture](verify_stable.json) | 7.69 | 0.15 | 0.56 | Pass |
| [Changed camera response](verify_drift.json) | 11.04 | 8.76 | 14.07 | Fail |

Both captures retain 20 of 24 patches. Patch 3 is excluded manually.
Patches 13, 18, and 19 have too many clipped input pixels. The mean
and individual corrected limits are 1.0 and 2.0 ΔE00 respectively.

Use **Save calibration profile** to write a fitted model with a profile
ID and revision. Load that exact revision with **Load calibration
profile**. Connect the raw verification image and the chart detections
from that image, along with a matching measured reference. The verifier
uses the same patch pixels before and after correction and reports
corrected clipping alongside the scores.

The verifier checks the saved revision's checksum and the detection's
capture fingerprint. If the profile records its fit image, the verifier
rejects reuse of that image. For older profiles without that fingerprint,
the report leaves this comparison unset. Keep an independent capture
record for production qualification.
[OpenCV color correction](https://docs.opencv.org/5.0/tutorials/photo/ccm/color_correction_model.html)
[CIEDE2000 reference](https://www.hajim.rochester.edu/ece/sites/gsharma/ciede2000/)

The fixture extends the original
[measured-reference example](../measured_color_reference/README.md).
The two verification captures are synthetic and are covered by the
repository license. Run `build_example.py --output <new-directory>`
to regenerate the captures and sealed revision on OpenCV 5.0.0.
