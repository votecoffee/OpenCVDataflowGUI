# Projector response calibration

Open a project in OpenCVDataflowGUI and run once.

| Project | What to look for |
| --- | --- |
| [Uniform simulated response](uniform.json) | The fitted curve tracks held-out measurements and the accepted table drives the corrected pattern block. |
| [Mixed response](mixed_response.json) | Both regions are measurable, but their optical responses differ. The global LUT is withheld. |
| [Clipped ramp](clipped_ramp.json) | White clips across part of the view. The coverage overlay flags those camera pixels and correction is withheld. |

Choose **Output / curve** to compare the response fit with the held-out
levels. **Output / coverage** highlights usable, missing, saturated, and
low-range camera pixels. The uncorrected and corrected generator blocks
preview the same projector pattern ID. When wired, the corrected generator
requires an accepted calibration.

All three ramps are generated from known optical responses and simulated
camera measurements. The uniform control uses different reflectance
and offset across its camera ROI, with a single nonlinear projector
response. The commands are evaluated by synthetic capture through the
known response and FringeScan demodulation. In this three-step control,
phase RMS falls from 0.213 to 0.0031 radians. Decoded coverage increases
from 6,708 to 10,080 of 10,080 pixels. All 30 binary dark, white and Gray
commands are identical across the two runs. Independent projector and
camera qualification remains open.

To use your equipment, record a fixed-exposure gray sweep on a matte target
with a declared linear camera response. Set the recorded manifest on
**Projector Response**. Keep the projector and settings fixed when
producing the corrected pattern stack.
