# Corner response and local peaks

Open [corner_peaks.json](corner_peaks.json) and press **Run Once**. The 16-bit
panel has a bright rectangle on the left and a dark one on the right.

| Branch | Expected result |
| --- | --- |
| Förstner weight → local peaks | Eight peaks at the drawn corners. The peak search uses the roundness candidate mask. |
| Kitchen–Rosenfeld response → local peaks | Four positive peaks at the dark rectangle corners. The bright rectangle gives negative responses. |

The peak blocks report pixel coordinates, original response scores, and a binary
mask marking each selected center. Use **Roundness** and **Candidates** on
the Förstner block to compare the structure score and the inclusion mask.

The fixture was made for this project by OpenCVDataflowGUI contributors and
is distributed under the [MIT license](../../../LICENSE).
