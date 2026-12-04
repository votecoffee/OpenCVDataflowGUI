# Farid edges and frequency filtering

Open [edges_and_frequency.json](edges_and_frequency.json) and press **Run Once**.
The project uses two original 16-bit fixtures.

| Branch | What to inspect |
| --- | --- |
| Farid gradient | Magnitude shows the square and diamond edges. Select X or Y to see the signed derivative along one axis. |
| Butterworth band-pass | The input has 4, 18, and 62 cycles per row at equal amplitude. A band of 0.06 to 0.18 cycles per pixel preserves over 96% of the 18-cycle component and under 1% of each outer component. |
| Hamming window | The Window output is the coefficient image. The Image output applies those weights, with a taper at the left and right edges. It can feed a DFT or other spectral analysis block. |

The fixtures were made for this project by OpenCVDataflowGUI contributors
and are distributed under the [MIT license](../../../LICENSE).
