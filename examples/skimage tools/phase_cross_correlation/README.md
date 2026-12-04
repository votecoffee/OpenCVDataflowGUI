# Phase cross-correlation

Open [phase_cross_correlation.json](phase_cross_correlation.json) and press
**Run Once**. Both branches register a moving panel to the same reference.

| Branch | Moving-to-reference shift |
| --- | --- |
| Subpixel alignment | +4.70 X and −2.35 Y pixels |
| Masked alignment | −14 X and +9 Y pixels |

The masked branch excludes the bright strip on the right using a region on
the moving image. Each transform feeds a **Warp affine** block directly.
The subpixel branch also reports the native normalized RMS error and phase
difference. The masked branch uses native overlap correlation and omits
those two diagnostics.

The fixtures were made for this project by OpenCVDataflowGUI contributors
and are distributed under the [MIT license](../../../LICENSE).
