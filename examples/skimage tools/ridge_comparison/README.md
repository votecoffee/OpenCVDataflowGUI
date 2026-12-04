# Ridge filter comparison

Open [ridge_comparison.json](ridge_comparison.json) and press **Run Once**.
The 16-bit panel has two dark ridges of equal contrast at columns 32 and 82.
The first is narrow and the second is broad. A bright, curved ridge tests
the opposite polarity. All four branches initially use dark polarity and
Gaussian scales of 1, 2, and 4 pixels.

| Branch | What to inspect |
| --- | --- |
| Frangi | The normalized response peaks on both dark ridges. Change Polarity to Bright to inspect the curved ridge. |
| Meijering | Compare the normalized response to Frangi. Its automatic eigenvalue weight is one third for a plane. |
| Sato | Inspect Scale to see 1 at the narrow ridge center and 4 at the broad center. These are Gaussian settings in pixels. |
| Hybrid Hessian | Native scikit-image maps zero Frangi responses to 1. The flat background can therefore be bright in this output. |

The fixture was made for this project by OpenCVDataflowGUI contributors and
is distributed under the [MIT license](../../../LICENSE).
