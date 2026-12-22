# Data Matrix camera-image preflight

Open [project.json](project.json) and choose **Run All** to see why a readable
label can still need camera or lighting adjustment. The project decodes one
photographed label and two controlled copies through **Read barcodes (ZXing)**,
then checks them with **Data Matrix quality preflight**. Install the optional
reader with `python -m pip install -e ".[barcodes]"` if it is missing.

| Filmstrip ticket | Decoded value | Preflight verdict |
| --- | --- | --- |
| `01_clear_photo.png` | `case-165` | Pass. Contrast is 0.62 and the full margin is observed. |
| `02_low_contrast.png` | `case-165` | Fail. Contrast is 0.26, below the configured 0.40. |
| `03_clipped_quiet_zone.png` | `case-165` | Fail. About 73% of the sampled margin is fully inside the crop. |

Select a filmstrip ticket to see the verdict outline. Inspect the preflight
block's `report` for its four pattern scores, estimated pixels per module,
observed margin and failure reasons. Choose **Results → Validation image
sets → Data Matrix preflight controls** to check all three verdicts and the two
expected reasons.

![Clear crop of the photographed Data Matrix symbol](assets/01_clear_photo.png)

## Wire your own check

Connect the same original 8-bit image to the decoder and preflight. Connect the
decoder's `codes` to preflight and route the preflight `report` to **Final ticket
judgment**. Leave at least one full module of background around the symbol on
all four sides, including in the image sent to preflight. The decoder reports
the symbol dimensions and oriented corners so the checker can follow rotated
or skewed labels.

Tune contrast, source pixels per module, outer pattern agreement and visible
margin lightness on representative captures. Choose light-on-dark polarity
when appropriate. See the [barcode guide](../../../docs/barcode-reading.md#data-matrix-camera-image-preflight)
for the measurements and their scope.

## Image credit

Dynamsoft Corporation's **Skewed Data Matrix** dataset, © 2026, CC BY 4.0.
This example crops the real `case-165` symbol and uses the crop to generate the
low-contrast and clipped-margin controls. [Pinned publisher dataset](https://github.com/Dynamsoft/datasets-from-dynamsoft/tree/12ab5aa7cc0f9070242c5c9f707d1b54f618bc80/skewed-datamatrix) ·
[Publisher license](https://github.com/Dynamsoft/datasets-from-dynamsoft/blob/12ab5aa7cc0f9070242c5c9f707d1b54f618bc80/LICENSE) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ·
[Image hashes and changes](provenance.json).

Run `build_example.py` in the app environment to regenerate the saved project
and images from the pinned bundled photograph.


## Locate a weak clock pattern

Open [local_clock_contrast.json](local_clock_contrast.json) and choose
**Run All**. The second image reduces contrast over four modules along
the oriented top alternating edge. Both images still decode `case-165`,
match all four outer patterns, and retain a full light margin.

| Input | Pooled contrast | Weakest clock pair | Ticket verdict |
| --- | ---: | ---: | --- |
| Original photograph | 0.624 | 0.557 | Pass |
| Local contrast edit | 0.616 | 0.227 | Fail, four pairs below 0.38 |

The filmstrip draws short red segments between weak module centers.
Open **Check pooled contrast and neighboring clock modules → Report**
and expand **clock_pair_contrast** to see the weakest pair on each
alternating edge and the measured contrast for each flagged pair.
The coordinates in **modules** are zero-based `[column, row]` on the
oriented symbol grid.

Choose **Data Matrix clock contrast** from **Results → Validation image
sets** to verify both outcomes. This saved replay enables the 0.38 limit.
Existing projects use zero, which disables the local verdict.
[Edit and source hashes](local_clock_contrast_provenance.json).
Run `build_local_clock_contrast.py` in the app environment to rebuild it
from the attributed crop.
