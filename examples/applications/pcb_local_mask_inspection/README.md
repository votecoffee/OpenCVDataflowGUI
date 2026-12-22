# Local PCB mask defects

Open [project.json](project.json) and choose **Run All**. The graph segments
the blue foreground of a real VisA PCB photograph in HSV. It compares
each sample with the taught mask from that photograph. Review the raw
differences and the boxes around patches that exceed the local limit
in the filmstrip.

The recipe uses a 3 px boundary tolerance and allows up to 800 px² of
total missing or extra foreground after that tolerance, per direction.
Each connected patch may cover up to 120 px². A patch at the limit passes.

| Ticket | Missing beyond tolerance | Extra beyond tolerance | Largest patch | Final result |
| --- | ---: | ---: | ---: | --- |
| Original photograph | 0 px² | 0 px² | 0 px² | Pass |
| Shift right by 2 px | 0 px² | 0 px² | 0 px² | Pass |
| Scattered loss | 124 px² | 0 px² | 76 px² | Pass |
| Corner chip | 277 px² | 0 px² | 277 px² | Fail for one missing patch |
| Interior void | 245 px² | 0 px² | 245 px² | Fail for one missing patch |
| Extra tab | 0 px² | 425 px² | 425 px² | Fail for one extra patch |

Select **Check total and connected defect areas** and open **Measurements**
to see the largest patches' pixel bounds. The 2 px shift changes 1,250
pixels in each direction before tolerance. The background and foreground
edits are controlled changes to the real photograph. The three rejected
cases still fit the total-area limits. To verify all six ticket verdicts
and the named failure reasons, run **Results → Validation image sets →
PCB local area controls**.

## Reuse the check

Connect binary sample and reference masks in a common pixel grid. Set
**Area basis** to **Beyond tolerance** to allow small boundary differences,
or **Raw** to count every selected difference. Set each component limit to
−1 to disable it. Set **Connectivity** to **8** to join diagonally touching
pixels. The total and connected area limits can be applied independently.

These settings demonstrate the inspection logic in a prepared image grid.
Production use needs a qualified segmentation and a fixed view or a
separate registration step. The replay supplies no physical area scale.

## Source and reproducibility

The photo is VisA PCB2 normal image 0000 by Yang Zou, Jongheon Jeong,
Latha Pemula, Dongqing Zhang, and Onkar Dabeer, ECCV 2022, CC BY 4.0.
This example uses the existing 480×320 prepared copy. The board mask
and controlled edits were produced for this example.
[Published photo and attribution](../../assets/photograph-sources.md#visual-anomaly-visa-pcb-photographs) ·
[Preparation](../../assets/showcase/SOURCES.md#visa-pcb-photographs) ·
[Asset hashes and edit coordinates](assets/provenance.json).

Run `python examples/applications/pcb_local_mask_inspection/build_example.py`
from the repository root to rebuild the assets and graph without downloads.
