# PCB color-inspection image sources

**VisA PCB2**, Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and
Onkar Dabeer, *SPot-the-Difference Self-Supervised Pre-training for Anomaly
Detection and Segmentation*, ECCV 2022. [Publisher](https://registry.opendata.aws/visa/)
and [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).

The two sample PNGs are exact copies of the repo's 480×320
[showcase photographs](../../assets/showcase/SOURCES.md), produced by
aspect-preserving resizing and letterboxing the original files. The upstream
member names and original hashes are in the
[photograph sources register](../../assets/photograph-sources.md).

| Prepared image | SHA-256 |
| --- | --- |
| `visa-pcb2-0000.png` | `f0bde89a9c4adc33c69d601e00f1ad4bd2de5d4b224c0f62c13cbe26875aa196` |
| `visa-pcb2-0621.png` | `13daf00298a1da4792230c28f011b37f5203d775837fab75afde514d07e5f248` |

Both edited controls derive from `visa-pcb2-0621.png`.
`wrong_solder_mask.png` blends amber into the right zone and its local
surroundings while retaining some source texture. `glare_lower_mask.png`
replaces the left half of the lower zone with white pixels to exercise the
lightness and coverage limits. Both derivatives retain CC BY 4.0.
Rectangles, tolerances and expected outcomes are authored for this example.

The reference-patch replays use the same VisA photographs and existing
controls. They apply a uniform linear-light multiplier of 0.62, 0.90 and
0.95 in BGR order, retain clipped glare in the lower material zone, and
provide two separate witnessed faults. One replaces the upper-right
reference patch with white. The other attenuates that patch by 0.67 in
linear light. No reference rectangle overlaps an inspected material zone.
[Derivative and source hashes](reference_patch_evaluation.json).

The local color controls edit the pinned second VisA PCB2 photograph.
One blends amber into a 5 × 5 patch. The other replaces a 5 × 6 patch
with white to simulate local saturation. The
[edit record](local_color_provenance.json) pins the derivative hashes
and exact pixel rectangles. The CC BY 4.0 license applies to both.

The [uniformity controls](uniformity_provenance.json) use the same pinned
second photograph. They apply alternating L* offsets of ±4 or ±12 within the
right solder-mask zone in Lab, then convert the edited rectangle back to 8-bit
BGR. The derivatives retain CC BY 4.0.
