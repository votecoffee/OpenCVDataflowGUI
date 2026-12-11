# Automatic panorama and scan stitching

Choose a project and click **Run All** to replay its three source images.
**Collect three inputs** waits for the entire batch before the stitch block
runs. Open the stitch block's Results to see the composite and coverage.

| Saved project | What it demonstrates |
| --- | --- |
| [Panorama](panorama.json) | Register three rotating pinhole views and project them onto a spherical canvas. The center image connects two outer views that do not directly overlap. |
| [Scans](scans.json) | Register three overlapping planar tiles from left to right and reconstruct a PCB photograph. |

## Panorama

The graph fits camera rotations and verifies the overlaps before rendering.
It anchors the panorama at the center view. The fixtures have true yaw angles
of −36°, +36°, and 0° in replay order. Open **Layout** to inspect camera
estimates and **Coverage** to see supported pixels. The estimated panorama
canvas can vary slightly between replays.

## Scans

The three tiles come from one 480 × 320 photograph, with known horizontal
offsets of 0, 118, and 240 pixels. The saved scan uses **Translation** for
this controlled input. For views that also rotate or change scale, the
stitch block offers **Similarity**. Inspect **Layout** to see the registrations
and pairwise overlap.

## Sources

Adapted from the [OpenCV Stitcher sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/stitching.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
The two graphs implement the sample's panorama and scan workflows with the
app's separate panorama and scan blocks, each with its own coverage and layout
outputs. To export an image, connect a **Save image** block to the stitch output.

The panorama uses the repository's
[synthetic rotating views](<../../opencv tools/rotating_panorama/README.md>).
The scan crops are derived from the bundled
[VisA PCB2 photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs)
under CC BY 4.0.
