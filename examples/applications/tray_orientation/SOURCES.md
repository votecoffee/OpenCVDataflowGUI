# Image source and license

The crop in `assets/part.png` comes from *T-LESS: An RGB-D Dataset for 6D Pose
Estimation of Texture-less Objects* (WACV 2017), by Tomáš Hodaň, Pavel Haluza,
Štěpán Obdržálek, Jiří Matas, Manolis Lourakis, and Xenophon Zabulis.
The photo and mask are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See the [T-LESS project](https://cmp.felk.cvut.cz/t-less/) and
[BOP dataset catalog](https://bop.felk.cvut.cz/datasets/).

The [BOP mirror](https://huggingface.co/datasets/bop-benchmark/tless/tree/5fd309a04476a842d93abfb584fba9ee7caecdf1)
provides `tless_test_primesense_bop19.zip`. The capture is PrimeSense scene
`000001`, frame `000220`, instance index `000002` (object ID 29).

| Input under `test_primesense/000001` | SHA-256 |
| --- | --- |
| `rgb/000220.png` | `debde75c45f98e9fac60316a0d0aa3be40b3f6d2ed78f17cef39793c32210f38` |
| `mask_visib/000220_000002.png` | `2b3d382f0e90846697d243fa8e0643ba51764abd245532a60eae92535c26ccf1` |

The visible mask supplies alpha. The crop starts at pixel (373, 146) and is
160×171 pixels. Transparent pixels have zero color values. The SHA-256 of the
prepared crop is `fcdf77e50d9ffb117af864dabf60b8388642f0d9c594e965c59c679f0b232d51`.

The builder rescales the cutout to 67×71 pixels, rotates it in the image plane,
and composites it over a drawn tray. The reference and four derived control
images carry the same CC BY 4.0 license as the source crop. The positions,
rotations, missing part, and extra part are generated test conditions.

The footprint controls add two images with the upper-left photographed part
shifted 18 and 34 pixels to the right of its nominal position, respectively.
The pocket outlines and all part angles use the original centered control.

The seating replay adds `11_position_within.png` and `12_position_shifted.png`.
These translate the upper-left cutout by (+3, −2) px and (+9, 0) px in image
coordinates while retaining the other poses and the original tray drawing.
The derivatives retain the source crop's CC BY 4.0 license.

The fiducial replay adds four generated markers to the attributed tray
composites. Two controls apply a defined perspective warp to the
composite. The marker-ID control replaces ID 23 with ID 42 before applying
the same transform. The [provenance record](fiducial_registration_provenance.json)
pins the source images, derived views and exact centers.
