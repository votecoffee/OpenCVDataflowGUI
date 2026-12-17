# Sources

The two volume controls are generated from known slopes, height steps,
cell pitches and missing cells. Their volume targets follow directly
from the authored geometry.

The T-LESS scan uses scene 2, frame 13 of the PrimeSense test set,
published by Tomáš Hodaň, Pavel Haluza, Štěpán Obdržálek, Jiří Matas,
Manolis Lourakis and Xenophon Zabulis. The accompanying paper is
*T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less Objects*,
WACV 2017. The data and this derived crop are CC BY 4.0.
[Dataset and paper](https://cmp.felk.cvut.cz/~hodanto2/darwinset/) ·
[Pinned dataset mirror](https://huggingface.co/datasets/bop-benchmark/tless/tree/5fd309a04476a842d93abfb584fba9ee7caecdf1) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The published depth values were backprojected using the supplied camera
intrinsics. This example crops those measured XYZ rows in camera-frame
XY around the part and writes them in millimetres to `assets/tless13.ply`.
It uses the measured first returns within the crop.

For the acquired volume comparison, two visible background strips supply 4,656
table points. A least-squares plane in camera coordinates fits the measured
camera-Z values with a residual RMS of about 1.09 mm. The reference PLY samples
this derived plane once at each grid cell center. The same fitted datum serves both comparisons. The authored rectangles are nested and both use the unchanged
recorded scan. The larger rectangle includes cells whose depth is unavailable
or too mixed to use. The [fit, footprint bounds, and file hashes](tless_volume_provenance.json)
record the derivation. Rebuild the reference and masks with
[build_tless_volume_assets.py](../dev/build_tless_volume_assets.py) using the
application's Python environment.

- Source depth SHA-256 `a14fed87d6dd90bcf3da9153a3100a81322634853e47278714f21e685cde34d5`
- Source camera calibration SHA-256 `84d4a7b2106ed19c59d11da0fa406a763bd408c8585a77b8f44e5d3d7b300d9b`
- Input backprojected cloud SHA-256 `9b63b11396a747f1b2051c4a2ebb34a19086e76d10a8bf81f382f547687fa3e4`
- Derived crop SHA-256 `6b7b3a36f219c47602a52aeeb40797eee21d968ac7165ab088b943e1825f02ef`
