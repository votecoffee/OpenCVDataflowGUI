# VisA surface inspection sources

**Visual Anomaly (VisA)** by Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing
Zhang and Onkar Dabeer, *SPot-the-Difference Self-Supervised Pre-training for
Anomaly Detection and Segmentation*, ECCV 2022. The publisher provides the
photographs and pixel labels under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Dataset and attribution](https://registry.opendata.aws/visa/).

The example uses the `candle` category. From the [pinned publisher one-class split](https://github.com/amazon-science/spot-diff/blob/2a692ab575001cbde74d402d897a7286086c6199/split_csv/1cls.csv),
the cohort takes the first six normal training members, first four normal test
members, and first four anomalous test members in member-name order. The full
selection, original member URLs, and SHA-256 hashes are in
[source_manifest.json](source_manifest.json). Original files were retrieved
from the [pinned VisA mirror](https://huggingface.co/datasets/imaadd05/visa-anomaly-detection/tree/912ae1aa35ac0791e64524a42342850af1605363).

Changes to the licensed material consist of resizing the 1284×1168
photographs to 642×584 using area interpolation, converting the publisher
labels to binary masks and resizing them with nearest-neighbor interpolation,
and saving the derived assets as PNGs. The masks are used only to assess
localization. The resized images and masks retain CC BY 4.0.

The localization replay packages each of the four prepared anomalous test
photos with its binary label in the PNG alpha channel. It uses lossless
packing. The color channels and annotation pixels match their prepared
source files exactly. The annotation branch is used for comparison in this
review project, and the primary inspection still reads the separate photos.
