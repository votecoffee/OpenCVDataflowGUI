# Cellpose-SAM on fluorescence nuclei

Open [cellpose_nuclei.json](cellpose_nuclei.json) after setting up the
[isolated runtime](../../../docs/cellpose.md#runtime-and-weights). The graph
reads a 224 × 224 grayscale fluorescence crop, detects nuclei on CPU, and
compares the resulting measurements with **30 manually labeled instances**.
Select the segmentation block to review the instance boxes, labels, flow
colors, and foreground scores.

The verified CPU run found 28 instances. All 28 matched distinct manual
instances at mask intersection over union of at least 0.5.

## Checkpoint

For this graph, place the [publisher's cpsam_v2 checkpoint](https://huggingface.co/mouseland/cellpose-sam/blob/b415529/cpsam_v2)
at `.local/models/cellpose/cpsam_v2` under the repository root. Its SHA-256 is
`0f1cc3f7ecdd8a037a57c6c48d9d8921391be4cbce3fa9f13c3e3a2e1253c667`. If you copy
the project elsewhere, set **Model path** to the local checkpoint. The
model is a separate download. Review the publisher's model and training
data terms for the intended use. [Model card](https://huggingface.co/mouseland/cellpose-sam)
· [Cellpose project](https://github.com/MouseLand/cellpose)

## Image and labels

BBBC039v1, Caicedo et al. 2018, Broad Bioimage Benchmark Collection,
CC0 1.0. The example uses a center crop from the publisher's test partition.
Image samples retain their original 16-bit depth. The manual color mask is
decoded to separate integer IDs by color and connected component. Some
instances reach the crop boundary.
[Dataset, citation, and terms](https://bbbc.broadinstitute.org/BBBC039)
· [Source members, hashes, and crop](assets/sources.json)

[build_example.py](build_example.py) regenerates the project and crop in a
new destination using the three publisher ZIPs named `bbbc-images.zip`,
`bbbc-masks.zip`, and `bbbc-metadata.zip`.
