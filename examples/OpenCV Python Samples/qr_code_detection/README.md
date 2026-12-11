# Locate and read QR codes

These projects recreate the image modes of
[OpenCV's QR sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/qrcode.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). Bundled labels replace the sample's
external images and camera input.

## Read one symbol

Open [the single-symbol project](single_qr.json) and click **Run**.
The Standard and ArUco readers both decode `PART-2048`. Open a reader's
**Results** tab to see the decoded text, outline, orientation arrows
and sampled **Rectified** module grid.

## Locate and read multiple symbols

Open [the multi-symbol project](locate_and_read_multiple_qr.json) and click **Run All**.
Each image goes through two **Locate QR symbols** branches and two **Read QR
codes** branches. Use **Count**, **Detections**, and **Codes** to compare
outputs. Detection counts symbol locations. Reading counts decoded payloads.

| Input | Located by each detector | Decoded by each reader |
| --- | --- | --- |
| [Two intact labels](assets/two_labels.png) | Two | `PART-2048`, `LOT-017A` |
| [Damaged label](assets/damaged_label.png) | Two | `PART-2048` |

On the damaged image, the finder patterns remain available for locating both
symbols, and damage to the right label prevents decoding its payload. The
locators require two symbols. The readers require one payload so you can
review the partial result. Set **Minimum reads** to two to make the damaged
ticket fail when both payloads are required.

Location outputs are expressed on the original image grid. The orientation
arrows describe that 2D quadrilateral. The sample graphs use fixed offline
inputs and per-block mode and backend controls. To try the live workflow,
replace the image-file source with a camera source. To save a result
image, connect a branch's **Overlay** to **Save image**.

## Fixtures

These original synthetic images are distributed under the repository's
MIT license. OpenCV generated version 2, error-correction level M QR
symbols at seven pixels per module with a four-module quiet zone. The damaged
fixture erases an 8 × 8 square of modules inside the right symbol.

| Image | SHA-256 |
| --- | --- |
| single_label.png | 469312108bda31e7c9a8b1bda681061480dfce11b96ac3dcb79b3c875869ecbc |
| two_labels.png | e970430a3ba4dd139220addc18d4c9575e00799d99361a9e6ea44a23795caf54 |
| damaged_label.png | 176f1ec25593c675bb45cf97270f0370dbbc8e611c7360d8d5f8b2dbfa64952c |
