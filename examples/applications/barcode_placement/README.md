# Verify barcode placement on a shipping label

Open [project.json](project.json) and choose **Run All**. Both tickets contain
the same routing and tracking Code 128 payloads. The inspection catches a
placement error that checking the quantities alone would miss. Install the
[optional ZXing backend](../../../docs/barcode-reading.md) to run
the project.

| Ticket | Exact quantities | Slot verdict |
| --- | --- | --- |
| `01_as_photographed.png` | Both payloads present once | Pass. Routing is above tracking. |
| `02_swapped.png` | Both payloads present once | Fail. Each slot contains the other payload. |

Open the filmstrip to compare the green and red slot outlines. The manifest's
`match_fraction` is 1 in both cases because both counts match. Use `passed` or
the ticket judgment for the combined decision. The `placement_check` report
lists each slot's expected text, measured centers and observed text. Choose
**Results → Validation image sets → Barcode placement controls** to score both
tickets and the expected failure reason.

![The routing barcode above the tracking barcode in the photographed label](assets/01_as_photographed.png)

To adapt the example, set **Required counts** and **Placements** on
**Verify barcode manifest**. Each placement has a name, the exact decoded text,
and a rectangle `[x, y, width, height]` in the reader's image pixels. Teach the
rectangles in a fixed camera view or feed the reader an aligned image. Each
slot needs exactly one decoded center, and the slots must not overlap.

## Image credit

**UPS Synthetic Shipping Label Dataset**, Dynamsoft, 2025, creator G
(Dynamsoft), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Pinned dataset](https://github.com/Dynamsoft/datasets-from-dynamsoft/tree/ba77c0c64aedddb4553c91ca7e9db46e1ab86af7/UPS-Synthetic-Labels).

The photos show a synthetic shipping label. Both derived PNGs use the resized
`IMG_8745.jpg` from the [shipping-label example](../shipping_label_barcodes/README.md#dataset-credit).
The first crops rows 505–1079 and columns 170–1249. The second exchanges
crop-relative full-width rows 20–219 and 347–546 to create a controlled failure.
The derivatives retain CC BY 4.0. Run `build_example.py` in the app environment
to reproduce both assets and the graph.
