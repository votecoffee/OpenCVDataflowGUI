# Verify a Data Matrix manifest

Install the optional **barcodes** extra, open [project.json](project.json),
and click **Run once**. Both readers scan the same real Dynamsoft
photograph. Each must find one copy of `case-111`, `case-117`, and
`case-184`. The tiled branch supplies the final ticket judgment.

| View | Decoded records | Required payloads found | Judgment |
| --- | ---: | ---: | --- |
| Whole frame, selected manifest | 25 | 2 of 3 | Fail. `case-117` is missing. |
| Overlapping tiles, selected manifest | 32 | 3 of 3 | Pass. |
| Overlapping tiles, full sheet | 32 | 31 of 56 | Fail. 25 are missing and `case-229` is unlisted. |

Open **Verify whole-frame payloads** and **Verify tiled payloads** to
compare their reports. The filmstrip labels the tiled matches on the
photo. Open [full_sheet.json](full_sheet.json) to check all annotated
payloads, including the 25 still absent after tiled search. The three
selected labels were chosen to demonstrate the difference between the
two search settings. On each graph, **Results → Validation image sets**
checks the saved final verdict.

## Reuse the verification

Wire the barcode reader's **Codes** output into **Verify barcode
manifest**. Enter exact text and quantities under **Required counts**,
for example `{"A-123": 2, "B-101": 1}`. You can also wire an equivalent
object from a recipe to **Manifest**. The connected value takes
precedence. Leading zeroes, letter case and whitespace must agree with
the reader's decoded text. Use the same reader text mode when you teach
and run the recipe.

Each record counts once. Use the reader's repeated-detection suppression
when scanning overlapping tiles. Under **Unlisted → Allow**, unlisted
reads appear in the report and leave the verdict unchanged. Surplus
copies of a listed payload still fail. The default **Reject** also fails
on unlisted text. The overlay marks all copies of an over-counted
payload so an operator can review their locations.

This check compares decoded text and counts. The publisher's full-sheet
manifest supplies expected text, while the graph derives observed text
and locations from the image. The result describes this fixed photograph.

[Dataset source, preparation and CC BY 4.0 attribution](../datamatrix_reading/SOURCES.md) ·
[Photo hash and annotated manifest](assets/provenance.json).

Run `python examples/applications/datamatrix_manifest/build_example.py`
from the repository root to rebuild from the bundled photograph and
annotations. The replay was verified with ZXing-C++ 3.1.1.
