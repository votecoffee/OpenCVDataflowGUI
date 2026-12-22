# Printed tracking-number verification

With the [barcode and Tesseract runtimes](#runtime-and-reuse) available,
open [project.json](project.json) and choose **Run All**. The ToolBlock decodes Code 128, selects the tracking barcode by
its `1Z` prefix, and uses its corners to straighten the printed line below it.
Tesseract reads that line independently. The comparison removes ASCII
whitespace and checks exact text equality.

| Ticket | Replay result |
| --- | --- |
| `IMG_8745.jpg`, `IMG_8747.jpg`, `IMG_9568.jpg` | Printed and encoded tracking numbers agree. |
| `IMG_9591.jpg` | OCR reads `OOP` where the barcode contains `00P`. The original capture remains a documented false reject. |
| `printed_mismatch.png` | The edited printed number ends in `5359`. Its barcode still ends in `5354`. |
| `missing_print.png` | The tracking symbol decodes. The printed field yields no accepted words. |
| `missing_barcode.png` | The routing barcode still decodes, but the tracking anchor is absent. The OCR stage receives no region. |

The filmstrip shows the printed field, OCR word boxes, and final ticket
verdict. Open `report` to review the original and normalized reads. The
**Printed tracking label controls** validation set scores **6 of 7** with the
retained false reject on `IMG_9591.jpg`. The three edited controls each have a
preferred failure reason.

## Runtime and reuse

Install the optional `barcodes` extra in the application environment. Use
the [Tesseract setup instructions](<../../Optional packages/Tesseract/README.md#tesseract-runtime>)
if Tesseract is missing. This project includes English language data and
checks its SHA-256 before recognition.

Import [label_text_verification.toolblock.json](toolblocks/label_text_verification.toolblock.json)
into another graph and connect an 8-bit ticketed image. Copy the included
`assets/tessdata` folder into that project at the same relative path, or set
the inner Tesseract block's path to equivalent pinned English data. Set the
barcode prefix, the printed rectangle in normalized barcode coordinates,
and the print threshold for your fixture. The decoder must find exactly one
matching anchor. The normalization menu can also require literal equality or
ignore ASCII letter case. Digit and letter identities remain distinct.

These settings were verified on a small photographed label set with one
layout. New print and capture conditions need their own validation. The
[image and language-data credits](SOURCES.md) list the original members and
edited controls. Run `build_example.py` in the application environment to
regenerate the project from the repository's source assets.

## Find the words behind a mismatch

Open [mismatch_review.json](mismatch_review.json) and choose **Run All**.
The comparison highlights the disagreeing OCR words in red on the
original photograph and keeps the normalized difference spans in
`report.review`. The boxes cover whole observed words.

| Frame | Printed read | Barcode read | Filmstrip annotation |
| --- | --- | --- | --- |
| `IMG_9591.jpg` | `OO` | `00` | The red box surrounds `OOP`. The normalized span is [5, 7). |
| `printed_mismatch.png` | `9` | `4` | The red box surrounds `5359`. The normalized span is [17, 18). |

Spans are zero-based and exclude the end position. The original
`project.json` still records the real OCR false reject. In **Tracking label
mismatch review**, that same failure is an expected diagnostic result,
alongside the edited mismatch and the two unavailable-read controls.
The exact comparison and its failure reasons stay the same.

Enable **Diagnose differences** in **Compare printed text with barcode**.
To highlight words, connect the **Words** output from the same Tesseract
read as **Text** and overlay the comparison's **Result graphics** on the
original image. The report keeps spans for a character missing from the
printed read. Such a span has no observed OCR pixels to box.

Use the [runtime and data setup](#runtime-and-reuse) above.
Run `build_mismatch_review.py` to regenerate the companion graph.


## Check confidence on an exact read

Open [word_confidence.json](word_confidence.json) and choose **Run All**.
The graph uses the same exact tracking comparison and also requires an
OCR word score of at least **0.85**.

| Frame | Text comparison | Lowest OCR word score | Ticket |
| --- | --- | ---: | --- |
| Original `IMG_8745.jpg` | Exact match | 0.897 | Pass |
| `blurred_print_confidence.png` | Exact match | 0.774 | Fail for low word confidence |
| `IMG_9591.jpg` | `OO` versus `00` | 0.896 | Fail for a text mismatch |

The filmstrip boxes the blurred word `50` in amber. Actual text
disagreements use red boxes. Open the comparison's **Report** to see
`text_matches` alongside the final result, and `confidence.low_words`
for each low-scoring word and its box in the OCR crop. A low score
keeps the original observed text in the report.

Use **Minimum word confidence** in **Compare printed text with barcode**
and wire **Words** from the same OCR read as **Text**. The floor is
inclusive. Zero leaves the confidence check disabled. Keep the OCR
block's own word filter low enough to retain the words you want
reviewed. The saved floor illustrates a decision on this label set.
The reported scores use Tesseract 5.5.1 and the bundled English data.

Select **Tracking label word confidence** under **Results → Validation
image sets** to verify all eight expected outcomes, including the already
documented mismatch on `IMG_9591.jpg`. The blur control edits only the
printed field of a [credited photograph](SOURCES.md). Use the
[runtime instructions](#runtime-and-reuse) above and run
`build_word_confidence.py` to regenerate the replay.
