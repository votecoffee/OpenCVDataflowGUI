# Native HMM OCR

Open a project and select **Run Once**. The reader uses the same pinned
OpenCV KNN classifier in all four projects.

| Project | Printed word | Native read | Ticket |
| --- | --- | --- | --- |
| [Ambiguous PORT](ambiguous_port.json) | PORT | PORT | Pass |
| [Unconstrained PORT](unconstrained_port.json) | PORT | poRT | Pass |
| [Bright LOT5](bright_lot.json) | LOT5 | LOT5 | Pass |
| [Outside the lexicon](outside_lexicon.json) | ZEBRA | zEBRA | Fail |

The first two projects use the same pixels. With uniform transitions,
the classifier favors `poRT`. With the configured lexicon, Viterbi
decoding returns `PORT`. The unconstrained graph passes on read count.
The strict lexicon graph rejects `zEBRA` and keeps the raw read visible.

## Using the block

Add **Recognize text (native HMM)** from **OpenCV → Scene Text Detection (text)**.
Wire an image and optionally an OCR region list. Use one word per crop. A
mask or region limits foreground extraction. Select the printed-text
polarity and configure a classifier file with its SHA-256. The native
classifier uses a fixed case-sensitive ASCII alphabet of 62 characters.

Each read includes the source crop, its foreground bounds, the decoded
word, the native Viterbi path score, and its acceptance status. On the
PORT crop, the path score is about **0.000154678** with the lexicon and
**0.0000000112793** with uniform transitions. The score depends on the
word length and transition model. Qualify any score threshold on the
configured job. Strict lexicon membership and minimum accepted read count
are separate judgment controls.

The examples pin the generated transition matrices and the classifier
hash. Change the lexicon and update or clear the transition pin when you
intentionally change that prior. The read report records the effective
hash and method. See the [fixture bounds](truth.json) and
[classifier attribution](SOURCES.md). [OpenCV scene text recognition](https://docs.opencv.org/5.0/extra_modules/text_recognize.html)
