# Saved image hash catalogs

Open [search_perceptual.json](search_perceptual.json) and select **Run Once**.
The search compares a JPEG of the reference bracket to three stored hashes.
The result identifies `bracket.png` with a distance of 0 bits and a limit of
4 bits. Select **Find nearest image → Results** to inspect the image ID,
ranked scores, catalog revision, and threshold. The query image can be
displayed with a result label.

| Project | Run | Expected result |
| --- | --- | --- |
| [Search with Perceptual Hash](search_perceptual.json) | Run Once | `bracket.png` at 0 differing bits |
| [Search with Color Moment](search_color_moment.json) | Run Once | `bracket.png` at about 1.168 distance, within 3.0 |
| [Search with Radial Variance](search_radial_variance.json) | Run Once | `bracket.png` at about 0.99993 similarity, above 0.95 |
| [Reject an unrelated image](reject_foreign.json) | Run Once | No matches at the 4-bit limit |
| [Build a perceptual catalog](build_perceptual.json) | Run All | `built-image-hashes.json` containing three reference IDs |

The build project takes the filenames from the image source's tickets.
For your own project, set the batch size to the number of reference
images, or connect a list of precomputed hashes to **Build image hash
catalog**. The builder also accepts an optional list of IDs, in the same
order as the hashes. Set the save path to a new filename for each build.
Then point **Load image hash catalog** at that file and use the same hash
method and settings to compute query hashes.

The JSON file holds only IDs, hashes, the hash settings and a content
revision. Catalogs are limited to 2,048 entries and 8 MiB. The search
uses lower Hamming distance for Average, Perceptual, Block Mean and
Marr–Hildreth, lower native distance for Color Moment, and higher cyclic
correlation for Radial Variance. Thresholds are inclusive. Equal scores
retain catalog order. Radial Variance needs image and hash variation.
These hashes help retrieve near-duplicates from a known set of captures.
Choose thresholds using representative images for your own inspection.
[OpenCV image hashing API](https://docs.opencv.org/5.0/extra_modules/img_hash.html)

The fixture generator creates the original synthetic reference panels,
JPEG query, checker-pattern negative, and seven catalogs. The fixtures
are covered by the repository license.
