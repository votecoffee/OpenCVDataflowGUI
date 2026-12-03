# Appearance-assisted contour matching

Open [correct_markings.json](correct_markings.json) and select **Run Once**.
Then open [lookalike_markings.json](lookalike_markings.json). Both samples
use the same affine deformation of the reference outline. The look-alike
changes the brightness of the stripe and dot. The contour scores tie,
and the appearance term separates the samples.

| Sample | Geometry | Appearance | Combined | Ticket at 0.08 |
| --- | ---: | ---: | ---: | --- |
| Matching markings | 0.03546 | 0.00512 | 0.05592 | Pass |
| Altered markings | 0.03546 | 0.01625 | 0.10047 | Fail |

The graphs use an appearance weight of 4, a shape weight of 1, and a
bending weight of 0.3. The example generator records the affine
deformation and creates all three original synthetic images.

## Using the block

Wire the two ordered contours or contour collections and their matching
images to **Compare contours and appearance**. Each contour must use the
pixel coordinates of its paired image. The block checks available frame
and ticket metadata for each pair. Select the contours through their
collection indices.

The default metric measures squared differences in normalized grayscale
intensity, weighted toward the aligned contour by a Gaussian window.
Choose its radius with **Appearance sigma**. A coverage check rejects
comparisons with insufficient shared image support. The block emits the
original sample image, its contour overlay, and both distance components.
Appearance compares the images after one fit. The alignment can use a
thin-plate spline or an affine transform.

**OpenCV byte cost** reproduces the original `setImages` method on
equal-size images. Its 8-bit subtraction clips negative differences,
so contrast direction affects the score. Qualify thresholds for the
chosen metric and weights. [OpenCV shape context API](https://docs.opencv.org/5.0/extra_modules/classcv_1_1ShapeContextDistanceExtractor.html)
