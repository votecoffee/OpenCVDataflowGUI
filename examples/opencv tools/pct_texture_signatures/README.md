# PCT texture signatures

Open [normal_texture.json](normal_texture.json) and select **Run Once**. The
reference and sample show the same synthetic surface with mild image noise.
The PCT distance is **0.2070**, below the **0.50** limit. Then run
[defect_texture.json](defect_texture.json). Its patch adds a high-frequency
contrast pattern and scores **1.1283**, which fails the final ticket judgment.
The PNGs are original fixtures covered by the repository license.

## Using the blocks

In **OpenCV → Extra 2D Features (xfeatures2d)**, wire **PCT texture signature**
to the reference and sample images. The example uses the same 112 × 84
rectangle and 640 sampled pixels on each image. Use a region or mask to
select the patch. A sample inside a nonrectangular selection needs its
entire contrast and entropy neighborhood to fit the selected pixels.
Inspect the output image to see the patch boundary and cluster centers.
Circle size indicates relative cluster weight. Both position weights must
be enabled to draw the centers. The block accepts 8-bit source images up
to 2,097,152 pixels and preserves their encoding for display.

Set the seed, sampling distribution, and initial seed count to control
repeatability. Tune the cluster limits, distance and pruning in the block
editor. OpenCV starts its clusters with unit weight, so the drop threshold
must stay below 1. Window radius, grayscale bits, and the seven feature
weights and offsets control what the signature measures. Position features
use coordinates normalized to the patch bounds.

Wire the two signature outputs to **PCT signature distance**. Use the same
feature settings on both branches. The default comparator gives each
signature unit total weight. The native weight mode retains OpenCV's
max-normalized cluster weights. Derive a threshold from representative
passing and defective samples for the job. The example wires the distance
to **Final ticket judgment** to record a decision for the sample ticket.

The report identifies how the distance was evaluated. It uses OpenCV SQFD
for the usual range and double precision when subtracting nearly equal
terms. Chebyshev comparison uses the symmetric absolute difference.
[OpenCV SQFD](https://docs.opencv.org/5.0/extra_modules/classcv_1_1xfeatures2d_1_1PCTSignaturesSQFD.html)
