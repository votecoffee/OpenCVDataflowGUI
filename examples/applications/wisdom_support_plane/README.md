# Separate a real tote floor and parts

Open [project.json](project.json) and run once. The graph fits a support plane
to one exposed floor patch in a real WISDOM RGB-D capture. It then identifies
returns more than 4 mm toward the camera from that plane. Open the filmstrip
result to see the retained color pixels.

| Result | What to inspect |
| --- | --- |
| **Fit and separate the measured floor** | The fit uses 38,799 eligible pixels from the taught patch. At 1 mm tolerance, 37,899 support the plane. Their inlier RMS is 0.34 mm. |
| **Measure withheld floor residual RMS** | A separate patch of 37,852 pixels has a 3.16 mm orthogonal RMS residual. |
| **Score held-out floor and annotated parts** | The graph classifies 37,100 of 37,852 held-out floor pixels and 45,438 of 46,874 publisher part pixels correctly. Mean IoU is 94.92% on these scored pixels. |

The fit mask selects the pixels that teach the plane. The other floor patch
and the publisher's visible-part labels are used for scoring. The rest of
the crop is outside that evaluation. The displayed foreground can include
other surfaces above the plane. Inspect **Pixel agreement** in the
score block to see where the reference and measured classification differ.

Open [strict_support_hold.json](strict_support_hold.json) to replay the same
capture at a 99.5% minimum inlier fraction. The measured 97.68% support
causes an `insufficient_plane_support` hold. The block publishes the
validity mask and fit report. The dependent score and foreground image
remain inactive.

Both saved projects select **Pinhole** for backprojection and run offline
with the supplied PNGs. See the [support-plane contract](../../../docs/vision-3d.md#separate-a-support-plane)
for the available backprojection settings. Copy the example folder with its
assets to run it elsewhere.

## Data and provenance

The crop uses frame 140 of WISDOM-Real-Full, published by the Regents of the
University of California, Berkeley. Michael Danielczuk, Matthew Matl, Saurabh
Gupta, Andrew Li, Andrew Lee, Jeffrey Mahler and Ken Goldberg describe the
dataset in *Segmenting Unknown 3D Objects from Real Depth Images Using Mask
R-CNN Trained on Synthetic Data*, ICRA 2019. The depth PNG keeps the existing
0.05 mm quantization. The graph shifts the principal point for the crop.
[Publisher and CC BY 4.0 declaration](https://sites.google.com/view/wisdom-dataset/dataset_links) ·
[Original member and crop hashes](provenance.json).

Use `python examples/applications/wisdom_support_plane/build_example.py` from
the checkout to rebuild the portable assets and graphs.
