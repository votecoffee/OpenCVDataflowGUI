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


## Check each floor witness separately

Open [floor_witnesses.json](floor_witnesses.json) and choose **Run All**.
Both checks use the same support plane. **Check both witnesses pooled**
treats two floor patches as one. **Check each floor witness** measures
the 15,600-pixel and 480-pixel patches separately and supplies the final
ticket verdict. The fitting patch stays unchanged throughout.

| Replay | Pooled result | Independent result |
| --- | --- | --- |
| Original measured depth | Pass. Absolute P95 is 3.16 mm. | Pass. The small witness measures 1.62 mm absolute P95. |
| Small patch moved 12 mm away from the camera along camera Z | Pass. Absolute P95 is 3.27 mm. | Fail. Witness 2 has a −13.22 mm signed median and 13.74 mm absolute P95. |
| Small patch with missing depth | Pass. Coverage is 97.0%. | Fail. Witness 2 has zero usable samples. Its median and P95 are unavailable. |

The recipe requires 95% coverage and 30 usable samples in each witness.
It also limits the absolute signed median to 3 mm and the 95th percentile
of the absolute residuals to 4 mm. Open the filmstrip depth view to locate
each witness. On **Check each floor witness**, inspect the **Report** and
**Unobserved mask** to distinguish disagreement from missing evidence.

Use **Results → Validation image sets → Independent floor witness controls**
for the three ticket checks. The second and third cases are controlled
edits of the measured depth within witness 2. The original inlier fraction
stays at 97.68% in all three. The signed residual is orthogonal to the plane,
so it can differ from the injected camera-Z displacement.

[Depth edits and asset hashes](floor_witness_provenance.json). Rebuild
the companion graph and assets with
`python examples/applications/wisdom_support_plane/build_floor_witnesses.py`.

## Find a connected gap in the metric floor grid

Open [datum_coverage.json](datum_coverage.json) and choose **Run All**. The
graph fits the same plane from the original fitting patch. It projects a
separate measured floor patch onto a 20 × 8 grid of 5 mm cells in that plane.
The recipe requires at least 94% total coverage and allows at most two
connected unobserved cells.

| Input | Observed cells | Largest unobserved patch | Verdict |
| --- | ---: | ---: | --- |
| Original measured depth | 160/160 | 0 | Pass |
| Scattered loss | 151/160 | 1 cell (25 mm²) | Pass |
| Clustered loss | 151/160 | 9 cells (225 mm²) | Fail for the connected gap |

The edits remove depth returns from nine specified grid cells. Both
controls have 94.375% overall coverage. All surviving height measurements
still pass. The filmstrip shows the metric coverage grid with a box around
the rejected patch. Inspect **Check total coverage and the largest gap →
Report** for the patch area and bounds in grid coordinates.

Set **Maximum unobserved patch cells** to an inclusive limit or `-1` to
disable it. **Unobserved connectivity** controls whether diagonal neighbors
join the same gap. An unobserved cell has fewer than the required number of
points. Choose **WISDOM datum gap controls** in **Results → Validation image
sets** to verify the three verdicts.

Run `build_datum_coverage.py` to regenerate the project and both
depth derivatives. [Source hashes and edited cells](datum_coverage_provenance.json).
