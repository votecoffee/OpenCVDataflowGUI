# Split MRI intensities into classes

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. The two Multi-Otsu blocks fit two thresholds to separate the
MRI into three intensity classes. The masked branch includes the intensity
band 30–1000 in its histogram.

The filmstrip shows whole MRI fit and masked fit from left to right.

![Comparison of the two MRI results](comparison.png)

| Fit | Histogram voxels | Thresholds | Class 1 / 2 / 3 voxels |
| --- | ---: | --- | --- |
| Whole volume | 62,475 | 43.745, 72.646 | 14,931 / 22,362 / 25,182 |
| Inside mask | 57,209 | 57.252, 81.098 | 22,275 / 16,167 / 18,767 |

Open **Color the three labels and background** to inspect the masked
labels on slice Z = 11. Label zero marks voxels excluded by the mask.
Turn **Mask output** off to apply the same fitted thresholds across the
whole volume. These labels group voxels by intensity.
[Block settings](../../../docs/simpleitk.md#split-a-medical-image-into-intensity-classes).

The MRI is from Medical Segmentation Decathlon Task04 Hippocampus,
Vanderbilt University Medical Center and the MSD contributors, under
CC BY-SA 4.0. The comparison image follows the same license.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
