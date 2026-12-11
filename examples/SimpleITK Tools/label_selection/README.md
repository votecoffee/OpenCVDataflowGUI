# Select expert MRI labels

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. Both selections start from the same expert annotation.

The filmstrip shows anterior label and posterior mask from left to right.

![Comparison of the two MRI results](comparison.png)

| Selection | Retained voxels | Wire used in the preview |
| --- | ---: | --- |
| Include label 1, anterior hippocampus | 1,324 | Label image, retaining ID 1 |
| Exclude label 1, leaving label 2 for the posterior hippocampus | 1,624 | Binary mask, with retained voxels set to one |

The previews share native slice Z = 14 and highlight only the selected
region. Compare **Count** for the whole-volume total and **Info** for the
requested-ID counts. To see how the block reports a missing ID, enter 99 in
the first selection and run with **Require all labels** enabled.
[Label selection settings](../../../docs/simpleitk.md#select-labels-and-create-a-mask).

The original MRI and expert labels come from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the MSD
contributors, under CC BY-SA 4.0. The comparison image follows the same license.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
