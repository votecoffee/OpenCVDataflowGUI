# Compare majority vote and STAPLE on MRI

Open [mri_segmentation_consensus.json](mri_segmentation_consensus.json)
and run once in Debug or Balanced. The left filmstrip panel shows majority
vote. The right shows the STAPLE mask at a probability threshold of 0.95.
**STAPLE probability on the MRI seed slice** displays the continuous
probabilities. **Info** lists the model's fitted sensitivity and
specificity for each connected input.

The three votes come from a broad connected threshold, confidence
connected region growing, and a geodesic active contour. Each works from
the same MRI case and seed. The expert label feeds only the two scoring
blocks.

| Method | Foreground voxels | Shared with expert label 1 | Dice |
| --- | ---: | ---: | ---: |
| Majority vote | 2,014 | 682 | 0.409 |
| STAPLE, probability above 0.95 | 1,545 | 329 | 0.229 |

The estimates disagree at 469 voxels. In this replay STAPLE favors the
confidence-connected mask. The choice of input estimates matters
because they share the same image and seed and can make correlated
errors. Try adjusting the probability threshold and compare the
result, expert overlap and fitted input rates.
[Block settings](../../../docs/simpleitk.md#estimate-label-consensus-with-staple).

This project adapts the consensus workflow in
[SimpleITK Notebook 34, Segmentation Evaluation](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/c977d45817884c8f9371987d5e06a391c2443edb/Python/34_Segmentation_Evaluation.ipynb)
(Apache-2.0) using algorithmic estimates on Medical Segmentation Decathlon
Task04 Hippocampus case 001. The original MRI and expert labels are from
Vanderbilt University Medical Center and the MSD contributors (CC BY-SA
4.0). [Dataset attribution and exact source hashes](../assets/msd_hippocampus/README.md).
