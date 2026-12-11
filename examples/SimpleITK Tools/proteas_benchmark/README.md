# Benchmark registration on PROTEAS MRI

Both projects run offline with the bundled crops. Run either in Balanced
or Debug, then double-click the filmstrip result to compare the shifted
and recovered label overlays at the same intensity window.
**Fit translation from intensities** reports the fitted physical offset
and per-level metrics.

| Project | Fixed and moving scans | Shift recovery error | Held-out label 2 Dice |
| --- | --- | ---: | ---: |
| [Multimodal](multimodal.json) | Baseline post-contrast T1 and baseline FLAIR | 1.255 mm | 0.302 → 0.704 |
| [Longitudinal](longitudinal.json) | Baseline and first follow-up post-contrast T1 | 0.741 mm | 0.491 → 0.916 |

Each graph adds a known **[4, −3, 2] mm** output-to-input translation
to the moving intensities and their reference labels. The expected
recovery offset is **[−4, 3, −2] mm**. Registration uses Mattes mutual
information on intensities alone. The recovered transform is applied
to the shifted label map with nearest-neighbor interpolation. Dice
compares label 2 (enhancing tumor) against the **unshifted segmentation
from the moving scan's own visit**. The projects check for at least
0.65 and 0.85 Dice, respectively. The error column is the Euclidean
distance between the fitted and expected offsets.

The publisher already placed these scans on a common BraTS grid. The
injected shift supplies a known test reference. In the longitudinal
project, **Compare original labels across visits** separately reports
overlap between the two original annotations (Dice 0.076 on this crop).
That number describes the difference between the two supplied masks.
It is independent of the shift-recovery score.

To reproduce the report from the repository root, run one of the
projects with the application CLI:

```powershell
opencv-dataflow-api run "examples/SimpleITK Tools/proteas_benchmark/multimodal.json" --profile debug --summary --report multimodal-report.json
```

## Filmstrip previews

Each strip shows shifted labels on the left and recovered labels on the
right. Amber marks the supplied enhancing-tumor label (label 2).

![Baseline T1 and FLAIR benchmark, shifted and recovered label overlays](multimodal-preview.png)

![Baseline and follow-up T1 benchmark, shifted and recovered label overlays](longitudinal-preview.png)

[Recorded physical offsets, Dice and preview checksums](benchmark-results.json).

## Attribution and crop

Dimitra Flouri, Christos-Panagiotis Papanikas, Georgios C. Manikis,
Eleftherios Ioannou, Georgia Karaoli, Elisavet Papageorgiou,
Anastasia Constantinidou, Loizos Siakallis, Marilena Theodorou and
Vasileios Vavourakis published the PROTEAS data. The five bundled crops
and their derived filmstrip previews are from case P40 under **CC BY 4.0**.
The previews show windowed slices of the moving MRI and its warped and
recovered reference mask.
[Versioned dataset](https://doi.org/10.5281/zenodo.23171182) ·
[Data descriptor](https://doi.org/10.1038/s41597-025-06131-0) ·
[License](https://creativecommons.org/licenses/by/4.0/).

Each source came from `P40.zip`. The crop starts at native voxel index
**[100, 98, 58]** in XYZ order and is **96 × 84 × 64** voxels. It keeps the
voxel samples, the 1 mm spacing and directions, and moves the physical
origin to **[100, −141, 58] mm**. Ancillary source header tags were
omitted. Integer label values were retained and stored as unsigned
8-bit samples. The crop shows one region rather than the entire study.

| Bundled file | Archive member | Source SHA-256 | Crop SHA-256 |
| --- | --- | --- | --- |
| `baseline_t1c.nii.gz` | `P40/BraTS/baseline/t1c.nii.gz` | `abd85a185cea974efd4a76476e1caf2d8322ae469bf262082ce6de39acd5b6b3` | `15c0628796c0958b0263469c2637c19d06668f783717e24467ebcd733de7b058` |
| `baseline_flair.nii.gz` | `P40/BraTS/baseline/fla.nii.gz` | `581e9ee0fcc5de7b021d7eaef475d8affe75872fd8ef82d68a5f5e1b804459cf` | `e95e5192ebd01f915efe4d56935f6a5b96ce562feb31ee52cca8de422b56f5b7` |
| `followup_t1c.nii.gz` | `P40/BraTS/fu1/t1c.nii.gz` | `0344b906055b7ff30cd6ecb4f93eaef38c4eca5d4d852180fb5e45c0cb254fd6` | `d568e5acf8ec3f1b73786e3e1743e21f5950bf5aec78c4746c2e6fef3a43a723` |
| `baseline_labels.nii.gz` | `P40/tumor_segmentation/P40_tumor_mask_baseline.nii.gz` | `c7ae3e9a56577de49c4f81223c4f1ea0732f3ba9c7e4fab8f5f19c63c623ed8f` | `73e1049a93ba5c90c9c1818ea7a6bd95f72516847b8cd95f8ca02625e06a6187` |
| `followup_labels.nii.gz` | `P40/tumor_segmentation/P40_tumor_mask_fu1.nii.gz` | `5f1843153b992e529b559ead7c0b6ea09cfd8a7673a1710ebb2f3ab503cac5aa` | `b89c48f7cffdc3d7909adb63f6dab791c03bbe6e7e221bd6a3002b647b27783d` |
