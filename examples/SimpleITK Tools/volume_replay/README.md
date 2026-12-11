# Replay paired MRI cases

Open [paired_mri_replay.json](paired_mri_replay.json) and choose **Run All**.
**Replay MRI and labels** reads the two rows in [cases.json](cases.json).
The case and reference preview blocks show label 2 on each MRI.
**Measure label 2 overlap** compares the expert annotations on the shared
physical grid. Double-click a filmstrip result to see the case on the left
and the reference on the right for that filename ticket. Inspect the
overlap block for the measurements or save a report.

| Filename ticket | Case label 2 voxels | Reference label 2 voxels | Dice |
| --- | ---: | ---: | ---: |
| `baseline_flair.nii.gz` | 6,120 | 6,120 | 1.000 |
| `followup_t1c.nii.gz` | 2,378 | 6,120 | 0.076 |

![Case overlays on the left and their reference overlays on the right, in manifest order](paired-mri-preview.png)

The first row uses the same baseline annotation for both MRI contrasts.
The second compares the follow-up annotation with the baseline annotation.
The Dice values describe those masks on the supplied crop.

```powershell
opencv-dataflow-api run "examples/SimpleITK Tools/volume_replay/paired_mri_replay.json" --all-images --summary --report paired-mri-report.json
```

The project reuses the public PROTEAS P40 MRI and expert-label crops by
Dimitra Flouri and contributors, under **CC BY 4.0**. The crop geometry,
archive members and SHA-256 hashes are recorded with the shared assets.
[Asset provenance](../proteas_benchmark/README.md#attribution-and-crop) ·
[Dataset release](https://doi.org/10.5281/zenodo.23171182) ·
[License](https://creativecommons.org/licenses/by/4.0/) ·
[Replay tool guide](../../../docs/simpleitk.md#replay-paired-medical-volumes).
