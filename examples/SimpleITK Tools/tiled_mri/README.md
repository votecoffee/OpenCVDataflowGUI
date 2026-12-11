# Replay overlapping MRI tiles

Open [tiled_mri_replay.json](tiled_mri_replay.json) and choose **Run All**.
**Read overlapping MRI tiles** streams the crop in eight tiles. Open
**Review physical plane through tile** for a center slice of each result.
Compare the core and read bounds in **Info**. The core size is
24 × 18 × 6 with a halo of 2 × 2 × 1 voxels on each side, clipped to
the volume. The eight cores cover the full crop once. Including overlap,
the replay decodes 51,714 sample bytes in total.

```powershell
opencv-dataflow-api run "examples/SimpleITK Tools/tiled_mri/tiled_mri_replay.json" --all-images --summary --report tiled-mri-report.json
```

## Assemble a threshold volume

Open [tiled_mri_assembly.json](tiled_mri_assembly.json) and choose **Run All**.
The graph thresholds each expanded tile, discards its halo, and puts the
core on the original volume grid. The assembler reports progress through
the first seven tiles. The final tile completes the volume and updates
the review block. The result contains **16,808 foreground voxels** out of
18,095, matching an independent threshold on the full crop.

Double-click the filmstrip entry ending in `#volume` to review the completed volume.

![Center plane of the assembled result](assembled-mri-mask.png)

```powershell
opencv-dataflow-api run "examples/SimpleITK Tools/tiled_mri/tiled_mri_assembly.json" --all-images --summary --report tiled-assembly-report.json
```

## Attribution

The included `proteas_baseline_tile_crop.mha` contains the
**47 × 35 × 11** region starting at XYZ index **[24, 16, 24]** in the
bundled PROTEAS P40 baseline post-contrast T1 crop. It keeps the native
signed 16-bit samples, 1 mm spacing and direction. Its origin is
**[124, −125, 82] mm**. The pixel data are stored uncompressed.
The SHA-256 is
`7829ef7e7b861139a0cb002556a45c22c8f1e3c8c128d53088884eafbb0c975b`.
The data are by Dimitra Flouri and contributors under **CC BY 4.0**.
[Original crop provenance](../proteas_benchmark/README.md#attribution-and-crop) ·
[Dataset release](https://doi.org/10.5281/zenodo.23171182) ·
[License](https://creativecommons.org/licenses/by/4.0/) ·
[Tile reader guide](../../../docs/simpleitk.md#replay-medical-volume-tiles).
