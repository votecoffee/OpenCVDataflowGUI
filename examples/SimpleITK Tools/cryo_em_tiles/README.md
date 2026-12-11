# Replay cryo-EM tiles from MRC and VTK

Open [the MRC project](cryo_em_mrc_tiles.json) or
[the binary VTK project](cryo_em_vtk_tiles.json) and choose **Run All**.
Both graphs read the same density crop as eight overlapping tiles, trim
the halos and assemble the core voxels on the original grid. After the
last tile, **Review reconstructed density** shows the center plane.
MRC records coordinates in ångströms. The VTK file keeps the same numeric
origin and spacing and carries no unit label.

Double-click the filmstrip entry ending in `#volume` to review the completed volume.

![Center plane of the assembled result](assembled-cryo-em.png)

```powershell
opencv-dataflow-api run "examples/SimpleITK Tools/cryo_em_tiles/cryo_em_mrc_tiles.json" --all-images --summary --report cryo-em-report.json
```

## Attribution and crop

The volumes are crops of the alphaB-crystallin 24-mer density map,
**EMD-1894**, deposited by Braun and collaborators. EMBL-EBI
distributes EMDB data under CC0. The crop begins at XYZ index
**[47, 49, 58]** and is **35 × 29 × 11** with approximately 1.8 Å
spacing and origin **[84.6, 88.2, 104.4] Å**. Both bundled volumes
preserve the original 32-bit floating-point density samples.
[EMDB entry](https://www.ebi.ac.uk/emdb/EMD-1894) ·
[Archive data policy](https://www.ebi.ac.uk/pdbe/about/public-data-access-statement) ·
[Original map](https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-1894/map/emd_1894.map.gz) ·
[Study](https://doi.org/10.1073/pnas.1111014108).

| File | SHA-256 |
| --- | --- |
| Source map gzip | `c7598c7a809b4ceb63058b2e865c6c3c5334ce6858c7060ba612885e1533ae` |
| MRC crop | `66ef61be37bbf6d857168c3b884f9907cf772fdaa5ab782ec43462195e36c755` |
| VTK crop | `44d380818b37ed829b69d20edea27c7ec9b419f7fd707e6a2b417bd6005fc84e` |
