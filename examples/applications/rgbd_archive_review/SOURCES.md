# RGB-D archive review sources

The input photo, measured depth, camera intrinsics and object mask come from
*T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less Objects* by
Tomáš Hodaň, Pavel Haluza, Štěpán Obdržálek, Jiří Matas, Manolis Lourakis and
Xenophon Zabulis, WACV 2017. The data and numerical derivatives are
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Application code is MIT.
[Dataset and paper](https://cmp.felk.cvut.cz/t-less/).

This example uses PrimeSense BOP19 scene 1, frame 220, object 29, visible-instance
index 2. See the [pinned BOP mirror and archive records](<../../Simple Plugins/3d_locate/dev/real_tless/source/ATTRIBUTION.md>).
The builder crops the original RGB, depth and mask together with no resampling.
It shifts the camera principal point by the crop offset, intersects the known
visible-instance mask with positive measured depth, and backprojects the
retained samples using the corresponding camera intrinsics. The second PCD
omits a declared set of columns as a controlled data-loss case.

[Provenance](provenance.json) records the original and derived SHA-256 hashes,
crop, camera matrix, sample scale, and expected counts. Rebuild from the bundled
T-LESS source bytes using the application Python.

```powershell
python examples/applications/rgbd_archive_review/build_example.py
```

The [pixel-center control](pixel_center_provenance.json) changes camera X in
the original organized archive by `0.25 × Z / fx` for points in a defined
20 × 20 pixel patch. This moves the projection a quarter pixel horizontally
while preserving Z, the recorded pixel indices and RGB. The modified archive
retains CC BY 4.0.
