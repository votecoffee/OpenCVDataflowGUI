# T-LESS RGB-D source and license

Tomáš Hodaň, Pavel Haluza, Štěpán Obdržálek, Jiří Matas, Manolis Lourakis and
Xenophon Zabulis. *T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-less
Objects*, WACV 2017.
[Dataset and license](https://cmp.felk.cvut.cz/t-less/) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The assets are byte-identical copies of the already bundled
[T-LESS PrimeSense BOP19 subset](<../../Simple Plugins/3d_locate/dev/real_tless/source/ATTRIBUTION.md>).
It identifies the original archives and pinned mirror revision. This
application uses scene 1, frames 220 and 230, visible instance index 2
(object 29), the matching CAD mesh, and the two publisher camera models
and pose annotations.

The builder expresses the published rotation matrix as a Rodrigues vector
and transfers the metric translation into the pose block. The controls add
+12 or +30 mm along camera Z before the graph inverts the pose. The scan
uses measured positive depth on a four-pixel grid inside the supplied mask.
The source files and numerical derivatives retain CC BY 4.0. Code is MIT.

[provenance.json](provenance.json) lists source file hashes, camera matrices,
poses and each saved offset. Rebuild from the bundled subset with the app's
Python.

```powershell
python examples/applications/tless_cad_surface/build_example.py
```

The depth-return controls are modified frame 220 rasters with rectangles
set to zero to simulate missing sensor returns. The original mask, color,
camera and pose are unchanged. The two derived PNGs retain CC BY 4.0.
[Depth control provenance](depth_coverage_provenance.json) records the
source and derivative hashes and edited rectangle bounds.

```powershell
python examples/applications/tless_cad_surface/build_depth_coverage.py
```

The working-distance control retains all positive returns while changing
600 of their values on frame 220. Two adjacent 15 × 20 patches use raw codes
6800 and 10500. The source RGB, mask, camera and pose are unchanged.
[Working-distance provenance](depth_work_range_provenance.json) pins the
source and derivative and records both edits.
