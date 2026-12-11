# Simple Plugins development material

Shared result-view builders and the historical real-data review gallery live here.
Each tool also has a `dev` folder for its own tests, builders, pinned old versions,
source notes and qualification evidence. These are excluded from normal example search.

The [folder layout map](layout.json) records runnable folders and old-to-new directory moves.
Return to the [runnable tool catalog](../README.md).

## Rebuild the PCB and steel result previews

Use the app's Python environment with Pillow and Matplotlib. Run this command
from the checkout root and choose a new output folder.

```powershell
python "examples/Simple Plugins/dev/render_practical_results.py" ".local/practical-previews"
```

The renderer replays the saved projects and checks the expected PCB decisions
and published steel test predictions. It writes three guide illustrations and
an execution receipt to the output folder.

## Rebuild the spatial result previews

Use the app's Python environment to replay the ARMBench tote segmentation and
VisA PCB reference inspection projects and regenerate the guide figures.

```powershell
python "examples/Simple Plugins/dev/render_spatial_results.py" ".local/spatial-previews"
```

The renderer checks observed and unavailable tote pixels and reproduces the
saved VisA overlap counts before writing two figures and an execution receipt
to the new folder.
