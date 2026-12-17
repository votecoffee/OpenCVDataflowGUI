# WLI-Set sources

**zeng song**, *WLI-Set: A Comprehensive Laser Image Dataset for Real-Time
Measurement of Wheelset Geometric Parameters*, version 3, Figshare.
[Dataset and license](https://doi.org/10.6084/m9.figshare.25040747.v3) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The four JPEGs and matching PNG masks are copied byte for byte from the
already bundled WLI-Set subset. The
[dataset credits](../dev/DATASET_CREDITS.md#wli-set-version-3) and
[upstream member record](../dev/studies/wli/provenance.json) identify the
original archive members, file IDs, CRCs and hashes.

The project graphs retain the supplied per-image guides and fitting
parameters from the existing [WLI-Set inspection gallery](../inspection/README.md).
They read the centerline masks in a separate scoring branch. The
comparison uses rasterized fitted fragments and the publisher's
industrial-software centerline references. No image or centerline pixel
was edited. Selected supplied-guide replays qualify this review workflow.
These files provide pixel references and no camera/laser calibration.

[provenance.json](provenance.json) maps each runnable project to its source
graph, original photo, reference mask and SHA-256 hashes. Run the builder
from the repository root in the application's Python environment.

```powershell
python "examples/Simple Plugins/laser_profile/wheelset_centerlines/build_example.py"
```
