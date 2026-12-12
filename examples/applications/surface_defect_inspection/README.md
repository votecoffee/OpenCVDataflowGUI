# Dark surface defect inspection

Open [surface_defect_inspection.json](surface_defect_inspection.json) and choose
**Run All**. Eight real VisA photographs show four bright wax surfaces per
image. The project isolates their interiors, measures local dark contrast,
and groups connected marks. It also checks that all four surfaces are visible.
Open the annotated filmstrip images to review flagged patches.

| Publisher test cases | Inspection result |
| --- | --- |
| Four normal images | All passed with zero flagged components. |
| Anomaly 000 | Missed. All 353 labeled pixels were inside the inspected area. |
| Anomaly 001 | Failed. The detected mask overlaps 74% of the label. |
| Anomaly 002 | Failed. The detected mask overlaps 53% of the label. |
| Anomaly 003 | Failed. The detected mask overlaps 60% of the label and includes a second region. |

The **VisA surface holdout** validation set keeps the publisher's verdicts,
so running it reports **7 of 8** and the known miss. Mask overlap is evaluated
separately. The graph reads only the photographs. Six normal images from
the publisher's training split give a minimum clear contrast threshold of 14.
The recipe adds a two-level margin and uses 16. The eight test photographs
stay outside that threshold calculation. Full precision, recall, and
intersection-over-union are in [evaluation.json](evaluation.json).

![VisA wax surfaces with a real dark surface mark](assets/test-anomaly-001.png)

## Use the ToolBlock

1. Import [surface_defect_inspection.toolblock.json](toolblocks/surface_defect_inspection.toolblock.json)
   and connect an 8-bit ticketed image. Configure the surface brightness
   threshold, minimum surface area, expected surface count, and rim exclusion
   for your fixture.
2. Set the black-hat neighborhood size for the scale of the dark marks and the
   grayscale contrast threshold for the current part and lighting. The
   minimum defect area is measured in input pixels. The saved example inspects
   broad dark marks on bright surfaces.
3. Use `defect_mask`, `report`, and `overlay` for pixel masks, region counts and
   bounds, and camera-space review. Wire `report` to **Final ticket judgment**
   to retain the outcome when a defect is flagged or a surface is missing.

This small replay shows a practical inspect-and-review workflow. Low-contrast
defects, small marks, and excluded rims need dedicated acceptance tests for a
production station. See [the data sources](SOURCES.md) for the original member
hashes, license, and transformations.

With the application environment active, run `build_example.py` to regenerate
the saved graphs from the included assets. Run `evaluate_example.py` to
reproduce the setup threshold audit and holdout metrics. Pass `--source` to the
builder with a directory containing the original members from
[source_manifest.json](source_manifest.json) to rebuild the resized inputs.
