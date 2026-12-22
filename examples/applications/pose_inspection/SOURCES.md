# Source and fixture provenance

The two VisA PCB2 photographs were published by Yang Zou, Jongheon Jeong,
Latha Pemula, Dongqing Zhang and Onkar Dabeer at ECCV 2022.
[Dataset and CC BY 4.0 license](https://registry.opendata.aws/visa/).
This example uses the exact 702 × 535 derivatives already prepared for
[real PCB localization](<../../Simple Plugins/pattern_matching/visa_pcb2/SOURCES.md>).
[sources.json](sources.json) pins the two derivative files and the recipe.
The original images and resizing/encoding details are documented in the
shared source record.

The matcher trains on the grayscale teaching photograph. The training
rectangle is `[85,161,479,209]` and the datum is `[99,172]`. Supply a full-size
white training mask with a 24 px black circle centered on that datum, then
use an angle search of −5° to +5° in steps of 2.5°, scale .96 to 1.04 in steps
of .04, acceptance .55 and coarse acceptance .27. Limit the results to one
board pose. The test landmarks follow the [prepared annotations](<../../Simple Plugins/pattern_matching/visa_pcb2/landmarks.json>).

The digitally covered control uses the second photograph with a 10 px circle
filled at `[89,172]` using BGR `[185,186,184]`. It keeps the same raster and is
stored losslessly. It shows an intentional appearance change inside the ROI.

The radial continuity control paints a dark, 15 px-radius sector from
−20° to +20° around the positive image X axis on the held-out photograph.
The [edit record](radial_continuity_provenance.json) pins the photo and
control hashes. Recreate it with `build_radial_continuity.py` in the
app's Python environment.

The [rim center controls](rim_center_provenance.json) fill the original
opening on the second photo using the covered-hole edit above, then draw a 9 px
dark circle centered at either `[89,172]` or `[92,172]`. The two derivatives
retain CC BY 4.0. The photo hashes and generated positions are in the edit record.
