# Inspect PCB component U2 relative to the board

Use the mounting-hole datum and the surrounding board geometry to register
each board. The registration recipe excludes the U2 inspection area. The
next block samples a crop in the board's coordinate system. Two instances
of SimplePatternMatch then answer separate questions. One looks for the U2
package and lead pattern throughout the crop. The other looks for the
same pattern in a four-pixel window around the nominal board-relative pose.

Open [project.json](project.json) and use **Run once** to step through the
frames. Select **Find U2 in the search window** or **Check U2 at nominal
placement** to see the accepted pose and green matched or red missing edges.
The pose translation in **matches** gives the measured datum in the aligned crop.
Compare it with the nominal `(71.5, 61.5)` pixel center.

![U2 result gallery with the board registration crop, matched and missing edges, nominal cross and detected pose ring for the four replay frames](result_views/u2-placement.png)

[Open the full U2 result gallery](result_views/u2-placement.png). The replay
uses the tool's edge overlay. A cyan cross marks nominal placement and a yellow
ring marks each accepted pose. The cyan box on the board gives the crop context.
[Rebuild the previews](../../dev/README.md#rebuild-the-pcb-and-steel-result-previews).

| Frame | Expected decision |
| --- | --- |
| VisA 0000, the teaching board | U2 present and on location |
| VisA 0621, a separate photograph | U2 present and on location |
| Digitally shifted U2 | U2 present, outside nominal placement |
| Digitally removed U2 | U2 pattern unavailable at either search window |

The separate photograph places the U2 datum about 0.6 px from nominal.
The shifted control measures an 18.0 px offset in the aligned crop.

This is an appearance and placement example. The four-pixel control is a
demonstration tolerance at the prepared image scale. It does not establish a
solder-joint or electrical inspection.

## Attribution

Two VisA PCB2 photographs by Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing
Zhang and Onkar Dabeer, ECCV 2022. The normal frames are the resized 702 × 535
JPEGs from the board-registration example. The two artificial controls modify
the teaching photograph digitally and rotate and translate the full image.
The displacement is 18 pixels in board coordinates. The project records source
image hashes in [sources.json](sources.json). The gallery combines the aligned
replay overlays with crop and pose markers.
[VisA data and CC BY 4.0 license](https://registry.opendata.aws/visa/)
