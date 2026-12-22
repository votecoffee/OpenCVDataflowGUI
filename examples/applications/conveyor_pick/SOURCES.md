# Conveyor example image source

The example uses the licensed T-LESS photographic crop and reference from
[Tray orientation](../tray_orientation/SOURCES.md). The original capture is
PrimeSense scene 000001, frame 000220, object 29, from *T-LESS: An RGB-D Dataset
for 6D Pose Estimation of Texture-less Objects* by Tomáš Hodaň, Pavel Haluza,
Štěpán Obdržálek, Jiří Matas, Manolis Lourakis, and Xenophon Zabulis (WACV 2017).
See the [T-LESS project](https://cmp.felk.cvut.cz/t-less/) and
[BOP dataset catalog](https://bop.felk.cvut.cz/datasets/).

The generator rescales and rotates the crop and places it over a drawn belt, with
independent positions, angles and a synthetic blue obstacle. The included
reference and all six replay images share the source's
[CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).

The footprint-occlusion controls retain the base `01_downstream.png`
positions and angles. A 14×12-pixel blue patch is added at image coordinate
(344, 288). The both-covered control adds the same patch at (119, 132).
The files retain the data's CC BY 4.0 license.

The ring observation controls keep the same photographed cutouts and belt.
Magenta rectangles encode known unobserved pixels for this replay. The base
image and generated edit coordinates are pinned in
[ring observation provenance](ring_observation_provenance.json).
Both derivatives retain CC BY 4.0.
