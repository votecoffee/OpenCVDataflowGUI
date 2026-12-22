# Photo sources and transformations

Photographs by **Amazon.com, Inc.** from ARMBench Sparrow Object Segmentation.
Chaitanya Mitash, Fan Wang, Shiyang Lu, Vikedo Terhuja, Tyler Garaas,
Felipe Polido and Manikantan Nambi, *ARMBench: An Object-centric Benchmark
Dataset for Robotic Manipulation*, ICRA 2023.
[Publisher and license](https://www.armbench.com/) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The four JPEGs are byte-identical copies of the prepared 612×512
[ARMBench tote images](<../../Simple Plugins/reference_inspect/armbench_tote/SOURCES.md>).
That source record identifies the pinned archive and the original 2448×2048
images and documents the area resize and JPEG encoding. The builder trains
on `LO95CK8OLH.jpg`. The other three photographs are separate exposures.

The Dataflow contributors applied the 0.90 gain, 5 px translation and
Gaussian blur to the independent empty-tote replay `EZ5895NGB8.jpg` to
produce controlled tests. The fixture regions and health expectations were
authored for this example. Published photography, edited controls and
normalized training history retain CC BY 4.0. Code is MIT.

The fiducial placement replay uses the same prepared photographs, teaching
capture and 5 px control. Both reference archives store the same normalized
training pixels and record the teaching JPEG's SHA-256. The only training
difference is which two rectangles are taught. The saved project pins both
archive hashes. Rebuild that comparison with
[build_fiducial_comparison.py](build_fiducial_comparison.py).

The focus-neighborhood replay packs BGR and a foreground mask into lossless
BGRA PNGs. It reuses the unedited empty tote and the same Gaussian blur as
the primary project. Two blur controls add white strips between rows 2 and
493. The first uses 4 pixels of width every 96 pixels, and the second uses
20 every 48 pixels. Both start at column 100 and use columns below 500 as
strip origins. The alpha channel marks exactly the edited pixels. The
[case report](focus_neighborhood_evaluation.json) records the prepared hashes
and pins the original reference archive. Derivatives retain CC BY 4.0.

[provenance.json](provenance.json) lists source and output hashes,
transforms and the exclusion rectangle. Rebuild from the already
distributed photos with the app's Python.

```powershell
python examples/applications/camera_health/build_example.py
```

The lighting-clipping controls use the original `EZ5895NGB8.jpg` photograph
and alter only the blue channel in the left fixture lighting region. Each
control paints a near-white or near-black patch, then compensates the
remaining blue samples toward black or white to keep the mean approximately
fixed. [Clipping provenance](lighting_clipping_provenance.json) records the
pinned source and edited rectangles. The derivatives retain CC BY 4.0.

The [lighting uniformity controls](lighting_uniformity_provenance.json)
adjust the blue channel by equal and opposite offsets in two equal halves
of the left fixture region on `EZ5895NGB8.jpg`. The other pixels are
unchanged. The derivatives retain CC BY 4.0.
