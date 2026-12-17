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

[provenance.json](provenance.json) lists source and output hashes,
transforms and the exclusion rectangle. Rebuild from the already
distributed photos with the app's Python.

```powershell
python examples/applications/camera_health/build_example.py
```
