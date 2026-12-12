# Depth-assisted bin-pick sources

The color, axial depth, visible-instance map, and retained recipe come from
[the repository's WISDOM-Real frame 113 case](<../../Simple Plugins/bin_picking/wisdom_clutter/ATTRIBUTION.md>).
The Regents of the University of California, Berkeley publish WISDOM under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See
[WISDOM data and licensing](https://sites.google.com/view/wisdom-dataset/dataset_links)
and the paper by Michael Danielczuk, Matthew Matl, Saurabh Gupta, Andrew Li,
Andrew Lee, Jeffrey Mahler, and Ken Goldberg.
[ICRA 2019 paper](https://goldberg.berkeley.edu/pubs/depth-segmentation-icra-2019.pdf).

The snapshot PNG encodes axial depth in 0.05 mm increments and retains zero
for missing depth. `frame113_target8.png` extracts published visible instance
8 from the label image. This example adds the all-zero target control
`frame113_no_targets.png`. The color and depth are identical across the controls.

[Upstream file hashes, camera intrinsics, floor fit and pick bounds](<../../Simple Plugins/bin_picking/wisdom_clutter/evidence.json>).
The sealed `frame113.sbp` recipe is pinned to SHA-256
`b773af5df9ef6183f15e198221780776e3d438b3c249071a07af8fe06e5797d8`.
