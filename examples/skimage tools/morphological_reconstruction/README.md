# Opening and closing by reconstruction

Install `.[skimage]`, open
[morphological_reconstruction.json](morphological_reconstruction.json), and
run the project. The original 16-bit plate supplies the intensity constraints
to both reconstruction blocks.

| Branch | Seed | Result |
| --- | --- | --- |
| Reconstruction by dilation | Eroded plate | The isolated 3×3 bright speck is removed. The rest of the plate matches the input. |
| Reconstruction by erosion | Dilated plate | The isolated 3×3 dark pinhole is filled. The rest of the plate matches the input. |

Open **changed** to see which seed pixels move during reconstruction. Edit
either footprint with the shared kernel editor to try a different
neighborhood. The plate is an original fixture under the repository's
[MIT license](../../../LICENSE).

[Fixture generator](build_example.py) · [Block documentation](../../../docs/scikit-image.md#morphological-reconstruction)
