# Select texture by grain direction

Open [directional_texture.json](directional_texture.json) and click **Run**.
The comparison shows the original image on the left and the pixels selected
by the direction mask on the right. The **Filmstrip** also shows this
comparison.

| Fixture quadrant | Texture | Selected at 123–145° |
| --- | --- | --- |
| Top left | 134° grain | Yes |
| Top right | 44° grain | No |
| Bottom left | Two perpendicular grains with equal contrast | No |
| Bottom right | Flat gray | No |

**Find coherent grain direction** uses a 52 × 52 structure-tensor window
and a minimum coherence of 0.43. Open **Orientation preview** to see the
local direction field or **Coherence** to inspect how consistently the
texture runs in one direction. **Keep tangent angles 123–145°** tests
clockwise angles on the image grid. The next block intersects this band
with the tensor's validity mask so weak or ambiguous pixels stay out.

Set the angle band's lower and upper values to `[35]` and `[57]` to select
the opposite grain. Use `[0]` and `[180]` to select both grain directions
and see why the validity mask still excludes the crosshatched and flat
probe centers. The direction is an axis, so angles 180° apart are equivalent.

The [synthetic image](assets/four_textures.png) and its
[probe coordinates](assets/probe_truth.json) are covered by the repository's
MIT license. The saved graph's mask matched the tutorial calculation on
every pixel of this fixture with the default band. The tutorial measures the
corresponding 35–57° band in the opposite angle convention.

Adapted from [OpenCV's Anisotropic Image Segmentation tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/imgProc/anisotropic_image_segmentation/anisotropic_image_segmentation.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
