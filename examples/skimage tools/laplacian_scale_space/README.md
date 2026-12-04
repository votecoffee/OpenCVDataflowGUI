# Compare signed detail bands

Open [laplacian_scale_space.json](laplacian_scale_space.json) and run it.
The 129 × 97 synthetic panel builds four Laplacian detail bands with a
1.7× downscale. **View level 0 detail** shows the full-resolution response.
**View level 2 detail** shows the 45 × 35 band. Switch between them to see
how the thin strip, slot, and broad panel boundary respond at different scales.

The previews show zero as gray. **Measure signed level 2** reads the raw
floating samples and their negative minimum. The band also carries its
pixel-center transform back to the source grid.

The synthetic panel and project were created by OpenCVDataflowGUI
contributors under the [MIT license](../../../LICENSE).
