# Align elevation to a fixed map grid

Open [project.json](project.json) and run once. The project takes a real USGS
3DEP raster in geographic coordinates near Mount Tamalpais, California, and
aligns it to a **192 × 192 UTM Zone 10N grid with 10 m pixels**. Use this pattern
to bring raster measurements onto the same grid before comparison.

Install the optional backend with `python -m pip install -e ".[rasterio]"`.

| Project | Source window | Aligned result |
| --- | --- | --- |
| [project.json](project.json) | Full 280 × 280 elevation crop | 100% valid. Passes the 90% requirement. |
| [partial_coverage.json](partial_coverage.json) | Rightmost 180 columns of the same crop | About 67.2% valid. Fails with `raster_coverage`. |

Inspect **Align to the 10 m UTM grid → Info** to see the destination CRS,
corner-based affine, and valid fraction. The filmstrip shows the aligned
grayscale relief with uncovered cells black. The **Image** output on the
alignment block retains float32 elevations. **Stretch valid pixels for
review** makes a separate display image.

Both projects use the same grid and bilinear resampling. To match an existing
map's grid, switch **Grid mode** to **Reference** and wire another
georeferenced image to **Target**. To export a GeoTIFF, connect the alignment
block's **Image** and **Mask** to **Save GeoTIFF** and choose a new local file.
[GeoTIFF tool guide](../../../docs/geotiff.md#align-to-a-target-grid)

## Data credit

U.S. Geological Survey, The National Map, 3D Elevation Program (3DEP).
The bundled file is a 280 × 280 window from the public-domain 1/3 arc-second
DEM. It preserves the original sample values and mask. The narrower control
uses a source-window setting with the same bundled file. [USGS collection](https://data.usgs.gov/datacatalog/data/USGS%3A3a81321b-c153-416f-98b7-cc8e5f0e17c3) ·
[Source tile, crop bounds and hashes](provenance.json).

The saved projects run offline. Run `build_example.py` in the app environment
to regenerate the projects. Provide the pinned original tile with
`--source-tile` to regenerate the crop.
