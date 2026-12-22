# GeoTIFF windows and export

Install the optional backend with `python -m pip install ".[rasterio]"`.
Use **Read GeoTIFF window (Rasterio)** (`input.geotiff`) to work on selected
bands of a local GeoTIFF and **Save GeoTIFF (Rasterio)** (`output.geotiff`)
to export the current affine grid. Find these tools under **Optional packages → Rasterio**.

## Read a window

Set **Bands** to one 1-based index for grayscale, three for RGB, or four for
RGBA. The order you enter is the channel order. Keep all selected bands at
the same supported depth (uint8, uint16, int16, float32, or float64).
**Window** is `[column, row, width, height]` in source pixels.
Four zeros read the full raster. Use a smaller window when a raster exceeds
the per-read limits of 16,384 pixels per axis, 8.4 million pixels, or
128 MiB of selected samples and validity data.

**Image** retains native sample values. **Band masks** contains binary
validity in the same channel order, and **Mask** selects pixels valid in every
selected band. **Info** lists source band depths and nodata, the window affine,
the CRS as WKT, and the installed Rasterio, GDAL, and PROJ versions.
The image payload carries the georeference independently of **Info**.
Declared band units travel with the raster and are preserved by export when
band count and numeric depth stay the same.

## Export a processed raster

Connect **Image** through processing that preserves the source grid or updates its
affine provenance, such as **Crop ROI** or **Resize**. Apply equivalent geometry
to any mask you wire to the writer. **Save GeoTIFF** derives the new corner-based
affine from the current pixel-center mapping and preserves the source CRS.
For reproducible output, select a new filename and choose compression and a
nodata policy. The writer verifies the affine, CRS, nodata, and any supplied
validity before publishing the complete file.

Wire **Band masks** to preserve individual band validity, or **Mask** to
intentionally apply one shared internal mask. A single GeoTIFF can encode
different effective masks by nodata or alpha. When the supplied masks require
another encoding, export fails with a validation message. If the source uses
an explicit validity mask, connect it through to the output to preserve pixels
whose validities differ from the nodata rule.

This workflow supports affine raster grids. Warp GCP/RPC sources to a regular
grid before reading, and keep perspective or nonlinear maps in their
appropriate reprojection workflow.
[Rasterio windows](https://rasterio.readthedocs.io/en/stable/topics/windowed-rw.html)
· [Rasterio mask semantics](https://rasterio.readthedocs.io/en/stable/topics/masks.html)

Run the [projected window example](<../examples/Optional packages/Rasterio/geotiff_window/README.md>)
to see a rotated grid survive a window read and a second crop.

## Align to a target grid

Use **Reproject GeoTIFF to grid (Rasterio)** (`cv.reproject_geotiff`) when
rasters have different horizontal CRSs, resolution, or alignment. Wire
**Image** and **Band masks** from the source GeoTIFF. A shared **Mask** also
works if all bands should use the same validity. The samples and validity
must come from the same pixel grid and ticket.

- **Manual** uses a CRS such as `EPSG:32610`, a size of `[width, height]`,
  and the corner-based affine `[a, b, c, d, e, f]`. For example, the top-left
  pixel's center is at `(0.5a + 0.5b + c, 0.5d + 0.5e + f)`.
- **Reference** copies the dimensions, CRS and full affine of the wired
  **Target** image. The target's samples are unused. Cropped reference
  images supply their current grid.
- Use **Nearest** or **Mode** for label values. For continuous rasters try
  **Bilinear** or **Cubic**, or **Average** when reducing the resolution.
  Invalid source cells are excluded by the resampler. The output uses the
  source numeric depth and fills invalid output samples with zero. Use the
  mask to distinguish those cells from valid measured zeros.

**Mask** contains pixels valid in every band. **Band masks** retain separate
validity. **Info** reports coverage, the output grid and the ticket verdict.
An empty overlap always fails. Set **Minimum valid fraction** to guard
against a partially covered target. The aligned raster remains available
for inspection on a coverage failure. This block transforms horizontal
coordinates. Raster elevations remain in their source vertical reference.

Use the alignment block's native **Image** and **Mask** for raster export.
A display-normalized branch is useful for filmstrip review. The [USGS
target-grid project](../examples/applications/raster_grid_reprojection/README.md)
includes a passing measured crop and a deliberately restricted source
window on the same target. [Rasterio reprojection](https://rasterio.readthedocs.io/en/stable/topics/reproject.html)
