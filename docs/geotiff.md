# GeoTIFF windows and export

Install the optional backend with `python -m pip install ".[rasterio]"`.
Use **Read GeoTIFF window (Rasterio)** (`input.geotiff`) to work on selected
bands of a local GeoTIFF and **Save GeoTIFF (Rasterio)** (`output.geotiff`)
to export the current affine grid. Find both tools under **Custom** in the
**Input** and **Output** geospatial groups.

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

Run the [projected window example](<../examples/custom tools/geotiff_window/README.md>)
to see a rotated grid survive a window read and a second crop.
