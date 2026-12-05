# GeoTIFF window and crop export

Install the optional backend with `python -m pip install ".[rasterio]"`.
Open [geotiff_window.json](geotiff_window.json) and run once. The graph reads
a 44 × 32 window from an original synthetic 16-bit raster, crops the pixel
and validity grids to 30 × 24, and writes `geotiff-window-output.tif` beside
the project. Choose a new output path before running again.

The writer's **Info** output should show a 30 × 24 raster with EPSG:32617 and
the affine `[2.0, 0.35, 500025.85, 0.45, -3.0, 4199971.95]`.
Zero-valued sample patches occur in different bands. **Band masks** preserves
those separate validities, and **Mask** shows the common valid area.

The original raster is MIT-licensed. [build_example.py](build_example.py)
regenerates the source raster and project in a fresh destination.
[GeoTIFF tool guide](../../../docs/geotiff.md)
