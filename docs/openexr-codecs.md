# OpenEXR and floating-point TIFF

**Load image**, **Save image**, **Encode image in memory**, and **Decode image
from memory** work with gray, RGB, and RGBA EXR rasters. Set **Pixel depth** to
**unchanged** when loading to receive float32 pixels, including from half-float
files. The encoder accepts finite float32 values, including negative values and
values above one. Float16 storage rounds to half precision and limits values to
±65504. ZIP is the default compression. The dropdown also offers NO, RLE, ZIPS,
PIZ, PXR24, B44, B44A, DWAA, and DWAB. PXR24, B44 variants, and DWA can change
sample values.

The app uses OpenCV's EXR codec when enabled. The standard OpenCV contrib wheel
used in this project reports `OpenEXR: NO`. Install the optional backend into
the application's Python environment from the repository checkout.

```powershell
python -m pip install ".[exr]"
```

The alternative backend uses the upstream OpenEXR Python library. It handles
single-part flat scanline files with full-resolution Y, RGB, or RGBA channels
stored as half or float samples. The decode path checks the header and bounds
the data window before loading the raster. Its input and output buffers are
limited to 128 MiB and the data window to 16,777,216 pixels. The raster is
returned in local data-window coordinates. Deep images, tiled files, arbitrary
channel sets, and OpenEXR attributes as graph metadata are outside this backend.
Memory-buffer ports hold the encoded bytes. The upstream Python API works with
files, so this backend uses a temporary file internally.

The [floating-point codec examples](<../examples/opencv tools/float_image_codecs/README.md>)
include a lossless EXR project with an exact sample check. Existing TIFF and
Radiance HDR examples run without the optional EXR dependency.

## Qualification

An isolated Windows x64 OpenCV 5.0.0 build linked to OpenEXR 3.5.5 passed 120
cross-reader round trips. The audit writes each layout, storage precision and
compression with both OpenCV and the standalone OpenEXR library. Both readers
returned identical float32 pixels, including for files encoded with lossy
compression. The five lossless modes also matched the source after its requested
storage conversion. The app test exercises its optional backend with the standard
contrib wheel, including file and buffer I/O, tickets, coordinate payloads and
invalid inputs. A separate 60-case fallback run verified three channel layouts,
both storage types and ten compression modes against direct OpenEXR output.

To reproduce the native audit, use a Python build of OpenCV 5.0.0 linked with
`WITH_OPENEXR=ON` and the OpenEXR Python package in the audit environment.
Use `--dll-dir` on Windows if the OpenEXR SDK libraries are in a separate
directory. Set `OPENCV_IO_ENABLE_OPENEXR=1` for this process if the OpenCV
build gates the compiled codec behind that flag.

```powershell
python scripts/audit_openexr_codecs.py --report NEW_REPORT.json
```

All four TIFF writing paths add an unassociated-alpha declaration when OpenCV
omits it on floating-point RGBA pages. The correction preserves the compressed
strips, sample precision, order, and all existing metadata. Independent
`tifffile` readback verifies both samples and the alpha declaration for single
images and mixed multipage output.

See the [OpenCV image codec API](https://docs.opencv.org/5.0/main_modules/imgcodecs.html)
and [OpenEXR Python API](https://openexr.com/en/latest/python.html).
