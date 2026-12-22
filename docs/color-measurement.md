# Lab color measurement

**Measure Lab color** measures the selected image area. Connect a mask or
region, or leave both disconnected to measure the whole image. The block
outputs mean CIELAB coordinates, per-channel standard deviations, the
number of measured pixels and a preview swatch. It uses OpenCV's color
conversion for normalized color channels and converts OpenCV's uint8
Lab encoding to conventional L*, a*, b* values.
See the [OpenCV color conversions reference](https://docs.opencv.org/5.0/main_modules/imgproc_color_conversions.html).

**Compare Lab colors** accepts a measured sample and a second measured
reference or a configured reference value. Choose CIE76 or CIEDE2000 and
set the maximum difference that passes. The block reports ΔE and signed
sample-minus-reference channel differences. CIEDE2000 uses configurable
lightness, chroma and hue divisors.
See the [CIEDE2000 reference data and implementation notes](https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/).

Open the [Lab color match example](../examples/applications/lab_color_match/project.json), or run:

```powershell
opencv-dataflow-run examples/applications/lab_color_match/project.json
```

Both sample regions in the example measure the same synthetic patch and
produce ΔE = 0. The graph compares mean colors. Use the per-channel
standard deviations when judging how uniform each selected area is.
Sample and reference Lab values should use consistent illumination,
camera settings and reference-white assumptions.


## Classify against a palette

**Classify Lab color** ranks named references by CIE76 or CIEDE2000.
Set a maximum distance and, when multiple references exist, a minimum gap
to the second-closest reference. Rejected samples retain their ranking
and swatches for review. [Classification example](../examples/applications/lab_color_classification/README.md)

## Verify several zones in one ticket

**Verify Lab color zones** compares up to 32 named pixel rectangles with
their individual Lab references and inclusive ΔE tolerances. Each rectangle
must fit the registered capture. An optional mask and region restrict sampling.
The L* gate and minimum pixel count and fraction protect against inadequate
coverage. The fraction uses the entire taught rectangle as its denominator.
The report keeps each zone's sample count, mean, standard deviation and
ΔE when measurable. Failed coverage and out-of-image zones have no ΔE.
The original image and drawable zone outlines remain available for review.
[PCB material color example](../examples/applications/pcb_color_inspection/README.md)

Add a `tiles` object to an individual zone to check small color patches.
Set its `grid` to `[columns, rows]` and its `maximum_delta_e` to the
allowed local difference. The grid divides the taught rectangle into
non-overlapping tiles, with up to eight per axis. Each tile uses the
zone's taught Lab reference, metric, mask and L* range. The tile must
meet the minimum usable fraction and contain at least one usable pixel.
The whole zone still uses its configured minimum pixel count and ΔE limit.
Tiles are evaluated once the whole zone has enough usable pixels.

The `local` report contains tile coordinates, coverage and ΔE. A tile
without enough usable evidence has no ΔE. A value exactly at either
limit passes. The overlay marks color failures in red and insufficient
tile coverage in amber. Omit `tiles` to keep a whole-zone check.
[Photographed PCB local color replay](../examples/applications/pcb_color_inspection/README.md#check-small-color-patches)

### Limit variation within a zone

Set `maximum_lab_stddev` on a zone to an array of inclusive standard
deviation limits in `[L*, a*, b*]` order. For example, `[12, null, null]`
checks only L*. The block uses the same usable pixels for standard deviation
and the zone mean. The `stddev_exceeded_channels` report identifies failures.
When coverage is insufficient, the variation judgment is unavailable.
The mean and tile checks retain their existing limits.
[VisA PCB uniformity replay](../examples/applications/pcb_color_inspection/README.md#check-color-uniformity-within-a-zone).

## Fit and apply a color-chart correction

Open the [color-chart calibration example](<../examples/opencv tools/color_chart_calibration/color_chart_calibration.json>)
or run `opencv-dataflow-run "examples/opencv tools/color_chart_calibration/color_chart_calibration.json"`.

1. **Detect color chart** finds a Macbeth, Digital SG or Vinyl chart and
   emits ordered RGB patches, chart geometry and detection cost. The
   optional region limits the search area and selects charts by patch
   centers. Keep the full chart inside the selected area.
2. **Fit color correction model** accepts the detected chart or ordered
   RGB patch triplets in [0, 1]. Use the corresponding built-in reference
   or supply custom sRGB or linear-sRGB values in the same patch order.
   It reports the 3×3 or 4×3 matrix, native fit loss and retained patch
   count. Select identity, gamma or per-channel polynomial linearization.
   Weighted fitting is available for 3×3 models in this build.
3. **Apply color correction model** accepts the fitted model over a wire
   or as JSON in the block configuration. The JSON can also be stored in
   a recipe field bound to the block's model parameter. Apply it to images
   from the same camera setup and lighting. The block keeps the image
   layout, depth and alpha, and can restrict correction to a mask or region.

The model outputs sRGB and retains the fitted matrix and linearization.
Automated checks use a synthetic Macbeth chart and held-out RGB samples.
Digital SG and Vinyl are selectable. Those chart types and physical-camera
calibration still need acceptance with representative images.
See the [OpenCV chart detector](https://docs.opencv.org/5.0/tutorials/objdetect/macbeth_chart_detection/macbeth_chart_detection.html)
and [color correction model](https://docs.opencv.org/5.0/tutorials/photo/ccm/color_correction_model.html).
