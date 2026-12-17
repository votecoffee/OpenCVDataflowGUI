# Check laser centerlines on wheelset photographs

Open [project.json](project.json) and click **Run once**. The app loads
the bundled SimpleLaserProfile and fits the supplied stripe guides on a
real WLI-Set photograph. The graph compares the resulting open polylines
with the corresponding publisher mask. No camera or model download is
needed.

| WLI-Set capture | Fitted pixels near the reference | Reference pixels near the fit | Verdict |
| --- | ---: | ---: | --- |
| [1789](project.json) | 99.1% | 81.1% | Pass |
| [1000](wli_1000.json) | 97.9% | 76.9% | Fail, coverage |
| [2212](wli_2212.json) | 97.8% | 73.8% | Fail, coverage |
| [3211](wli_3211.json) | 98.7% | 79.0% | Pass |

These figures use a **2 px** nearest-pixel tolerance in both directions.
The example requires at least **95% precision** and **78% recall**. This is
a pixel agreement check. The limits illustrate the difference between a
fit that stays close to the reference and one that covers enough of it.

1. Select **Fit the supplied stripe guides** and open `overlay` to see fitted
   fragments on the original photo.
2. Select **Rasterize fitted stripes** to see the one-pixel-wide mask of
   open polylines. Each fitted fragment is drawn independently, so gaps are
   preserved.
3. Open the filmstrip thumbnail or the comparison block's `map`. Green
   marks nearby fitted pixels, red marks unexpected fitted pixels, and
   yellow marks reference pixels without a nearby fit. Open capture 2212
   to compare the missing regions with the original fit overlay.

**Rasterize open polylines** can also take pixel-space paths from other
tools. Its input has `units: "pixels"`, `image_size: [width, height]`, and
an `items` array with a `pixels` array of ordered XY vertices per item. The
output is a binary mask in the same grid and retains the input ticket.

The per-image guides are provided as setup. This selected gallery illustrates
guided stripe extraction and coverage, with the publisher's mask as the
comparison raster. See the [source record](SOURCES.md) for data and limits.
