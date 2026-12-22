# Camera health at a tote station

Open [project.json](project.json) and click **Run all**. The project shows how
to monitor a fixed camera while inventory moves through its view. It uses
three separate ARMBench replay photographs and three controls derived from
the empty replay. All assets are included and the project runs offline.

**Exclude product cavity** marks the part of the image where moving
inventory is expected. **Measure rails and fixture** uses the visible
outside structure to estimate camera position, two fixture patches to check
lighting, and the rail and fasteners to check focus. The saved reference is
pinned to a separate empty-tote photograph.

| Ticket | State | What to look for |
| --- | --- | --- |
| `EZ5895NGB8.jpg` | Healthy | The independent empty photo is about 0.26 px from the reference. |
| `P2S0835EOA.jpg` | Healthy | The loaded tote passes with about 0.70 px of displacement. |
| `OAR1KXNIME.jpg` | Warning | The upper rail shows about 28% lower sharpness. Position passes. |
| `dimmed.png` | Warning | A gain of 0.90 produces about 12–13% maximum channel change relative to the separate reference. |
| `shifted.png` | Alarm | A 5 px software translation produces about 4.85 px measured drift. |
| `blurred.png` | Alarm | Gaussian blur drops measured sharpness by about 80% on the upper rail and 43% at the fasteners. |

Open a filmstrip image to see the diagnostic text and colored regions.
Select **Measure rails and fixture** and view its **Results** to inspect
the latest **report** and **foreground_mask**. The report distinguishes
warning from healthy even though both are ticket passes. The filmstrip
uses the ticket verdict for its border and amber graphics for warnings.

Open **Results → Validation image sets…** and run **Tote station health**
to replay the six expected ticket judgments. Alarm tickets also check
their preferred failure reason.

```powershell
opencv-dataflow-api run-validation "examples/applications/camera_health/project.json" --set station_health --report station-health.json --summary
```

## Compare where to teach fiducials

Open [fiducial_placement.json](fiducial_placement.json) and choose **Run all**.
Both branches teach two landmarks on the same empty-tote reference. One uses
the exterior fasteners; the other uses holes in the tote floor. The fixture
branch reports the ticket verdict and supplies the filmstrip image.

| Replay | Exterior fasteners | Tote-floor landmarks |
| --- | --- | --- |
| `EZ5895NGB8.jpg`, empty | Healthy, 0.11 px | Healthy, 0.08 px |
| `P2S0835EOA.jpg`, loaded | Healthy, 0.57 px | Position unavailable, both landmarks lost |
| `OAR1KXNIME.jpg`, loaded | Healthy, 0.01 px | Position unavailable, both landmarks lost |
| `shifted.png`, 5 px software shift | Measured position alarm, 4.90 px | Measured position alarm, 5.00 px |

Use **Run once** to step through the cases. Open either landmark overlay or
inspect `report.position.fiducials` for the match scores and competing-peak
margins. The floor branch alarms when the current image cannot support a
position measurement. Its shift estimate is unavailable on the loaded cases.
The exterior check has visible evidence and remains healthy in both.

Run **Exterior fiducial controls** from **Results → Validation image sets…**
to verify the three passing photographs and the known shift alarm. This
comparison isolates position; focus and lighting are covered by the primary
project. Landmark placement was selected on this image set. Numerical
displacement on the separate real photos has no independent physical truth.

The photographs provide a fixed-view replay. Thresholds and exclusion regions
were chosen for this station, and the sharpness score is an image-based
indicator. The three edited controls isolate particular software changes.
See the [training guide](../../../docs/camera-health.md#train-and-run) and
the [data attribution and reproducibility notes](SOURCES.md).

## Keep occluded boundaries out of focus measurements

Open [focus_neighborhood.json](focus_neighborhood.json) and choose **Run All**.
Two focus checks use the same saved reference and known foreground mask.
The first screens each derivative's center pixel. The second enables
**Focus full neighborhood** and requires its kernel to stay inside the
visible region. Inspect the two **Report** outputs. The second check
supplies the ticket verdict and filmstrip image.

| Replay | Center samples | Full neighborhoods |
| --- | --- | --- |
| Original separate exposure | Healthy | Healthy |
| Software blur | Alarm | Alarm |
| Same blur with masked white strips | Healthy, 0% reported loss in both regions | Alarm, 78.3% loss on the upper rail and 48.7% at the fasteners |
| Denser masked strips over the blurred image | Healthy | Alarm, insufficient neighborhood support |

For the last case, over 60% of each region has a visible center pixel.
Complete neighborhoods cover only 52.9% of the upper rail and 57.3% of the
fasteners, below the same 60% requirement. The two reported coverages let
you distinguish inadequate measurement support from measured focus loss.

The side-by-side replay isolates focus. White strips are controlled
occluders with a known mask on an [ARMBench photograph](SOURCES.md). Run
**Focus neighborhood controls** from **Results → Validation image sets** to
verify the four ticket outcomes. Run `build_focus_neighborhood.py --report`
to rebuild the replay and [measured report](focus_neighborhood_evaluation.json).


## Check for clipping with a stable mean

Open [lighting_clipping.json](lighting_clipping.json) and choose **Run All**.
The same frozen reference supplies the lighting mean and the percentage
of samples near black or near white. Each control clips a small blue
patch in the left fixture region and compensates the rest of that
channel so the region mean stays close to the original photograph.

| Replay | Extra clipped samples in the blue channel | Camera state |
| --- | ---: | --- |
| Original photograph | 0.00 percentage points | Healthy |
| Small bright patch | +3.68 points near white | Warning |
| Larger bright patch | +6.95 points near white | Alarm |
| Dark patch | +6.90 points near black | Alarm |

The mean-lighting check stays healthy in all four cases. The clipping
warning is set at **2 percentage points** and the alarm at **5**. In the
filmstrip, the left fixture outline turns amber for a warning and red
for an alarm. Inspect **Report → checks** for `lighting_clipping` rows.
They show near-black and near-white percentages for both captures and
the channel changes used for the verdict.

Enable **Check lighting clipping** in the block parameters or the
trainer's **Warning / alarm limits** tab. The replay uses the existing
fixture regions and explicit cavity exclusion so the edited pixels
count as visible lighting evidence. Choose **Tote station lighting
clipping** in **Results → Validation image sets** to verify the saved
ticket outcomes.

The patches are controlled edits of a real ARMBench photograph.
[Source and edit provenance](lighting_clipping_provenance.json).
Run `build_lighting_clipping.py` to rebuild the replay.

## Check for uneven lighting

Open [lighting_uniformity.json](lighting_uniformity.json) and choose
**Run All**. The controls brighten one half of the left fixture region
and darken the other by the same amount in the blue channel. The mean
and clipping checks stay healthy in all three replays.

| Replay | Largest channel spread in the left fixture | Camera state |
| --- | ---: | --- |
| Original photograph | 2.35 percentage points | Healthy |
| Balanced ±12 level edit | 11.37 percentage points | Warning |
| Balanced ±24 level edit | 20.78 percentage points | Alarm |

Enable **Check lighting uniformity** in the block parameters or in the
trainer's **Warning / alarm limits** tab. The example warns at **8**
percentage points and alarms at **15**. Inspect the `lighting_uniformity`
rows in **Report → checks** for the 10th and 90th percentiles of signed
pixel changes and their spread in each channel. The filmstrip shows a
warning outline on the passing ticket and a red outline on the alarm.

Run **Tote station lighting uniformity** from **Results → Validation
image sets** to check the three saved outcomes. These are controlled edits
of a real ARMBench photograph. Rebuild with `build_lighting_uniformity.py`.
[Source and edit provenance](lighting_uniformity_provenance.json).
