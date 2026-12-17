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
