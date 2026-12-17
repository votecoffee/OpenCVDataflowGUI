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

The photographs provide a fixed-view replay. Thresholds and exclusion regions
were chosen for this station, and the sharpness score is an image-based
indicator. The three edited controls isolate particular software changes.
See the [training guide](../../../docs/camera-health.md#train-and-run) and
the [data attribution and reproducibility notes](SOURCES.md).
