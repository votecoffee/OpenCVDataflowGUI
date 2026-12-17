# Tote visibility and reference inspection

Open [project.json](project.json) in the current app. The bundled
SimpleReferenceInspect compares independent ARMBench photographs with a
separate empty-tote reference. The **Support** connector receives each
image's alpha channel as an observation-validity mask.

| Frame | Reference coverage | Result |
| --- | ---: | --- |
| EZ5895NGB8, clear tote | 100% | Pass with 3,475 flagged pixels, within the 9,398 px allowance |
| P2S0835EOA, loaded tote | 100% | Fail with 81,820 flagged pixels |
| EZ5895NGB8, limited support control | 48.96% | Not evaluated because coverage is below 98% |

The last frame has the same RGB pixels as the clear photograph. An authored
alpha mask marks part of that capture unavailable. This isolates what happens
when expected pixels are missing. The actual evaluation compares only the
aligned, visible signal, with the trained cavity and the existing area limits.

## Review the completed evidence

1. Click **Run once**. Select **Inspect occupancy with a coverage gate**.
   In **Results**, choose **Review completed reference inspection…**.
   Select **Pin as reference** to keep the clear capture.
2. Click **Run once** for the loaded tote. The first review stays frozen.
   Click **Capture latest completed run** to update the current capture.
   **Compare captures…** shows the newly flagged pixels on the common
   inspected reference grid. **Export comparison…** saves the map and both
   completion records.
3. On the loaded run, click **Preview limits…**. Set **Maximum total area**
   to 100,000 px and click **Preview** to see the hypothetical pass alongside
   the recorded failure. The example keeps the original 9,398 px limit.
4. Click **Run once** for the limited-support frame and capture it in Results.
   The review reports **Not evaluated**. The comparison and tolerance preview
   require evaluated pixels, so no change map is available for this pair.

The saved **Tote visibility controls** validation set scores the two inspection
decisions and the distinct coverage failure. It can be run from the repository root:

```powershell
opencv-dataflow-api run-validation "examples/Simple Plugins/reference_inspect/tote_visibility/project.json" --set tote_visibility --summary
```

[ARMBench source, license and prepared image hashes](../armbench_tote/SOURCES.md) ·
[Visibility-control provenance](sources.json).
