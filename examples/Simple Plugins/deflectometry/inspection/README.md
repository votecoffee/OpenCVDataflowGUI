# SimpleDeflectometry inspection

Open [project.json](project.json) and click **Run all** to inspect three
SOFAST replays from an acquired mirror-facet capture. The app loads the
bundled plugin and reuses one pinned reference. The diagnostic images
appear in the result filmstrip.

| Replay | Comparable pixels | Result |
| --- | ---: | --- |
| Recorded X/Y sequence | 114,356 of 114,359 | Pass with zero phase change. |
| Cyclic X-frame order error | 114,356 of 114,359 | Fail. The X phase changes by about 1.571 rad and the Y phase stays unchanged. |
| Restricted test mask | 86,860 of 114,359 | Fail at 76.0% coverage. Measured pixels still show zero phase change. |

The order control deliberately assigns the same four X images to the wrong
declared phase steps. The mask control excludes columns 355–434 of the
reduced camera grid. Both reuse the original measured pixel arrays. The
checks use a 0.45 rad change limit and 95% minimum coverage. See the
[SOFAST data sources and scope](SOURCES-SOFAST.md).

## Compare completed SOFAST captures

1. From a fresh project, click **Run once** and select **Measure wrapped
   phase and coverage**. In **Results**, open **Review completed patterns
   and phase changes…** and click **Pin displayed run**.
2. Run the order control and click **Capture latest completed run**. In
   **Compare captures**, switch between **Signed X phase change** and
   **Signed Y phase change**. Shift-click within the facet to inspect the
   two values at a source pixel.
3. Run the mask control and capture the latest completion. In **Coverage
   transitions**, the 27,496 pixels lost from the baseline appear in orange.
   Their phase is unavailable. **Export comparison…** writes the exact
   coverage and phase arrays with the two completion identities.

The example uses wrapped phase in uncalibrated camera-code units. It
demonstrates replay and inspection gating on one measured mirror facet with
controlled input errors.

## Other inspection projects

| Project | Entry point |
| --- | --- |
| analytic change | [analytic_change.json](analytic_change.json) |
| analytic clean | [analytic_clean.json](analytic_clean.json) |
| analytic missing | [analytic_missing.json](analytic_missing.json) |
| connected change | [connected_change.json](connected_change.json) |
| graphics off | [graphics_off.json](graphics_off.json) |
| missing | [missing.json](missing.json) |
| test mask restricted | [test_mask_restricted.json](test_mask_restricted.json) |
| whole period shift | [whole_period_shift.json](whole_period_shift.json) |

The [portable archive example](../portable_phase/README.md) retains the
single-capture SOFAST self-comparison through the sealed capture path.
Original source, model and qualification notes are retained in the
[tool guide](../dev/README.md). Attribution also remains in the project comment blocks.
