# Fringe capture stability

These projects compare two simulated camera reference exposures taken around an
ordered Gray/phase scan. They hold the analytic scan stack fixed to isolate the
gate. All input images and numerical captures are generated controls.

| Project | Expected result |
| --- | --- |
| [Consistent reference](consistent.json) | 0 changed pixels out of 6,912. Open the scanner's Flyaround view to see the reconstructed plane. |
| [Shifted target](shifted_target.json) | A 9-pixel shift produces 360 changed pixels. The two red strips show where the target edge moved. The scanner waits for a capture. |
| [Clipped witness](clipped_witness.json) | The amber upper quarter is unusable at the white limit. Coverage drops to 75% and the scanner waits. |

Run a project and select **Compare capture bookends**. In **Results**, choose
**Output / overlay** to review the change locations or **Output / difference**
for the normalized differences. The report records the limits, pixel counts
and decision. For a new capture, record the same fixed projector pattern before
and after the scan with constant exposure and gain. Supply the two project-local
linear monochrome images, the actual sensor code scale, the scan ID, original
camera grid ID, exposure in seconds and reference-pattern ID.

The gate can also react to lighting changes and has no observations inside the
sequence. Establish thresholds with stable and disturbed captures from the
actual rig before relying on the decision.
