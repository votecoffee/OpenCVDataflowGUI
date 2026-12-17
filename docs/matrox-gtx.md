# Matrox Iris GTX capture

Find **Matrox Iris GTX capture** (`input.matrox_gtx`) under **Industrial
integration → Matrox**. The block emits one ticketed capture per activation.
Its default mode, **replay**, reads a completed capture on disk. Open the
[bundled grid project](<../examples/industrial integration/matrox_gtx/project.json>)
to try the workflow offline.

## Ports

| Port | Direction | Meaning |
| --- | --- | --- |
| `enable` | Input | True level required at the live trigger edge. |
| `trigger` | Input | Live capture starts at a rising edge. Feed both high and low levels to rearm. A missing trigger cannot start a capture. |
| `ticket` | Input / output | The normal source ticket. Select **External** to carry a caller's ticket across the shot and its image. The default issues an automatic ticket. |
| `image` | Output | Native monochrome PNG, preserving its stored bit depth and pixel grid. |
| `capture_ok` | Output | True after the completed receipt, result, report and raw image are verified. False on a rejected attempt. |
| `inspection_passed` | Output | The camera program's pass or fail judgment for the verified image. Absent on a rejected attempt. |
| `measurements` | Output | `recipe_id`, raw unsigned `axis_words` and `axis_positive` by axis, `percent_area_word`, the offset/calibration bits, and selected finite numeric `report_values`. |
| `info` | Output | Receipt digest as `capture_id`, archive base name, source hashes, recipe, two clock readings and capture/inspection status. The native image carries the same record in its `matrox_capture` payload. |
| `annotated` | Output | Optional camera-rendered JPEG. Enable **Include annotated** and expose this port to wire it. |

A verified capture emits a passing source outcome even when
`inspection_passed` is false. Connect the raw image to an independent grid,
measurement or inspection block. Use **Final ticket judgment** with the
explicit boolean decision when the camera program's judgment should decide
the ticket. A rejected attempt emits its failure status and ticket without
an image or measurements. An unarmed live activation emits no outputs.

Numeric assembly words are expressed in the camera program's encoding.
Interpret the axes and percentage according to the active recipe and branch.
The capture supplies the host request timestamp and the camera's reported
archive time as separate fields. Use the receipt digest or the normal ticket
for joins. A synchronized PLC frame ID is unavailable in this bridge contract.

## Offline replay

Set **Receipt path** to the one-shot bridge's committed `shot.json`. Keep
`frame.png`, `frame.txt` and optional `frame.jpg` alongside it. The
bridge publishes the receipt after the result, archive download, confirmed
connection close and confirmation that the outputs were released. Dataflow
checks the 64-byte result, file digests, image shape, single archive basename,
and agreement between the PLC trigger, recipe and inspection fields in the
camera report and the receipt. **Include annotated** decodes and verifies
the JPEG when the receipt lists one.

**Save As** preserves the link to the source receipt. Move or copy the entire
case folder to carry the capture alongside its example project. Bench captures
may contain customer imagery and private camera details.

## Optional live capture

Configure an already qualified, private Matrox one-shot bridge on the host.
The compatible bridge supplies `gtx.py` with a synchronous `shot(dest, pw)`
entry point that creates a new capture directory and commits `shot.json`. Its
own scanner, pinned host key, preflight checks, exclusive-owner handshake,
identity, recipe and release checks stay in that locally maintained bridge.
The app runs it in an owned child process with a deadline. The bridge and
camera profile are installed separately.

Set these environment variables before starting Dataflow or its runner. The
saved project contains the mode and enable controls. Paths and the password
come from the host environment.

| Variable | Value |
| --- | --- |
| `OPENCV_DATAFLOW_MATROX_GTX_PYTHON` | Absolute path to the bridge Python interpreter with its dependencies installed. |
| `OPENCV_DATAFLOW_MATROX_GTX_BRIDGE` | Absolute path to the trusted local `gtx.py`. |
| `OPENCV_DATAFLOW_MATROX_GTX_CAPTURE_ROOT` | Existing private output directory used by every Dataflow process sharing this camera. |
| `OPENCV_DATAFLOW_MATROX_GTX_PASSWORD` | Secret supplied through the operator's process environment. |

Select **live**, turn on **Live enabled**, and wire **Enable** and **Trigger**.
**Timeout seconds** bounds the wait for the bridge. Use a qualified bench or
cell with the scanner ownership configured for that bridge. A pending shot
holds the `acquisition.hold` file in the capture directory root. A successful
verified shot releases it. On timeout, interruption or validation failure,
review the named attempt directory, verify scanner ownership and camera/output
state through the cell procedure, then clear the hold before rearming. The
block does not retry an uncertain trigger. Preview and validation jobs are
excluded from live acquisition.

## Related robot and PLC blocks

- `industrial.fanuc_position` reads initialized Cartesian position, motion
  group, UFRAME, UTOOL and the controller timestamp through FANUC Workbench.
  `industrial.fanuc_pose` checks frame/tool numbers and converts XYZ/WPR to a
  ticketed pose. `industrial.fanuc_uframe` and `industrial.fanuc_utool` read
  indexed assigned offsets.
- `input.logix_tags` can read trigger and ticket values and
  `industrial.logix_write` handles gated result writeback. The Matrox bridge
  owns the camera's separate scanner handshake.
- Use the [industrial integration guide](industrial-integration.md) for the
  robot and PLC blocks and their runnable examples.
