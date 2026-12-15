# Hand-eye timing from recorded motion

**Calibrate hand–eye timing from motion** (`calibration.hand_eye_time_offset`)
fits one constant timestamp correction alongside the camera and target mounts.
It works with a fixed camera watching a target on the gripper, or a camera on
the gripper watching a stationary target. Feed target poses from a calibrated
camera and time-stamped robot feedback from one run. The block runs offline.

For settled fixed-camera captures with known synchronization, use the
[fixed-camera robot-world project](<../examples/opencv tools/robot_world/README.md>).
That project fits the target-to-tool and camera-to-base transforms and checks
them on independent poses. Settled captures have little information about a time
offset. Use varying speeds and rotation about multiple axes for a timing fit.

## Record the inputs

The timing block accepts a `hand_eye_motion_v1` JSON file in **Path** or the
same object on **Motion**. These are the required fields:

| Field | Value |
| --- | --- |
| `schema` | `hand_eye_motion_v1` |
| `run_id`, `clock_domain` | Nonempty names for one acquisition run and its declared timeline |
| `robot_track` | Ordered list of `{stamp_ns, run_id, pose}` from measured or simulated feedback |
| `observations` | Ordered list of `{id, role, stamp_ns, run_id, pose}` from target detection and PnP |

Every pose is a `pose_3d_v1` record with named frames, `units: "m"` and a
4×4 `source_to_target` matrix. Robot feedback must be gripper-to-base. Image
observations must be target-to-camera in the matching optical frame. Preserve
the original integer nanosecond header stamps and use one run from start to
finish. Translate clock epochs upstream if needed. All lookup times across the
configured offset range must have bracketing feedback within **Max robot gap ms**.
Keep enough feedback before the first view and after the last view.

When a separate camera clock and robot clock can both record a shared trigger,
see [clock alignment](clock-alignment.md) for fitting that conversion and applying
it at pose lookup. Fit any residual capture delay against the same converted
clock used by the inspection.

Assign each image a unique ID and role `train` or `held_out` before fitting.
Use 4–64 training views and at least three held-out views by default. Prefer a
different motion segment for the held-out views. Keep the camera and target mounts
rigid. Use calibrated camera intrinsics at the recorded image size and a metric
board definition. For rolling shutter or long exposures, record shutter behavior
and exposure timing independently.

## Build the pose list from recorded images

The [ChArUco timing example](../examples/applications/charuco_timing/README.md)
detects the board, refines the corners, and runs PnP on the original camera
images. Batch the emitted poses using **Batch serial entries** with one entry
per declared capture. Connect **Group** to **Assemble timed hand–eye observations**
(`calibration.assemble_hand_eye_motion`), then send **Motion** to the timing fit.

Supply `hand_eye_motion_manifest_v1` on **Manifest** or in the project's **Path**
field for this block. It uses the same `run_id`, `clock_domain`, and `robot_track`
fields as the fit. Its 5–64 ordered image records contain `id`, `role`, and
`stamp_ns`. Use a unique string capture ticket for every pose, matching the
manifest ID exactly. Filename tickets work for a single recording with unique
filenames. The assembler withholds motion if IDs are unreadable, duplicated,
unknown, missing, or rejected upstream, or if the group mixes ticket sources.
It emits the associated observations in timestamp order even if the poses
arrive out of order. Keep each replay scoped to a single recorded run.

## Fit and read the decision

The sign convention is **robot query time = image header time + offset**.
An image stamp 35 ms earlier than the matching robot pose needs a +35 ms correction.
The block searches the configured interval, recomputing the spatial fit on the
training pairs at each candidate offset. It interpolates reported positions
linearly and rotations with SciPy spherical interpolation. A bounded local
search refines the best interior solution. The training cost must rise away
from that solution by the configured profile separation.

Open the [calibrated timing replay](../examples/applications/hand_eye_timing/README.md)
for a synthetic +5 ms fit connected to an independent RGB-D sequence. Wire the
approved `correction` to **Pose at capture time** to use it in recorded
measurement. It carries `model: pose_time_correction_v1`, the declared
`clock`, the calibration `run_id`, and `offset_ms`. Use a correction derived
for the same acquisition timing path. A clock-label match checks the
declaration. The held-out decision controls whether a correction is emitted.

The [timing-search review](../examples/applications/hand_eye_timing/README.md#review-timing-search-rejections)
uses the same recording to demonstrate an accepted fit, a search that ends on
a boundary, and a minimum with insufficient cost separation. Select **Timing
search** in the tool's results to see the sampled weighted training cost.
The report keeps the candidate and stable rejection reason. When spatial fit
cannot be evaluated, unavailable profile entries are null. Search-rejected
reports have no held-out closure because the solver has no approved candidate
to evaluate. Lean runs keep the numeric report with graphics disabled.

The report retains the training cost profile, sample IDs, original image stamps,
corrected lookup stamps, and closure errors. Training and held-out RMS thresholds
gate emission of the offset and both transforms. For the fixed-camera case,
`mount_to_gripper` is target-to-tool and `station_to_base` is camera-to-base.
For the wrist-camera case they are camera-to-tool and target-to-base, respectively.

The offset is an estimate of effective alignment over the recorded interval.
Its model uses one constant correction. Clock drift, rolling shutter and
transport variation require separate measurement. A boundary or ambiguous
result calls for a better-excited motion segment or a justified search interval.

## Publish a correction for another project

Connect both **Correction** and **Report** from the same fit to **Save approved
hand–eye timing** (`output.hand_eye_timing`). It publishes a new JSON file
containing the offset, declared clock, calibration run ID and held-out summary.
Rejected fits withhold the correction. The writer preserves any existing file
at the chosen path, so choose a fresh name for a new revision. Its **Info** output
reports the file's SHA-256.

In the inspection project, select the file in **Load approved hand–eye timing**
(`calibration.load_hand_eye_timing`). Enter the saved SHA-256 in **Expected sha256** to
require the exact selected bytes. Wire **Correction** to **Pose at capture
time**. The lookup checks that the capture, saved correction and trajectory use
the same declared clock. The label and digest check the selected input.
Requalify the offset if the acquisition timing path changes. See
[the two-project replay](../examples/applications/charuco_timing/README.md#reuse-the-correction-in-a-separate-inspection).

## Verify the fixed correction on a new motion recording

Use **Verify hand–eye timing on new motion** (`calibration.verify_hand_eye_timing`)
to apply the approved **Correction** and its fixed **Mount to gripper** and
**Station to base** poses to a separate recording. Set the arrangement and
frame names to match the calibration. Provide 5–128 target observations in the
same `hand_eye_motion_v1` format and mark every view `held_out`. Use a new
`run_id` and the same declared clock. The tool holds the offset and poses fixed
while checking the configured translation and rotation limits for every view.

**Probe ms** samples robot feedback before and after each corrected timestamp.
The report gives the weighted RMS change in the moving pose in each direction,
including the rotational displacement at **Rotation weight mm**. Both sides
must meet **Min pose response mm**. Use enough feedback to bracket the full
probe within **Max robot gap ms**. If motion is insufficient or the fixed
calibration fails closure, the report remains available and the correction is
withheld. A passing check emits the supplied correction.

The [fixed timing verification example](../examples/applications/charuco_timing/README.md#verify-fixed-timing-against-new-motion)
compares a matching recording, a growing clock delay and a stationary
recording. Its per-capture chart shows which views exceed the closure limits.
Closure checks the combination of timing, geometry and target detection.
Independent measurements are needed to isolate the cause of a failure.

## Qualify against a physical reference

Keep an independent surveyed target pose or metrology points in the robot base
frame. Establish frame direction, length units and reference uncertainty before
collecting data. Log camera exposure stamps, encoder-backed robot feedback,
intrinsics and target identifications with an immutable run identity. Fit on a
training motion, then report the fixed solution's errors against separate
positions and a separate moving sequence at the intended speed. Record repeat runs
with an independent trigger or pulse measurement to assess timing stability.
Choose application tolerances from the required task accuracy and reference
uncertainty. The recorded simulation tests establish software behavior.

Background on joint temporal and spatial calibration is available in the
[Furgale, Rehder and Siegwart paper](https://www.research-collection.ethz.ch/items/487b06bb-dcbe-411d-ab46-8580147273ac).
The interpolation convention follows the [SciPy Slerp reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Slerp.html).
