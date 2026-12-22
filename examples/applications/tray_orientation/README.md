# Tray orientation inspection

Open [project.json](project.json) and choose **Run All**. Four
file tickets replay a 2×2 tray. The filmstrip shows the inspection graphics and
the verdict for each image. Select **Inspect tray orientation** and open
the **Fixture poses** graphic in **Results** to review the pocket
boxes and pose arrows. The `report` output gives the measured pose and signed
angle error for each occupied pocket. **Final tray decision** attaches the verdict
and failure reasons to the ticket.

| Ticket | Expected | What to check |
| --- | --- | --- |
| `01_pass.png` | Pass | A1, A2, B1 and B2 are occupied. Each is 5° from its expected orientation after symmetry is applied. |
| `02_wrong_angle.png` | Fail | B1 is 30° from nominal. Reason `fixture.angle_out_of_range`. |
| `03_missing.png` | Fail | B2 is empty. Reason `fixture.missing_part`. |
| `04_outside.png` | Fail | Four pockets pass and a fifth match is between them. Reason `fixture.unexpected_part`. |

Open **Results → Validation image sets** and choose **Tray orientation controls**.
The saved set checks the four verdicts
and the three preferred failure codes. You can also run it headlessly from the
repository root.

```powershell
.venv\Scripts\python.exe -m opencv_dataflow.assistant_cli run-validation examples/applications/tray_orientation/project.json --set tray_controls --report tray-validation.json --summary
```

![Four housings in the composited tray](assets/01_pass.png)

## Reuse the inspection

1. Import [tray_orientation.toolblock.json](toolblocks/tray_orientation.toolblock.json)
   using **ToolBlocks → Import ToolBlock** to add an instance. Connect a ticketed
   image source to `image`. The ToolBlock emits the original `image` and a `report`.
2. Edit `slots` in the ToolBlock parameters. Each entry has a unique `id` and
   `bounds: [x, y, width, height]` in source pixels. Use nonoverlapping rectangles.
   `expected_angle` defaults to 0°. `required: false` allows the pocket to be empty.
   Assignment uses the matched pose origin. Multiple matches in a pocket fail
   with `fixture.multiple_parts`.
3. Set `angle_tolerance`, the maximum absolute error in degrees. Positive angles
   rotate counterclockwise in the viewed image. Set `angle_period` to 360° for a
   unique orientation, 180° for equivalent half-turns, or 90° for equivalent
   quarter-turns. The example uses 180° and an 8° tolerance. Connect `report` to a
   **Final ticket judgment** block to record a final decision.
4. For a different part, open the ToolBlock and train **Locate the housings** with
   a reference in its nominal orientation. The template center is the pose
   origin by default. The bundled [reference image](assets/reference.png) lets you
   repeat training for the supplied part. Review `min_score` on the outer block and
   tune the rotation/scale search on the matcher using representative images.
   Leave headroom in `max_matches` to expose unexpected parts.

The fixed-camera fixture uses a [real T-LESS part photograph](SOURCES.md) on a
composited tray with independently specified centers and angles. Pose coordinates
are in the image plane. Qualify a real station separately with its pocket geometry,
camera and lighting variation, occlusion, and actual part samples. Use physical
calibration before consuming these poses in robot coordinates.

Run `build_example.py` with the application environment to regenerate the
reference, four control images, project, and ToolBlock from `assets/part.png`.

## Check part footprint clearance

Open [footprint_clearance.json](footprint_clearance.json) and choose **Run
All**. The filmstrip shows the projected part rectangles and pocket
boundaries. In the two rim controls, the A1 pose origin remains inside the
pocket and its angle passes. The projected rectangle explains why both
tickets fail the 6 px clearance requirement.

| Ticket | Result | A1 footprint clearance |
| --- | --- | ---: |
| `01_pass.png` | Pass | +18.17 px |
| `05_near_rim.png` | Fail, too close to the right rim | +1.99 px |
| `06_overhang.png` | Fail, extends past the right rim | −14.01 px |
| `02_wrong_angle.png` | Fail, B1 orientation | +18.17 px |

In the ToolBlock, set **Footprint** to a rectangle
`[x, y, width, height]` in trained-model pixels relative to the pose origin.
It follows the matched rotation and scale. Set **Minimum clearance** in
source-image pixels. The checker measures the smallest signed distance
from the projected corners to the four pocket boundaries. The right
boundary is at `x + width − 1` and the bottom boundary is at `y + height − 1`.
A negative value is an overhang. With the footprint field empty, the
occupancy and angle rules use the original pose-origin assignment.

The [measured case report](footprint_evaluation.json) records the limiting
edge and clearance by pocket. Use **Results → Validation image sets →
Tray footprint controls** to verify the four saved outcomes. Run
`build_footprint_clearance.py --report` to rebuild the case and its
measurements from the existing T-LESS cutout.

Use an envelope that covers the part at your taught origin. These
controls use a composite fixture and image-plane pixel measurements.
[Source and license](SOURCES.md).

## Verify where the part sits in its pocket

Open [seating.json](seating.json) and choose **Run All**. The fixture has a
taught origin in each pocket. The graph checks the matched pose origin against
that target with a 5 px limit. It also keeps the 8° angle tolerance and 6 px
minimum footprint clearance. All four tickets retain the same A1 angle.

| Ticket | Measured A1 offset | A1 footprint clearance | Ticket |
| --- | ---: | ---: | --- |
| `01_pass.png` | 0 px | 18.17 px | Pass |
| `11_position_within.png` | 3.61 px | 16.17 px | Pass |
| `12_position_shifted.png` | 9 px | 10.99 px | Fail for position |
| `05_near_rim.png` | 18 px | 1.99 px | Fail for position and clearance |

The filmstrip marks the taught origin with a cross and connects it to the
measured origin. Open **Verify seated part positions → Report** to see each
slot's signed `position_offset` as `[dx, dy]` in image coordinates and its
Euclidean `position_error`. To adapt the recipe, add
`"expected_origin": [x, y]` to each slot you want to check. Teach the coordinate
inside its slot using the same pixel grid and the same pose origin as the
matcher. The distance limit is inclusive. Pocket assignment still uses the
measured pose origin.

Use **Results → Validation image sets → Tray position controls** to replay all
four outcomes. The 5 px limit is illustrative. This replay shifts the real
part cutout on a drawn fixture and measures image-plane position.
[Image source and generated translations](SOURCES.md).
Run `build_seating.py` in the app environment to rebuild the variant and its two
additional control images.

## Register a moved tray

Open [fiducial_registration.json](fiducial_registration.json) and choose
**Run All**. Four fiducial centers locate the same 500 × 405 taught tray
grid in each camera image. The existing ToolBlock measures orientation
and footprint clearance on that grid. The filmstrip maps its pocket
outlines and arrows back onto the original camera image.

| Input | Result |
| --- | --- |
| Marked tray | All four parts pass. |
| Tray after a perspective change | All four pass with the same ±5° errors and about 18.17 px minimum clearance per pocket. |
| Moved tray with a turned part in B1 | All four parts are located. B1 fails with a 30° angle error. |
| Moved tray with marker 42 in place of 23 | Four markers are visible. The required ID 23 is missing, so the ticket fails before rectification or pocket inspection. |

Wire **Detect ArUco markers → Points** to **Rectify quadrilateral**.
Set **Required IDs** in top-left, top-right, bottom-right, bottom-left
order on the taught fixture. This replay uses **17, 4, 23, 8**. Use the
same taught width and height as the pocket recipe. The **Cubic**
interpolation setting retained all four matches at the original score
threshold in these controls.

Expose the detector's **Report** output to route a missing or ambiguous
marker set to a final judgment. The report is available when the detector
withholds its points. In the saved project, the marker hold and completed
pocket inspection have mutually exclusive final judgment paths. **Tray
fiducial registration** in **Results → Validation image sets** checks all
four outcomes.

The housings are from a real photograph. The tray, fiducials and viewpoint
changes are generated controls. A production setup needs coplanar markers
fixed to the fixture and representative camera images to qualify the
registration and clearance limits.
[Source and transforms](fiducial_registration_provenance.json).
Run `build_fiducial_registration.py` in the application environment to
regenerate the marked composites and project.
