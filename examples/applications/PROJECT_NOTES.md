# applications project notes

Use the project link to locate the saved graph. The note identifies what the
graph inspects, measures or demonstrates and what result to review.

| Project | Inspects or measures | Purpose and expected result |
| --- | --- | --- |
| [Tray orientation](tray_orientation/tray_orientation.json) | Occupancy and angle in a four-pocket fixture | Run All for one pass and three failures with distinct reasons. Import the ToolBlock to reuse the inspection. |
| [bead_calipers/bead_calipers.json](<bead_calipers/bead_calipers.json>) | Bead width calipers | Measure paired edges and bead width with a synthetic image. |
| [contour_defects/contour_defects.json](<contour_defects/contour_defects.json>) | Replay two notched parts · Contour defect inspection | The command reports one pass and one failure and returns exit code 1. |
| [contour_profile/contour_profile.json](<contour_profile/contour_profile.json>) | Nominal part silhouette and Sample part silhouette · Contour profile tolerance | The project compares a nominal outline with a sample that has a 6-pixel notch and a 9-pixel protrusion. |
| [Timing-search review](hand_eye_timing/timing_search_review.json) | Weighted hand–eye timing cost and rejected offsets | Compare a valid search, a boundary minimum, and an insufficiently separated minimum on the same recording. |
| [Calibrated hand–eye timing replay](hand_eye_timing/calibrated_timing_replay.json) | Held-out timing calibration and depth-to-base measurement | Recover the injected +5 ms offset, check two landmarks and observe the hold on frame 3. |
| [ChArUco images to hand–eye timing](charuco_timing/charuco_timing.json) | Board corner detection, ticketed PnP and robot feedback timing | Run All to recover approximately +35 ms from 24 rendered views and inspect independent closure on six of them. |
| [Export ChArUco timing](charuco_timing/export_timing.json) | Approved pose timing transfer | Run All on a copied case to publish one new correction JSON and inspect its SHA-256. |
| [Measure with approved timing](charuco_timing/apply_approved_timing.json) | Pinned correction applied to independent RGB-D replay | Run All for two passing landmarks and a hold on the third capture's 60 ms feedback gap. |
| [Verify fixed timing](charuco_timing/verify_fixed_timing.json) | Independent closure with the correction and both poses held fixed | Run All to compare passing motion, a growing clock delay, and a stationary recording that cannot confirm timing. |
| [Moving robot-frame measurement](moving_robot_frame/moving_robot_frame.json) | Capture timestamp to flange pose to robot-base depth | Run with a +5 ms and a 0 ms offset, then inspect the blocked geometry on capture 3. |
| [Clock-aligned RGB-D measurement](clock_aligned_rgbd/clock_aligned_robot_frame.json) | Paired trigger clock conversion and depth-to-base measurement | Run All to recover +450 ppm and see two passes, a feedback-gap hold and a capture outside the calibrated clock interval. |
| [Robot-frame landmark measurement](robot_frame_measurement/robot_frame_measurement.json) | Metric depth pixels and a camera-to-flange-to-base chain | Compare measured base-frame landmarks and distinguish displacement from missing depth. |
| [PCB material color inspection](pcb_color_inspection/pcb_color_inspection.json) | Multi-zone Lab, usable coverage, and annotated ticket results | Replay two VisA PCB photographs and isolated wrong-color and glare controls. |
| [Printed tracking-number verification](label_text_verification/label_text_verification.json) | OCR, Code 128 and exact text comparison | Replay unchanged labels and mismatched, missing-print and missing-code controls. |
| [Code 128 quality preflight](code128_preflight/code128_preflight.json) | Decoder and image-quality checks | Replay five shipping-label controls and verify that readable codes can fail the configured limits. |
| [conveyor_pick/conveyor_pick.json](<conveyor_pick/conveyor_pick.json>) | 25 synthetic parts · Conveyor pick selection | The simulated obstacle mask demonstrates a clearance constraint. |
| [Conveyor pick replay](conveyor_pick/conveyor_pick_replay.json) | Shape matches and clearance on a composited belt | Six tickets test downstream priority, obstacle, angle, neighbors and no-pick behavior. |
| [conveyor_tracking/conveyor_tracking.json](<conveyor_tracking/conveyor_tracking.json>) | Conveyor demo frames · Conveyor tracking | Inspect the tracks and projected positions after several frames. |
| [Recorded conveyor encoder](conveyor_tracking/recorded_encoder/conveyor_encoder_replay.json) | Exposure-time interpolation and conveyor track continuity | Run All to see rollover, a missed detection, a withheld frame on a feedback gap, and an offscreen part prediction. |
| [Project conveyor tracks](conveyor_tracking/recorded_encoder/conveyor_projection_replay.json) | Independent encoder lookup against stored camera tracks | Compare the camera-gap update, offscreen projection, and removal at the last-detection travel limit. |
| [Conveyor inspection line](conveyor_tracking/recorded_encoder/conveyor_crossing_replay.json) | Directional arrival with encoder and camera provenance | Run All for one offscreen crossing in the second lane between encoder counts 321 and 327. |
| [Taught conveyor motion](conveyor_tracking/recorded_encoder/conveyor_taught_motion_replay.json) | Signed pixels per count fitted from multiple target passes | Run All to qualify the vector and replay a crossing at count 326. The optional held-out slip file withholds the fit. |
| [Calibrated conveyor crossing](conveyor_tracking/recorded_encoder/conveyor_belt_plane_replay.json) | Workplane coordinates for a downstream crossing | Run All for one crossing at [60.5, 26.25] mm. Clear Qualified bounds and rerun to hold the same point outside the raster. |
| [datamatrix_reading/datamatrix_reading.json](<datamatrix_reading/datamatrix_reading.json>) | Data Matrix reading | Read the bundled synthetic Data Matrix and verify the decoded text. |
| [Calibrated curved-bead inspection](curved_bead_inspection/curved_bead_inspection.json) | Closed-path width, missing material and unmeasurable sections | Replay six calibrated controls and inspect the mapped defect lengths. |
| [Depth-assisted bin picking](depth_bin_pick/depth_bin_pick.json) | Ticket-coordinated RGB-D suction plan | Replay one eligible tote, an obstructed target and an empty target map. |
| [Dark surface defect inspection](surface_defect_inspection/surface_defect_inspection.json) | Local contrast and connected patches in real VisA wax photographs | Replay eight publisher test images with seven expected verdicts and one retained miss. |
| [lab_color_classification/lab_color_classification.json](<lab_color_classification/lab_color_classification.json>) | Real blue PCB substrate · Lab color classification on a real PCB photograph | The measured CIEDE2000 difference is approximately 5.353, below the illustrative maximum of 15. |
| [lab_color_match/lab_color_match.json](<lab_color_match/lab_color_match.json>) | Real blue PCB substrate · Lab color matching on a real PCB photograph | The measured CIEDE2000 difference is approximately 5.353, below the illustrative maximum of 15. |
| [pcb_outline/pcb_outline.json](<pcb_outline/pcb_outline.json>) | Blue PCB outlines in two real VisA photographs | Verify board presence by finding one external contour above the minimum area. Review the outline on each photograph and the area in pixels. |
| [pose_inspection/pose_inspection.json](<pose_inspection/pose_inspection.json>) | References and scene · Pose-relative inspection | Train a geometric pattern and use its detected pose to position a circular inspection region. |
| [shipping_label_barcodes/maxicode_crop.json](<shipping_label_barcodes/maxicode_crop.json>) | The MaxiCode section of a photographed shipping label | Crop the target symbol and verify its decoded content in the barcode result. |
| [shipping_label_barcodes/shipping_label_barcodes.json](<shipping_label_barcodes/shipping_label_barcodes.json>) | Carrier labels containing Code 128 symbols | Decode both symbols and review their text and positions on the label. |
