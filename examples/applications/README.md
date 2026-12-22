# Application examples

Open **project.json** in the application folder. Prefer real, openly licensed captures for demonstrations. The
following are useful real-data starting points; each linked project includes
its source/license and any setup requirements.

| Application | Data and project |
| --- | --- |
| Tray orientation and clearance | [T-LESS housings in a controlled tray](tray_orientation/README.md) with orientation, near-rim and overhang controls. Compare [taught seating positions](tray_orientation/README.md#verify-where-the-part-sits-in-its-pocket) and [fiducial registration](tray_orientation/README.md#register-a-moved-tray). |
| Conveyor pick selection | [T-LESS housings on a composited conveyor](conveyor_pick/README.md), with [footprint occlusion](conveyor_pick/README.md#reject-an-obstruction-over-a-matched-part) and [observed clearance](conveyor_pick/README.md#require-observed-clearance-before-ranking). |
| Depth-assisted bin picking | [Real WISDOM RGB-D tote](depth_bin_pick/README.md). |
| Separate a real tote floor from parts | [WISDOM support-plane review](wisdom_support_plane/README.md) with publisher annotations, held-out floor measurements and [metric coverage gaps](wisdom_support_plane/README.md#find-a-connected-gap-in-the-metric-floor-grid). |
| Fixed-camera health | [ARMBench tote photographs](camera_health/README.md) with separate lighting, focus and position checks, including [focus near masked obstructions](camera_health/README.md#keep-occluded-boundaries-out-of-focus-measurements) [lighting clipping](camera_health/README.md#check-for-clipping-with-a-stable-mean) and [lighting uniformity](camera_health/README.md#check-for-uneven-lighting). |
| PCB presence/outline | [Find the boundary on VisA photographs](pcb_outline/README.md) and [inspect hull concavities](contour_defects/README.md). |
| PCB defect dimensions | [Equal-area marks on a VisA board](pcb_local_mask_inspection/README.md#reject-long-defects-with-a-small-area) with independent width and height checks. |
| Photographic color comparison | [Lab matching](lab_color_match/README.md) and [palette classification](lab_color_classification/README.md) on a real VisA PCB. |
| Calibrated hand–eye timing replay | [Fit a capture correction](hand_eye_timing/README.md) with held-out checks and a comparison of rejected searches. |
| ChArUco images to hand–eye timing | [Measure target poses from 24 images](charuco_timing/README.md), join by filename ticket, and recover a known camera offset. |
| Approved timing transfer | [Publish a timing correction and pin it in a separate inspection](charuco_timing/README.md#reuse-the-correction-in-a-separate-inspection). |
| Fixed timing verification | [Check the original offset and transforms on new motion](charuco_timing/README.md#verify-fixed-timing-against-new-motion), including a changing delay and insufficient motion. |
| Moving robot-frame measurement | [Timing and landmark replay](moving_robot_frame/README.md) with known clock offset and a pose-gap hold. |
| Clock-aligned RGB-D measurement | [Align two clocks from shared trigger events](clock_aligned_rgbd/README.md) and inspect the replay holds. |
| Conveyor tracking with recorded encoder | [Match camera exposure timestamps to encoder feedback](conveyor_tracking/recorded_encoder/README.md) and track through rollover. |
| Robot-frame landmark measurement | [Depth-to-base inspection](robot_frame_measurement/README.md) with nominal, displaced, and missing-depth controls. |
| Verify an RGB-D archive | [Measured T-LESS frame and compressed PCD](rgbd_archive_review/README.md) with missing returns, RGB and [subpixel location controls](rgbd_archive_review/README.md#check-where-points-land-within-their-original-pixels). |
| Compare a measured scan with CAD | [T-LESS RGB-D and supplied poses](tless_cad_surface/README.md) with controlled alignment failures and a [working-distance check](tless_cad_surface/README.md#screen-returns-by-working-distance). |
| Align measured elevation to a map grid | [USGS 3DEP replay](raster_grid_reprojection/README.md) with full and restricted source coverage on the same UTM grid. |
| PCB material color inspection | [VisA PCB zone checks](pcb_color_inspection/README.md), [reference-patch color correction](pcb_color_inspection/README.md#correct-color-cast-with-separate-reference-patches), [small patches](pcb_color_inspection/README.md#check-small-color-patches), and [zone uniformity](pcb_color_inspection/README.md#check-color-uniformity-within-a-zone). |
| Printed tracking-number verification | [Dynamsoft labels](label_text_verification/README.md) with OCR-to-barcode comparison and a [word confidence replay](label_text_verification/README.md#check-confidence-on-an-exact-read). |
| Code 128 quality preflight | [Dynamsoft label photographs and controls](code128_preflight/README.md), including [adjacent weak scanlines](code128_preflight/README.md#reject-adjacent-weak-scanlines). |
| Data Matrix quality preflight | [Photographed label and two controlled copies](datamatrix_preflight/README.md) for contrast and quiet-zone checks. |
| Dense Data Matrix decoding | [Compare sampling and guided rectification on Dynamsoft photographs](datamatrix_reading/README.md). |
| Shipping-label decoding | [Dynamsoft real label photographs](shipping_label_barcodes/README.md). |
| Shipping-label placement | [Photographed layout and swapped-symbol control](barcode_placement/README.md) with equal Code 128 payload counts. |
| Calibrated curved-bead inspection | [Generated bead on photographed metal](curved_bead_inspection/README.md), with width, continuity, and visibility controls. |
| Weld calipers and profile tolerance | [Guide edge searches](bead_calipers/README.md#guide-the-two-edge-searches), [check adjacent failed scans](bead_calipers/README.md#reject-clusters-of-out-of-tolerance-scans), and [compare publisher-annotated outlines](contour_profile/README.md) with [separate missing and excess limits](contour_profile/README.md#judge-missing-and-excess-material-separately). |
| Weld-bead inspection | [Real weld photographs](<../Simple Plugins/path_width/weld_bead/README.md>), using the optional SimplePathWidth integration. Pixel widths have no calibrated physical-width truth. |
| PCB pose and mounting-hole inspection | [Follow a mounting hole across VisA photographs](pose_inspection/README.md), check [its fitted center](pose_inspection/README.md#check-the-fitted-center-against-the-taught-datum), or review [board localization alone](<../Simple Plugins/pattern_matching/visa_pcb2/README.md>). |
| Clear/occupied tote | [Real ARMBench reference inspection](<../Simple Plugins/reference_inspect/armbench_tote/README.md>), with fixed-view assumptions, and [a support-mask hold](<../Simple Plugins/reference_inspect/tote_visibility/README.md>) on the same clear image. |
| Dark surface defect inspection | [VisA wax-surface photographs](surface_defect_inspection/README.md), with [seeded footprint refinement](surface_defect_inspection/README.md#refine-the-footprints-of-detected-defects) and one documented low-contrast miss. |
| Photographic defect comparison | [VisA reference-inspection hard cases](<../Simple Plugins/reference_inspect/visa_pcb2/README.md>), retaining known false alarms and misses. |

The [full applications index](../README.md#applications) also retains controlled
fixtures for exact bead/contour geometry, generated Data Matrix payloads,
known pose offsets and simulated conveyor/encoder motion. Those are explicitly
synthetic evidence for a rule or coordinate contract. Real conveyor tracking and
robot calibration need captures paired with encoder/robot data; a photograph
alone cannot supply those measurements. New showcase variants should lead with
appropriate real captures as those inputs become available.

See the [real-data source policy](../README.md#image-policy) and
[Simple Plugins guide](<../Simple Plugins/README.md>).
