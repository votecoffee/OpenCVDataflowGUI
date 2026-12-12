# Diagnose missing depth at the jaw pose gate

Run [Diagnose missing depth](diagnose_missing_depth.json) in Debug.
Two known box poses are supplied on one generated first-return depth
image. The second box has a band of missing depth.

Open **pose_diagnostics_image** in Results. The white marker shows the
70% support threshold. The first pose passes with 77.7% support. The
second holds at 37.4%, with missing depth as its largest unresolved group.
Neither pose shows a front conflict.

Open **pose_fit** in Flyaround for the colored CAD samples. Open
**graphics** to see those queries alongside the measured scene and the
jaw geometry. The **pose_diagnostics** data output carries the row counts
and limiting checks for downstream reports.

![Pose support chart for two boxes](assets/diagnose_missing_depth_review.png)
