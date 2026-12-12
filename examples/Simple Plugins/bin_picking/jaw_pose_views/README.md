# Compare jaw pose support in two views

Run [Compare jaw pose views](compare_jaw_pose_views.json) in Debug.
The generated bin contains two stationary boxes. The depth camera shifts by
10 mm. The primary capture has missing depth across part of the second box.

Open **comparison** in Results. Box 1 passes in both views. Box 2 goes
from **37.4%** support in the primary capture to **87.3%** in the
alternate. The white tick shows the 70% support threshold.

Open **pose_fit** and **graphics** on either input jaw block in Flyaround
to review where each capture agrees with the supplied pose. The comparison
uses each view's own tested rays and acceptance decision.

![Independent pose support for both capture views](assets/comparison.png)
