# Verify removal of a fallback jaw target

Open [Verify jaw fallback](verify_jaw_fallback.json) and run it in Debug.
The example inspects two parts in a generated first-return depth pair.
The after capture removes the second-ranked target. The first-ranked part
stays in place.

| Result | Expected observation |
| --- | --- |
| Rank 1, box-1 | Retained height on 11,623 target pixels |
| Rank 2, box-2 | Lower depth on 11,623 target pixels |

Open **overlay** on the selector to see the footprint. Open the comparison
**overlay** and **graphics** for the depth result and native Flyaround.
The picker and comparison blocks share one sealed jaw recipe. The selected
report carries the part ID, grasp name and before capture.

This controlled example uses generated depth, model geometry and poses.
The result measures observed depth change.

![Jaw target selection and measured depth change](assets/review.png)
