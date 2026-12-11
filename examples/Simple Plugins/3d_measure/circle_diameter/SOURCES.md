# Sources

The **tilted rim** control was generated with a 24 mm diameter, a tilted
plane, 13 coplanar radial outliers and 12 points offset from the plane.

The other two examples use **NIST Dimensional Metrology Group,
NIST-L2-reference-pairs, Circle3d**. These coordinate sets and reference
fits are simulated practice data released by the National Institute of
Standards and Technology for unofficial self-testing. The examples
represent software verification. Physical gauge validation is separate.
[NIST practice data](https://www.nist.gov/pml/sensor-science/dimensional-metrology/algorithm-testing) ·
[Reference fit instructions](https://www.nist.gov/system/files/documents/pml/div683/grp01/instructionsfornist-l2-reference-pairs.pdf).

The `cir6.ds` and `cir15.ds` coordinates were converted to binary PLY
in millimetres on 2026-12-10. PLY stores float32 XYZ. Original record
order and coordinates were used except for that numerical conversion.
The source archive SHA-256 is
`6c32df8f2b1ea1b94e170b8afdaa9e89e4ab08734e334737dd4829209d40c55c`.
The reference diameter for `cir6` is 159.6977219735379 mm.
The `cir15` reference is 38.6780504104209 mm.

A comparison of all 30 Circle3d cases used the original XYZ text
precision and the same fixed bands across all cases.
Thirteen all-inlier results match the published least-squares diameters
within 0.000001 mm. Two further accepted results exclude some data and
therefore use a smaller set than the publisher's reference fit.

[NIST redistribution notice](NIST_DATA_NOTICE.md)
