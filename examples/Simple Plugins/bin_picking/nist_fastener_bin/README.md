# Screen a suction tool on real bins of fasteners

In Results, open **overlay** to compare the current candidate decisions
on the registered color grid. The compact screw case shows a yellow ring
at its first-ranked contact. The nut cases show the hold evidence.

These projects replay NIST M12 screw and nut piles from a Zivid structured-light
camera. Use **Run once** and open the **SimpleBinPicking** thumbnail in
**Flyaround**. The graph ranks the highest eligible measured contact first.
Green points on the assessment image are eligible. Red points are rejected.
Amber points have missing evidence. A white ring marks the first-ranked contact.

| Measured pile | 10 mm suction cup | 6 mm suction cup |
| --- | --- | --- |
| M12 socket-head screws | Hold · [Project](screws_standard.json) · [Assessment](screws_standard.png) | One eligible contact · [Project](screws_compact.json) · [Assessment](screws_compact.png) |
| M12 hex nuts | Hold · [Project](nuts_standard.json) · [Assessment](nuts_standard.png) | Hold · [Project](nuts_compact.json) · [Assessment](nuts_compact.png) |

Both sealed recipes use the same contact, tilt and clearance thresholds in
both scenes. The compact tool uses a smaller cup and body. The picker evaluates
geometry and observed clearance for up to 768 candidate locations per run.
The screw result is a contact proposal from one view. The three holds mean
the evaluated candidates did not pass the screen. The publisher supplies
no grasp labels or robot outcomes.

In the [10 mm screw project](screws_standard.json), select candidate 28 in
**Review completed bin-picking evidence…**. Under **Clearance witnesses…**,
all 51 retained unknown queries have incomplete depth. The 6 mm recipe on
the same capture supplies one eligible contact for comparison.

The builder projects the measured XYZ samples into a virtual pinhole grid.
Each occupied pixel keeps the nearest measured return and its associated RGB.
The method leaves unobserved pixels at zero. A bin reference comes from six
rim patches per capture and the relative rim-to-bottom depth of NIST's empty
bin scan. The taught envelope and virtual camera are for offline comparison.

[Evidence and input hashes](evidence.json) · [NIST attribution and terms](ATTRIBUTION.md)
