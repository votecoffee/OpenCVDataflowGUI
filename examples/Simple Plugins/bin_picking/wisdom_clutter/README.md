# Pick selectively from a crowded tote

In Results, open **overlay** for the live camera view. In the obstructed
case, magenta shows measured points from the neighboring package inside
the tool sweep. Open **graphics** in Flyaround to inspect the approach in 3D.

Open a project and use **Run once**. Select the picker’s result thumbnail and
open **Flyaround** to inspect the bin, cup, sweep and points used as evidence.
The linked assessments show eligible contacts in green, rejected contacts in
red and unknown clearance in amber. A white ring marks the first-ranked contact.
On the target-only projects, magenta crosses mark observed sweep hits on other
labeled instances.

| Recorded tote | Application | Expected result |
| --- | --- | --- |
| Frame 180 | [Clear from the highest eligible contact](clear_packed_tote.json) · [Assessment](clear_packed_tote.png) | Instance 4, 43.5 mm above the taught floor. |
| Frame 180 | [Request the partly covered package](pick_covered_package.json) · [Assessment](pick_covered_package.png) | One eligible contact on instance 5, 11.8 mm above the floor. Another candidate hits measured depth from instance 2. |
| Frame 113 | [Hold on the obstructed target](hold_occluded_target.json) · [Assessment](hold_occluded_target.png) | No candidate passes on instance 8. Two candidate sweeps hit measured depth from instance 3. |
| Frame 113 | [Allow any visible instance](allow_other_instances.json) · [Assessment](allow_other_instances.png) | Instance 6, 61.3 mm above the taught floor. |

Each pair shares the recorded depth and the same 16 mm suction recipe. The
instance map controls where the picker can propose a contact. Every depth
sample, including the items excluded as targets, still participates in
clearance checks. The recipe uses the publisher's camera intrinsics and a
work volume taught from visible floor patches and a marked footprint.

The instance labels are the publisher's hand annotations. The two frames
were selected to demonstrate different operator decisions. The results
evaluate visible contact geometry and sampled clearance. There are no
published grasp outcomes for these frames.

[Evidence and input hashes](evidence.json) · [Dataset attribution](ATTRIBUTION.md)
