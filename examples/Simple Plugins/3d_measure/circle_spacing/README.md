# Circle spacing

Open a project in OpenCVDataflowGUI and run once. Choose **Cloud / surface**
to review the two rims in Flyaround and **Output / summary** to read the
dimensions and decision. Yellow marks in-plane spacing and pink marks the
height offset from the datum rim.

| Project | Expected result |
| --- | --- |
| [Tilted rims](tilted_rims.json) | 40 mm in-plane spacing, 3 mm height offset, 40.112 mm direct distance and 8° between the planes. |
| [Angle limit](angle_exceeded.json) | The same measured values with a failed 7° angle limit. |
| [NIST practice pair](nist_pair.json) | 220 mm in-plane spacing and 6 mm height offset within the comparison limits. |
| [NIST short arc](nist_short_arc.json) | The second edge has about 86.3° of support. The fit and pair dimensions are withheld. |

For another part, isolate the two rim point clouds upstream and put them
in the same frame with a declared unit of mm or m. Connect the first rim
to **datum** and the second to **other**. Set plane and radial tolerances
and inspect supporting points and measured arcs before setting limits.

## Source and license

The tilted examples and project code use the [MIT license](LICENSE).
The practice inputs are from NIST's Dimensional Metrology Group,
*NIST-L2-reference-pairs*, Circle3d records 6, 16 and 15. On 2026-12-11,
their coordinates were rigidly placed from the published reference fits
onto a shared grid, then converted to float32 PLY in millimetres. The
datum reference center is at the origin. The second reference center is
at (220, 0, 6) mm. [NIST practice data and fits](https://www.nist.gov/pml/sensor-science/dimensional-metrology/algorithm-testing) · [NIST data notice](NIST_DATA_NOTICE.md) · [Inputs and transforms](nist_provenance.json)

The NIST samples simulate CMM observations and are supplied for software
verification. Independent physical gauge validation remains open.
