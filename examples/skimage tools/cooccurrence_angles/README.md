# Co-occurrence by distance and angle

Open [cooccurrence_angles.json](cooccurrence_angles.json) and press **Run Once**.
The grayscale image alternates black and white every column. Both branches
measure distances of 1 and 2 pixels at 0° and 90°. Open the **Measurements**
output to see all four rows.

| Distance | Direction | Contrast | Full-frame pairs | Selected pairs |
| --- | --- | --- | --- | --- |
| 1 | Right | 49 | 9,504 | 2,256 |
| 1 | Down | 0 | 9,500 | 2,256 |
| 2 | Right | 0 | 9,408 | 2,208 |
| 2 | Down | 0 | 9,400 | 2,208 |

The selected branch counts a pair only when both pixels lie in the rectangle.
Choose **Offset index** to inspect another row in the scalar and matrix outputs.
The full-frame matrix sums to one. The counts matrix for the selected branch
sums to 4,512 for its first row because symmetric counting includes both
directions. The reported pair count remains 2,256.

The fixture was made for this project by OpenCVDataflowGUI contributors
and is distributed under the [MIT license](../../../LICENSE).
