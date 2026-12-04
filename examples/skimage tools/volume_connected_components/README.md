# Volume connected components

Install the SimpleITK and scikit-image extras, open
[volume_connected_components.json](volume_connected_components.json), and run.
Compare the three color previews. Each shows the same XY plane, with label
colors computed after labeling the full volume.

The left pair touches by a face, the middle pair by edges, and the right
pair by a single corner across two slices. The right pair shares a color
with 26 neighbors even though a gap is visible in this plane.

| Neighbors | Contacts that join objects | Components |
| --- | --- | ---: |
| 6 | Faces | 5 |
| 18 | Faces and edges | 4 |
| 26 | Faces, edges, and corners | 3 |

The label volumes retain their calibrated grid and ticket. **Count** is
available for downstream decisions, and the color block passes through
the original plane IDs.

The repository contributors provide the synthetic volume under the MIT
license. [build_example.py](build_example.py) regenerates the graph and
volume in a fresh destination.
