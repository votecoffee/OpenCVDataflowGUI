# Label coloring

Open [label_coloring.json](label_coloring.json) and run the graph. The label
plane contains three objects with IDs 7, 300, and 62,000. Both rendering
blocks align a grayscale underlay to the label plane by pixel index.

**Overlay the label palette** shows the three objects in contrasting colors
while retaining the underlay shading. **Fill with mean intensity** replaces
each object with its mean gray value. The background retains the underlay
in both results. **Measure the original labels** reads the pass-through
label output from the overlay block and reports the same three IDs.

The input images are original synthetic fixtures created by OpenCVDataflowGUI
contributors under the repository's MIT license. [build_example.py](build_example.py)
regenerates both PNGs and the project in a fresh destination.
