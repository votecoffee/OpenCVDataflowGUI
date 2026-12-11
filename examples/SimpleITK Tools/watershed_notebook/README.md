# Compare watershed basins and teaching markers

Both projects use the same real MRI from the bundled MSD Task04 Hippocampus
subset. Install the optional `simpleitk` extra, open a project, and click **Run**.
Select a watershed block to inspect its **Review** output and **Info** data,
or double-click the filmstrip to enlarge the review image.

- [Compare watershed levels](compare_watershed_levels.json) applies a physical
  Gaussian gradient at sigma 0.7 to MRI case 001. Raising **Level** from 0 to 4
  reduces the basin count from **4,128 to 365** on SimpleITK 2.5.7.
- [Marker-controlled MRI watershed](marker_watershed_mri.json) floods the
  finite-difference gradient from **200 teaching voxels**. Labels 1 and 2
  mark the anterior and posterior structures, and label 3 marks the
  background. On this case the Dice scores against the expert labels are
  **0.720 and 0.722**. The teaching coordinates come from the same expert
  annotation used for scoring. Use those scores to assess this example
  replay. The graph reads the expert volume only for scoring.

## Use the blocks in another project

Use **Medical morphological watershed** (`sitk.watershed`) on a scalar
medical image. Choose **Gradient** to flood a physical gradient or
**Intensity** to use a supplied scalar surface such as a signed distance
map. **Level** suppresses shallow minima when running without markers.
Choose face or full connectivity. Enable **Mark watershed line** to label
the separating lines as zero.

For seed control, wire a same-grid integer **Markers** image into the block.
Use zero where the pixel is unmarked. Nonzero IDs identify the seeded regions.
**Place medical watershed markers** (`sitk.watershed_markers`) can create
that image from rows like `[[1,[17,38,10]],[3,[0,0,0]]]`. The coordinates
are XY for 2D and XYZ for 3D. Choose index or physical coordinates. Marker
maps must have the exact same origin, spacing, direction and size as the
input, and the default checks known tickets too. The watershed and marker
blocks each accept at most 8,388,608 voxels.

The watershed outputs a native UInt32 label image on the source's physical
grid. **Review** tints the labels on an intensity-windowed Z plane. **Review
background** hides one additional label there. Hide the Review connector to
skip the 2D rendering while keeping the native labels and counts.

Adapted from [SimpleITK Notebook 32, Watersheds Segmentation](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/c977d45817884c8f9371987d5e06a391c2443edb/Python/32_Watersheds_Segmentation.ipynb)
under [Apache-2.0](https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/c977d45817884c8f9371987d5e06a391c2443edb/LICENSE).
The original MRI and labels are from [Medical Segmentation Decathlon Task04 Hippocampus](../assets/msd_hippocampus/README.md).
The derived teaching points use the dataset's CC BY-SA 4.0 terms.
