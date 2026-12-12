# WISDOM-Real source material

Michael Danielczuk, Matthew Matl, Saurabh Gupta, Andrew Li, Andrew Lee,
Jeffrey Mahler, and Ken Goldberg. *Segmenting Unknown 3D Objects from Real
Depth Images Using Mask R-CNN Trained on Synthetic Data*, ICRA 2019.
[Paper](https://goldberg.berkeley.edu/pubs/depth-segmentation-icra-2019.pdf)

The Regents of the University of California, Berkeley, *Warehouse Instance
Segmentation Dataset for Object Manipulation (WISDOM)*, 2018 real captures.
The publisher releases the images and annotations under CC BY 4.0.
[Dataset and license declaration](https://sites.google.com/view/wisdom-dataset/dataset_links) ·
[CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)

The project uses selected frames from `wisdom-real-full.rar`. Color and
visible-instance annotations come from the publisher. The raw axial depth in
meters is converted to a 16-bit image in 0.05 mm increments. Missing returns
remain zero. Target-only selection images retain the original target ID and
set other labels to zero, while the depth image remains intact. The authored
bin teaching, overlays, and geometric decisions are derived from these
inputs. See `evidence.json` for the capture, member paths, original SHA-256
values, and taught floor and bounds.

The sampling comparison adds publisher test frames 140 and 300 with
the same depth conversion. The two-mode and three-mode comparisons use the publisher's visible
instance IDs. Candidate markers, instance outlines and assessment tables
are derived. `sampling-source-identity.json` lists the benchmark cohort
and the checked original member hashes.

The floor-check projects also use test frame 104 and reuse frame 140.
Their witness masks select background pixels from the publisher's visible
instance annotations. Their floor evidence overlays are authored derivatives.
The witness-spread comparison filters the frame 140 background mask to
two projected floor patches and uses the original color and depth capture.
The interior-seed comparison uses test frame 167, the same depth
conversion and the publisher's visible-instance IDs. The overlay and
per-part proposal tables are derived from the measured capture.
The staged-search comparison reuses frames 140 and 167 with the same
depth conversion and visible-instance IDs.
The instance review graphs reuse the recorded frame 167 and target-only
frame 113 projects. Their status colors are authored from the existing
depth and visible-label evidence.
The depth-derived cases use publisher test frames 104, 252 and 300 with
the same metric conversion. Foreground masks, proposed depth components
and the resulting suction overlays are derived from measured depth.
Publisher instance masks appear in the offline assessment only.
The touching-component graphs reuse publisher test frames 167 and 252.
Their comparison images show depth-derived label partitions and candidate
evidence from the original measured returns.
