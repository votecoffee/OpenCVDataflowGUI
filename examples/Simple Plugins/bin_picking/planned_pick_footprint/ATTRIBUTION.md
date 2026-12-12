# Data attribution

**WISDOM-Real frame 113** is from *Warehouse Instance Segmentation Dataset for Object Manipulation* by the Regents of the University of California, Berkeley, 2018. The images and annotations are licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Michael Danielczuk, Matthew Matl, Saurabh Gupta, Andrew Li, Andrew Lee, Jeffrey Mahler, and Ken Goldberg, *Segmenting Unknown 3D Objects from Real Depth Images Using Mask R-CNN Trained on Synthetic Data*, ICRA 2019. [Dataset and license](https://sites.google.com/view/wisdom-dataset/dataset_links) · [Paper](https://goldberg.berkeley.edu/pubs/depth-segmentation-icra-2019.pdf)

The example reuses the registered color and encoded axial depth at 0.05 mm per count. The label image retains the publisher's visible instance IDs. The obstructed control retains only ID 8. Both branches use the same camera frame for the before and after reads. The overlays and selected measured masks are derived.

The stack example uses generated depth and instance labels. Publisher member digests and the published input asset digests accompany the results in `footprint-study.json`.
