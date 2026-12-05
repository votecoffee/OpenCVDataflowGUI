# Inspect a real MRI volume

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug or
Balanced. Compare the block thumbnails or open each block's Results tab.

1. **Read a real hippocampal MRI** displays the middle Z slice of the original scan.
2. **Smooth in physical space** applies a Gaussian with sigma 1 in the native
   physical units and previews the smoothed slice.
3. **Find the bright-intensity class** applies Otsu thresholding to the full
   smoothed volume and displays a binary mask slice. **Threshold** contains the
   cutoff (about 63.63 on the included scan).

Each image connector carries the full native volume with its physical geometry.
For a specific slice or an OpenCV image connector, add **SimpleITK to OpenCV**.
The intensity mask illustrates thresholding. For expert hippocampus labels and
an overlap comparison, open the [label roundtrip examples](../label_roundtrip/README.md).

The scan comes from Medical Segmentation Decathlon Task04 Hippocampus, Vanderbilt
University Medical Center and the MSD contributors, under CC BY-SA 4.0.
[Dataset credit and source hashes](../assets/msd_hippocampus/README.md).
