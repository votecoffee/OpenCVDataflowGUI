# Register a larger MRI shift from coarse to fine

Open [hippocampus_001.json](hippocampus_001.json) and run once in Debug
or Balanced. The graph resamples the MRI and expert label map with a
known output-to-input shift of `[9, -7, 5]` mm. The registration uses
shrink factors `[4, 2, 1]` and Gaussian sigmas `[2, 1, 0]` mm with
the supplied intensity masks. Open **Info** on the registration block
to see the fixed grid, metric and optimizer stop condition for each level.
Select the registration block and open **Results → Block diagnostics**
to follow progress while the graph runs in Debug or Balanced.

Set **Execution mode** to **Isolated** if you want Stop to terminate
native work during pyramid setup. The [worker settings](../../../docs/simpleitk.md#run-registration-in-an-isolated-worker)
also let you set a timeout and thread limit.

The fitted fixed-to-moving offset is within **0.001 mm** of
`[-9, 7, -5]` in this example. Applying it to the shifted label map
raises label 1 Dice from **0.000 to 0.979**. The initial shift crops some
of the labels out of the moving image.

For a comparison, set **Shrink factors** to `[1]` and **Smoothing sigmas**
to `[0]`, apply the changes, and run again. With this image pair, masks
and metric, the single-level fit stops more than 13 mm from the known
offset. Restore the three levels to recover the alignment.
[Pyramid settings](../../../docs/simpleitk.md#register-medical-images-from-coarse-to-fine).

The MRI and expert annotation are from Medical Segmentation Decathlon
Task04 Hippocampus, Vanderbilt University Medical Center and the
MSD contributors, under CC BY-SA 4.0.
[Dataset attribution and source hashes](../assets/msd_hippocampus/README.md).
