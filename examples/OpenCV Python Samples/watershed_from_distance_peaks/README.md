# Separate touching objects with distance peaks and watershed

Open [the saved project](watershed_from_distance_peaks.json) and run once.
The three disks in the synthetic scene form one connected foreground
region after thresholding. The saved watershed graph separates them
into three regions.

1. **Prepare and sharpen the scene** replaces pure white with black and
   subtracts a signed Laplacian before clipping back to 8-bit. Open the
   ToolBlock to inspect the intermediate images.
2. **Otsu foreground silhouette** produces the binary region. The graph
   measures L2 distance to the background with a 3 × 3 mask and normalizes
   its range to 0–1.
3. **Distance peak cutoff** keeps values above 0.4. Dilation expands the
   peaks and the marker block labels each connected core. A small circle
   at (5, 5) seeds the background as label 1.
4. Open **Separate touching objects** in Results. Inspect the colored
   preview, `labels` (int32), `boundaries`, and `regions` with areas.

For this scene, changing **Value** in **Distance peak cutoff** to **0.2**
merges two cores and produces two regions. At **0.85**, the smallest disk
loses its seed and joins the background. Inspect the marker preview to see
which case occurred.

Recreated from the [OpenCV distance transform and watershed sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ImgTrans/distance_transformation/imageSegmentation.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
The bundled scene is original. The graph labels connected cores in scan order
and reserves label 1 for the background. The tutorial numbers the contour
cores in contour order and uses label 255 for the background.
