# Compare smoothing before Laplacian on video

Open [laplacian_video_edges.json](laplacian_video_edges.json) and click **Run all**.
Double-click a filmstrip frame to see all four responses at the same scale.

| Filmstrip panel | Smoothing |
| --- | --- |
| Top left | Unsmoothed control |
| Top right | 15 × 15 median |
| Bottom left | 15 × 15 Gaussian, sigma 3 |
| Bottom right | 15 × 15 normalized box |

The plate moves through eight frames. Frames 0–1 are clean, 2–3 have isolated
salt-and-pepper specks, 4–5 have specks and a one-pixel scratch, and 6–7 show
the scratch alone. On this fixture, the median removes the isolated specks
and the scratch while retaining the straight plate edge. Gaussian and box
smoothing weaken both the speck and scratch responses. Compare frames 4 and
6 to see the difference.

Each branch computes a signed 16-bit Laplacian with aperture 5. The **Absolute
response** blocks take the absolute value and saturate to 8-bit with scale 1.
They share that scale across all frames and panels. Inspect the signed
Laplacian output to see the original response on either side of an edge.

The [synthetic inspection clip](assets/moving_plate.avi) and
[probe coordinates](assets/frame_truth.json) are MIT. The finite grayscale
replay adapts the three smoothing settings of [OpenCV's Laplacian video sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/laplace.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
