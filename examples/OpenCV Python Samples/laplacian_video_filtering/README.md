# Filter video with a Laplacian pyramid

Open [the project](laplacian_video_filtering.json) and click **Run all**.
Select a frame in the **Filmstrip** to compare four reconstructions of
the same video frame. Use **Run** to step one frame at a time.

| Panel | Settings |
| --- | --- |
| Upper left | Unit gains reconstruct the decoded original. |
| Upper right | Zero gains on the two finest bands soften fine texture. |
| Lower left | Gains of 1.7 and 1.25 boost the two finest bands. |
| Lower right | A coarse gain of 0.55 darkens the broad background and shading. |

The pyramid has five signed detail bands and one coarse base. The
**Detail gains** list goes from finest to coarsest detail. **Coarse
gain** controls the final base separately. Open **Inspect the signed
finest detail** to see its positive and negative values around a neutral
gray preview. The four panels keep the original frame dimensions and
pixel depth.

**Verify the exact round trip** reports zero maximum absolute error on
all 13 decoded frames. **Info** on each reconstruction shows the gains
and the number of samples clipped to the output byte range.

Adapted from [OpenCV's Laplacian pyramid sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/lappyr.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
The graph replaces the sample's trackbars with saved gain settings and
a frame-by-frame comparison. It reuses the original [textured-target
clip](../optical_flow_tutorials/README.md#fixture), a 224 × 152 lossless
video of 13 frames under the repository's MIT license.
