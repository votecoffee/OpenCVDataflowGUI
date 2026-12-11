# Compare two videos with PSNR and SSIM

Open [the project](paired_video_quality.json) and click **Run all**. In the
**Filmstrip**, double-click a paired result to see the reference on the left
and the candidate on the right. To inspect the numbers for a specific frame
while running, use **Run** to step from a fresh open. Look under **Outputs**
on the PSNR and SSIM blocks.

| Zero-based frame | Change in the candidate | Expected result |
| --- | --- | --- |
| 0–3 | Identical | Pass. PSNR uses OpenCV's finite value for an exact match. SSIM is skipped. |
| 4–7 | Blue channel brightened | Fail at 20.25 dB. Blue SSIM is about 0.832. Green and red are about 1.000. |
| 8–10 | All channels blurred | Fail at 22.25 dB. Each channel has SSIM near 0.767. |
| 11–12 | Identical again | Pass. SSIM is skipped again. |

**Join matching frame indices** buffers both clips by decoded frame number.
PSNR measures the whole pair. **Inspect pairs below 30 dB** routes only those
pairs to SSIM. The SSIM block's **Measurements** output contains the named
channel means, and **Map** shows local similarity. When the SSIM path is
skipped, its preview may still show the last measured frame. Reopen the
project to restart the finite replay.

Use two recordings of the same sequence with the same resolution, frame rate
and aligned frame numbering when replacing the bundled clips. Frame-index
pairing assumes that corresponding content occupies the same index in both
recordings. Edit both the PSNR judgment and Case select cutoff together to
change the 30 dB threshold.

The [reference recording](assets/reference.avi) is the repository's synthetic
[optical-flow clip](../optical_flow_tutorials/README.md). The
[candidate](assets/candidate.avi) is derived from the reference with the
controlled changes above. Both recordings use lossless FFV1 and are covered
by the repository's MIT license.

Adapted from [OpenCV's PSNR and SSIM video tutorial](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/videoio/video-input-psnr-ssim.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
