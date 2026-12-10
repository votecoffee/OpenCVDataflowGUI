# Laplacian edge response

Open [laplacian_edges.json](laplacian_edges.json) in OpenCVDataflowGUI.

Run once. **Laplacian (signed 16-bit)** exposes the signed derivative after 3 × 3 Gaussian smoothing and grayscale conversion. Select **Absolute 8-bit** for the same absolute-value, saturating display as the sample. Its input is the raw derivative output, so its intensity scale does not change with the preview normalization on the Laplacian block.

Adapted from [OpenCV's laplace_demo.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ImgTrans/LaPlace/laplace_demo.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The replacement photograph is from the [VisA PCB collection and photo source record](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
