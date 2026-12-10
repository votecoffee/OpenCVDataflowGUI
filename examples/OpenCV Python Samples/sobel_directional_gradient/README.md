# Directional Sobel gradients

Open [the saved project](sobel_directional_gradient.json) and run once.
After a 3 × 3 Gaussian filter and grayscale conversion, parallel Sobel blocks
calculate the horizontal and vertical intensity derivatives. Use the
`gradient` ports to inspect or reuse the signed 16-bit values.

The two **Scale absolute to 8-bit** blocks take the absolute values and
saturate them to the byte range. **Combine absolute X and Y (50/50)**
recreates the tutorial's blended edge image. The blend combines the two
absolute responses with equal weights.

To compare Scharr on the same image, set **Operator** to **scharr** on
both directional blocks. Keep X configured as DX=1, DY=0 and Y as DX=0, DY=1.

Recreated from the [OpenCV Sobel sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ImgTrans/SobelDemo/sobel_demo.py).

The [VisA PCB2 photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs)
is used under CC BY 4.0. The OpenCV tutorial is
[Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE).
