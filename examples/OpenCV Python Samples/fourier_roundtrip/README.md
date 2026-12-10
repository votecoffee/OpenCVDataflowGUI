# DFT snippet and inverse round trip

Open [fourier_roundtrip.json](fourier_roundtrip.json) in OpenCVDataflowGUI.

Run once. Compare **Optimal DFT** with the source crop, then inspect **Reconstructed byte pixels**. The DFT reproduces the snippet's zero-padded transform and centered log display. Inverse DFT and the final byte conversion are added to show that the original crop can be recovered from the coefficients.

The graph leaves padding and transform optimization to OpenCV. It makes the complex spectrum available as a connection, with the centered view in Results.

Adapted from [OpenCV's dft.py](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/snippets/dft.py) at 70bf1653 ([Apache 2.0 license](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE)). The replacement image is the [bundled VisA PCB photograph](../../assets/showcase/SOURCES.md#visa-pcb-photographs) (CC BY 4.0).
