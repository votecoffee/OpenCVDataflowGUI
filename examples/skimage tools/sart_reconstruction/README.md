# SART reconstruction from 30 views

Open [sart_reconstruction.json](sart_reconstruction.json) and run the graph.
The file source loads an original 64 × 64 floating-point phantom. Radon
projection samples it at 6° intervals. SART reconstructs it in four passes,
with clipping to the known intensity range of the phantom.

Inspect **Check phantom RMSE** for the recovered image error inside the
circular support. The graph passes at an RMSE of 850 or less. Inspect
**Reconstruct in four passes** for detector RMSE by iteration, the predicted
sinogram and the signed residual. The detector RMSE measures forward-projection
agreement in detector sample units. The phantom check measures image error in
pixel intensity units.

The original synthetic image is provided by OpenCVDataflowGUI contributors
under the repository's MIT license. [build_example.py](build_example.py)
regenerates the project and image in a fresh destination.
