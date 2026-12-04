# Dense optical flow

Open [dense_optical_flow.json](dense_optical_flow.json) and press **Run Once**.
The moving 16-bit texture is shifted **+2.25 X, −1.75 Y pixels**. TV-L1 and
iterative Lucas–Kanade both estimate displacement on the reference grid.

Each **Warp image with dense flow** block pulls pixels from the moving
image at the displaced position. The flow's **Support** mask marks
reference pixels with in-frame donors. Compare the two aligned images
with the reference. On the central test region, the mean endpoint errors
are approximately 0.058 pixels for TV-L1 and 0.038 pixels for iLK.

The fixtures were made for this project by OpenCVDataflowGUI contributors
and are distributed under the [MIT license](../../../LICENSE).
