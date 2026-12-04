# Log-polar rotation and scale

Open [logpolar_similarity.json](logpolar_similarity.json) and press **Run Once**.
The moving image was formed by rotating the reference 145° around its center,
scaling it by 0.93, and adding a translation of (−3, 6) pixels. Registration
finds the inverse, approximately **−145°** and **1.0753** scale, and aligns
the moving image to the reference.

The registration block uses scikit-image's log-polar warp to propose
similarities. It then scores and refines the candidates on the image grid.
Inspect the registered **Image** and the **Angle**, **Scale**, and **Candidates**
outputs to compare the result with the fixture's geometry.

The fixtures were made for this project by OpenCVDataflowGUI contributors
and are distributed under the [MIT license](../../../LICENSE).
