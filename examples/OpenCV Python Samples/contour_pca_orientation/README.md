# Estimate part orientation with contour PCA

Open [the saved project](contour_pca_orientation.json) and run once.
Otsu thresholding creates the silhouettes. **Trace every boundary sample**
passes dense contour points to **Measure contour PCA axes**. The PCA block
filters the tiny speck by area, estimates the boundary-sample centers,
and draws the principal axes of the two elongated contours.

The full **Collection** contains the three area-qualified contours,
including the round one with an ambiguous angle. **Oriented** contains
the two stable axes. **Pose of first stable contour** uses the first of
them to place a rectangular inspection region. Set a different
**Index** to choose the other elongated contour.

An angle describes an undirected axis modulo 180°. The point average is
the center of the sampled boundary. Adjust the **Minimum anisotropy**
control to decide when the major and minor variances are too close to
identify an axis reliably.

Recreated from the [OpenCV contour PCA sample](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/samples/python/tutorial_code/ml/introduction_to_pca/introduction_to_pca.py)
under [Apache-2.0](https://github.com/opencv/opencv/blob/70bf1653b398b8da3103ae9642b9fddb4fa1881b/LICENSE). The fixture is original.
