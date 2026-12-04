# Histology stain separation

Open [stain_separation.json](stain_separation.json) and run the graph. The HDX
block separates hematoxylin and DAB, with a third plane for the basis residual.
Inspect the three contrast-stretched previews in the Results tab. The output
connectors preserve the raw concentrations for processing or recombination.

The combine block reads the HDX basis from the three planes and reconstructs
an 8-bit color image. **Check round-trip RMSE** compares it with the source
and passes at an RMSE of 2.1 or less in 8-bit intensity units. The signed
concentrations discarded by native separation contribute to the round-trip
error. The error map shows the remaining difference across the image.

The microscopy image comes from the Center for Microscopy and Molecular
Imaging (CMMI) via scikit-image. The dataset documentation records no known
copyright restrictions. [Source and attribution](https://scikit-image.org/docs/0.26.x/api/skimage.data.html#skimage.data.immunohistochemistry)

[build_example.py](build_example.py) regenerates the project and PNG from the
scikit-image sample in a fresh destination.
